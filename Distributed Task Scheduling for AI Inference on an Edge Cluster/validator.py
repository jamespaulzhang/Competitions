#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full scorer: validator.py
- Exact simulation of NPU memory allocation
- Strict enforcement of communication latency
- Complete score computation
- Runs a built-in demo when called without arguments
"""
import sys, math
from collections import defaultdict, namedtuple

# Named tuple holding the full information of each request
Request = namedtuple('Request', ['user','send_time','server_type','npu_index','batch','arrival_time','required_ms','mem'])

def parse_instance(lines):
    """
    Parse an instance input file and return a dict with all instance data
    
    Args:
        lines: list of lines of the input file
    
    Returns:
        Dict containing all instance parameters
    """
    # Drop empty lines and create an iterator
    it = iter([ln.strip() for ln in lines if ln.strip()!=''])
    
    # 1. Read the number of server types
    N = int(next(it))
    
    # 2. Read the configuration of each server type
    g=[]; k=[]; m=[]  # NPU count, inference speed coefficient, memory size
    for _ in range(N):
        gi, ki, mi = map(int, next(it).split())
        g.append(gi); k.append(ki); m.append(mi)
    
    # 3. Read the number of users
    M = int(next(it))
    
    # 4. Read each user's demand
    users=[]
    for _ in range(M):
        s,e,c = map(int, next(it).split())
        users.append({'s':s,'e':e,'cnt':c})
    
    # 5. Read the communication latency matrix (N lines of M integers)
    latency=[]
    for _ in range(N):
        latency.append(list(map(int, next(it).split())))
    
    # 6. Read each user's model parameters
    a=[]; b=[]
    for _ in range(M):
        ai,bi=map(int, next(it).split())
        a.append(ai); b.append(bi)
    
    # Return a dict with all instance data
    return {'N':N,'g':g,'k':k,'m':m,'M':M,'users':users,'latency':latency,'a':a,'b':b}

def parse_solution(lines, instance):
    """
    Parse a solution output file and return each user's schedule
    
    Args:
        lines: list of lines of the solution file
        instance: instance data dict
    
    Returns:
        List of schedules, one per user
    """
    # Drop empty lines
    lines = [ln.strip() for ln in lines if ln.strip()!='']
    M = instance['M']
    
    idx=0  # Current line index
    per_user=[]  # Schedule of each user
    
    # Each user has 2 lines: the number of requests, then the request details
    for i in range(M):
        Ti=int(lines[idx])  # Number of requests of user i
        idx+=1
        
        # Read the request details line
        parts=list(map(int, lines[idx].split()))
        idx+=1
        
        # Check the format: there must be 4*Ti integers
        if len(parts)!=4*Ti:
            raise ValueError(f"user {i+1} request line length mismatch")
        
        # Parse request details: time, server, NPU, batch size
        times=[]; servers=[]; npus=[]; batches=[]
        for j in range(Ti):
            t,s,n,B=parts[4*j:4*j+4]
            times.append(t); servers.append(s); npus.append(n); batches.append(B)
        
        # Store the user's schedule
        per_user.append({'T':Ti,'times':times,'servers':servers,'npus':npus,'batches':batches})
    
    return per_user

def simulate_and_score(instance, solution, max_time_limit=1_000_000):
    """
    Simulate the schedule and compute the score
    
    Args:
        instance: instance data dict
        solution: parsed solution
        max_time_limit: maximum simulated time (ms)
    
    Returns:
        Dict with simulation results and score
    """
    # Unpack instance data
    N,M = instance['N'], instance['M']
    g,k,m = instance['g'], instance['k'], instance['m']
    users, latency, a, b = instance['users'], instance['latency'], instance['a'], instance['b']
    
    all_requests=[]  # All request objects
    errors=[]        # Error messages

    # ==================== Parse requests and check constraints ====================
    for i in range(M):
        sol = solution[i]
        Ti=sol['T']
        times=sol['times']
        servers=sol['servers']
        npus=sol['npus']
        batches=sol['batches']
        
        # Check that the total number of samples matches
        if sum(batches)!=users[i]['cnt']:
            errors.append(f"user {i+1} total batch {sum(batches)} != cnt_i {users[i]['cnt']}")
        
        # Check the constraints of each request
        for j in range(Ti):
            st, server, npu, B = times[j], servers[j], npus[j], batches[j]
            
            # Check that the server index is valid
            if not (1 <= server <= N): 
                errors.append(f"user {i+1} req {j+1} server invalid")
            
            # Check that the NPU index is valid
            if not (1 <= npu <= g[server-1]): 
                errors.append(f"user {i+1} req {j+1} npu invalid")
            
            # Check the memory constraint
            mem_req=a[i]*B + b[i]
            if mem_req > m[server-1]: 
                errors.append(f"user {i+1} req {j+1} memory {mem_req}>{m[server-1]}")
            
            # Compute request arrival time and processing time
            arrival = st + latency[server-1][i]
            speed = k[server-1]
            required = math.ceil(B / (speed * math.sqrt(B)))
            if required<1: required=1
            
            # Create the request object and add it (note: indices are 0-based)
            all_requests.append(Request(i,st,server-1,npu-1,B,arrival,required,mem_req))
            
            # Send-time constraint: must be after previous send + latency + 1
            if j>0:
                prev_st=times[j-1]
                prev_server=servers[j-1]
                min_next=prev_st+latency[prev_server-1][i]+1
                if st<min_next: 
                    errors.append(f"user {i+1} send_time {st} < prev+latency+1={min_next}")
    
    # Return immediately if there are errors
    if errors: 
        return {'valid':False,'errors':errors}

    # ==================== Initialize NPU state ====================
    # State dict for each NPU: total memory and request queue
    npus_state={(s,n):{'mem_total':m[s],'queue':[]} 
                for s in range(N) for n in range(g[s])}
    
    # Group requests by arrival time for the simulation
    arrivals_by_time=defaultdict(list)
    for rid, req in enumerate(all_requests):
        arrivals_by_time[req.arrival_time].append((rid, req))
    
    R=len(all_requests)  # Total number of requests
    remaining=[r.required_ms for r in all_requests]  # Remaining processing time of each request
    completed_time=[None]*R  # Completion time of each request
    processed_count=0  # Number of completed requests

    # ==================== Time-step simulation ====================
    min_time=min(arrivals_by_time.keys())
    max_arrival=max(arrivals_by_time.keys())
    t=min_time  # Current time
    
    # Simulation loop until all requests finish or the time limit is reached
    while t<=max(max_time_limit,max_arrival+1000):
        # Step 1: enqueue requests arriving at the current time
        if t in arrivals_by_time:
            for rid,req in arrivals_by_time[t]:
                key=(req.server_type,req.npu_index)
                npus_state[key]['queue'].append((req.arrival_time,req.user,rid))
        
        # Step 2: process each NPU queue
        for key,data in npus_state.items():
            q = data['queue']
            if not q:
                continue
            
            # Sort the queue by arrival time then user ID (as required by the problem)
            q.sort(key=lambda x:(x[0],x[1]))
            
            mem_total=data['mem_total']  # Total NPU memory
            mem_used=0  # Memory currently in use
            new_q=[]    # New queue (unfinished requests)
            
            # Walk the queue and process requests that fit in memory
            for arr_time, uid, rid in q:
                if remaining[rid]<=0: 
                    continue  # Request already finished
                
                req=all_requests[rid]
                
                # Check whether memory can be allocated
                if mem_used + req.mem <= mem_total:
                    mem_used+=req.mem  # Allocate memory
                    remaining[rid]-=1   # Process one time unit
                    
                    # If the request is finished, record its completion time
                    if remaining[rid]==0:
                        completed_time[rid]=t+1  # Completes at the next time unit
                        processed_count+=1
                    else:
                        new_q.append((arr_time,uid,rid))  # Still needs processing
                else:
                    new_q.append((arr_time,uid,rid))  # Not enough memory, wait
            
            data['queue']=new_q  # Update the queue
        
        # Stop early once all requests are finished
        if processed_count==R: 
            break
        
        t+=1  # Advance to the next time unit

    # ==================== Compute user completion times ====================
    # A user's completion time is the latest completion among its requests
    user_end=[None]*M
    for rid, req in enumerate(all_requests):
        u=req.user
        if completed_time[rid] is not None:
            if user_end[u] is None or completed_time[rid]>user_end[u]:
                user_end[u]=completed_time[rid]

    # ==================== Compute user migration counts ====================
    user_moves=[]
    for i in range(M):
        # Sequence of (server, NPU) assignments of the user
        seq=[(solution[i]['servers'][j]-1,solution[i]['npus'][j]-1) 
             for j in range(solution[i]['T'])]
        
        # Migrations: number of consecutive assignments that differ
        moves=sum(1 for j in range(len(seq)-1) if seq[j]!=seq[j+1])
        user_moves.append(moves)

    # ==================== Compute the score ====================
    # K: number of users finishing after their deadline
    K=sum(1 for i in range(M) if user_end[i] is not None and user_end[i]>users[i]['e'])
    
    # Scoring functions
    def h(x): return 2**(-x/100)     # Lateness penalty
    def p(x): return 2**(-x/200)     # Migration penalty
    def q_func(i): return 2**(-i/5000)  # User weight (smaller ID = higher weight)
    
    # Compute the total score
    total=0.0
    for i in range(M):
        end_i = user_end[i] if user_end[i] is not None else max_time_limit+1
        denom = users[i]['e'] - users[i]['s']
        # Ratio of completion time to deadline (negative = finished early)
        ratio = (end_i - users[i]['e'])/denom if denom>0 else 0
        total += h(ratio)*p(user_moves[i])*q_func(i+1)
    
    score = h(K)*total*10000  # Final score

    # Return simulation results
    return {
        'valid':True,
        'user_end':user_end,      # Completion time of each user
        'user_moves':user_moves,  # Migration count of each user
        'K':K,                    # Number of late users
        'score':score,            # Final score
        'R':R,                    # Total number of requests
        'processed_count':processed_count  # Number of processed requests
    }

if __name__=='__main__':
    """
    Entry point:
    1. Without command-line arguments, run the demo
    2. Otherwise, read the instance and solution files and validate
    """
    if len(sys.argv)<3:
        # Demo mode: use a small built-in test case
        print("Running demo...")
        
        # Demo instance
        demo_inst="""2
2 3 10000
6 5 20000
2
0 100 10
0 200 20
10 20
20 10
10 100
15 150
"""
        # Demo solution
        demo_sol="""1
0 1 1 10
2
0 2 1 10 50 2 1 10
"""
        # Parse and run the simulation
        inst=parse_instance(demo_inst.splitlines())
        sol=parse_solution(demo_sol.splitlines(),inst)
        rep=simulate_and_score(inst,sol,10000)
        
        # Print results
        import pprint
        pprint.pprint(rep)
        sys.exit(0)
    
    # Normal mode: read files given on the command line
    instance_file=sys.argv[1]   # First argument: instance file
    solution_file=sys.argv[2]   # Second argument: solution file
    
    # Read files
    with open(instance_file,'r',encoding='utf-8') as f: 
        inst=parse_instance(f.readlines())
    with open(solution_file,'r',encoding='utf-8') as f: 
        sol=parse_solution(f.readlines(),inst)
    
    # Run the simulation
    rep=simulate_and_score(inst,sol)
    
    # Print results
    if not rep['valid']:
        print("INVALID solution. Errors:",rep['errors'])
        sys.exit(1)
    
    print("Simulation complete. Summary:")
    print(f"Total requests R={rep['R']}, Processed={rep['processed_count']}, K={rep['K']}, Score={rep['score']:.2f}")
    
    # Print per-user details
    for i,(end,moves) in enumerate(zip(rep['user_end'],rep['user_moves'])):
        print(f"User {i+1}: end={end}, moves={moves}")