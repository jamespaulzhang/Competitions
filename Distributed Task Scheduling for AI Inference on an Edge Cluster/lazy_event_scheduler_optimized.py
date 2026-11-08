#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import math
import heapq

# === Tuning parameters (minimal adjustments) ===
MIGRATION_PENALTY = 150        # Migration penalty weight
DEADLINE_BONUS = -4000        # Bonus for finishing before the deadline
DEADLINE_PENALTY = 3000       # Penalty for missing the deadline
URGENCY_FACTOR = 1.5          # Urgency factor
WEIGHT_FACTOR = 1800.0        # User weight factor
DEADLINE_RATIO_SCALE = 1.5    # Scaling factor for the deadline ratio
MAX_B_LIMIT = 1000            # Maximum batch size
TOP_K_NPU_PEEK = 3            # Number of least-busy NPUs examined per server type
MERGE_MAX_GAP = 4             # Maximum time gap for merging requests (ms)

# ===========================
def proc_time(B, k_s):
    """
    Compute the time a single NPU needs to process a request of batch size B
    
    Args:
        B: batch size
        k_s: inference speed coefficient
    
    Returns:
        Processing time (ms)
    """
    return max(1, math.ceil(B / (k_s * math.sqrt(max(1, B)))))


def read_input():
    """
    Read all input data from standard input
    
    Returns:
        Tuple containing all input data
    """
    data = sys.stdin.read().split()
    it = iter(data)
    N = int(next(it))
    g, k, m = [], [], []
    for _ in range(N):
        g.append(int(next(it)))          # Number of NPUs per server
        k.append(float(next(it)))        # Inference speed coefficient
        m.append(int(next(it)))          # Memory size of each NPU
    
    M = int(next(it))
    s, e, cnt = [], [], []
    for _ in range(M):
        s.append(int(next(it)))          # User start time
        e.append(int(next(it)))          # User deadline
        cnt.append(int(next(it)))        # Total number of samples the user needs processed
    
    # Communication latency matrix: N x M
    latency = [[int(next(it)) for _ in range(M)] for _ in range(N)]
    
    a, b = [], []
    for _ in range(M):
        a.append(int(next(it)))          # Linear coefficient of memory vs. batch size
        b.append(int(next(it)))          # Constant term of memory vs. batch size
    
    return N, g, k, m, M, s, e, cnt, latency, a, b


def generate_B_candidates_optimized(max_B_mem, remaining):
    """
    Generate candidate batch sizes for a given memory limit and number of remaining samples
    
    Args:
        max_B_mem: maximum batch size allowed by memory
        remaining: number of samples still to be processed
    
    Returns:
        List of candidate batch sizes in descending order
    """
    B_max = min(remaining, max_B_mem, MAX_B_LIMIT)
    if B_max <= 0:
        return [1]
    
    # Generate candidate batch sizes, favoring larger batches for efficiency
    candidates = [B_max]
    if B_max > 1:
        candidates.append(max(1, B_max // 2))
    if B_max > 3:
        candidates.append(max(1, B_max // 4))
    if B_max > 7:
        candidates.append(max(1, B_max // 8))
    if B_max > 15:
        candidates.append(max(1, B_max // 16))
    
    # Deduplicate and sort in descending order
    return sorted(list(set(candidates)), reverse=True)


def estimate_projected_end(remaining_after, t_end, st, uid, N, g, k, m, latency, a, b):
    """
    Estimate when all remaining samples of the user will be processed
    
    Args:
        remaining_after: samples remaining after this request
        t_end: completion time of the current request
        st: server type index
        uid: user ID
        N, g, k, m, latency, a, b: global parameters
    
    Returns:
        Projected final completion time
    """
    if remaining_after <= 0:
        return t_end
    
    # Compute the maximum batch size allowed by memory
    max_B_mem = (m[st] - b[uid]) // a[uid]
    if max_B_mem <= 0:
        return 10**12  # Return a huge value to indicate it cannot be processed
    
    B_max = min(MAX_B_LIMIT, max_B_mem)
    # Number of batches needed for the remaining samples
    batches = (remaining_after + B_max - 1) // B_max
    # Time needed per batch
    per_batch = proc_time(B_max, k[st])
    
    return t_end + batches * per_batch


def choose_best_B_candidate(st, uid, remaining, t_recv, npu_time, k, m, a, b, latency, e, N, g):
    """
    Choose the best batch size for a given user and server
    
    Args:
        st: server type index
        uid: user ID
        remaining: remaining samples of the user
        t_recv: time the request arrives at the server
        npu_time: time at which the NPU becomes available
        k, m, a, b, latency, e: global parameters
    
    Returns:
        Tuple with the best batch size and related info, or None if no batch size fits
    """
    # Compute the maximum batch size allowed by memory
    max_B_mem = (m[st] - b[uid]) // a[uid]
    if max_B_mem <= 0:
        return None
    
    # Generate batch size candidates
    B_cands = generate_B_candidates_optimized(max_B_mem, remaining)
    best = None
    
    # Evaluate each candidate batch size
    for B in B_cands:
        if B <= 0:
            continue
        
        # Check the memory constraint
        mem_req = a[uid] * B + b[uid]
        if mem_req > m[st]:
            continue
        
        # Compute processing time
        t_start = max(npu_time, t_recv)
        t_proc = proc_time(B, k[st])
        t_end = t_start + t_proc
        
        # Estimate the final completion time
        remaining_after = remaining - B
        projected_end = estimate_projected_end(remaining_after, t_end, st, uid, N, g, k, m, latency, a, b)
        
        # Use the projected completion time as the cost
        cost = projected_end
        if best is None or cost < best[0]:
            best = (cost, B, t_start, t_proc, t_end, mem_req, projected_end)
    
    return best


def make_event_priority(send_time, uid, s, e, cnt):
    """
    Compute the priority of a scheduling event
    
    Args:
        send_time: planned send time
        uid: user ID
        s, e, cnt: user parameters (start time, deadline, total samples)
    
    Returns:
        Priority tuple (used for heap ordering)
    """
    window_len = max(1, e[uid] - s[uid])
    time_until_deadline = max(0, e[uid] - send_time)
    deadline_ratio = (time_until_deadline / window_len) * DEADLINE_RATIO_SCALE
    importance = cnt[uid]
    
    # Priority tuple: earlier send time, tighter deadline and larger workload come first
    return (send_time, deadline_ratio, -importance)


def peek_top_k_npus(npu_heap_st, cur_time_st, k_peek=TOP_K_NPU_PEEK):
    """
    Peek at the K least-busy NPUs of a server type (without removing them from the heap)
    
    Args:
        npu_heap_st: heap of NPU free times for this server type
        cur_time_st: array of current NPU free times for this server type
        k_peek: number of NPUs to peek at
    
    Returns:
        List of the K least-busy NPUs, each as (free time, NPU index)
    """
    res = []
    tmp = []
    cnt = 0
    
    # Pop elements to inspect them without removing them permanently
    while npu_heap_st and cnt < k_peek:
        t, nid = heapq.heappop(npu_heap_st)
        if cur_time_st[nid] != t:
            continue  # Skip stale heap entries
        res.append((t, nid))
        tmp.append((t, nid))
        cnt += 1
    
    # Push the popped elements back into the heap
    for item in tmp:
        heapq.heappush(npu_heap_st, item)
    
    # If the heap is empty, fall back to cur_time_st
    if not res:
        for nid, t in enumerate(cur_time_st):
            res.append((t, nid))
            if len(res) >= k_peek:
                break
    
    return res


def postprocess_merge(outputs, a, b, m, MERGE_MAX_GAP=MERGE_MAX_GAP):
    """
    Post-processing: merge consecutive requests to the same NPU that are close in time, to reduce the number of requests
    
    Args:
        outputs: initial schedule
        a, b, m: global parameters
        MERGE_MAX_GAP: maximum time gap allowed for merging
    
    Returns:
        Merged schedule
    """
    new_outputs = []
    for uid, ops in enumerate(outputs):
        if not ops:
            new_outputs.append([])
            continue
        
        merged = []
        cur = list(ops[0])  # Merged request currently being built
        
        for rec in ops[1:]:
            # Try to merge consecutive requests on the same server and NPU
            if rec[1] == cur[1] and rec[2] == cur[2]:
                time_gap = rec[0] - cur[0]
                if time_gap <= MERGE_MAX_GAP:
                    totalB = cur[3] + rec[3]
                    au = a[uid]
                    bu = b[uid]
                    m_server = m[cur[1] - 1]  # Server memory
                    
                    # Check that the merged request still fits in memory
                    if au * totalB + bu <= m_server:
                        cur[3] = totalB  # Merged batch size
                        continue
            
            # Cannot merge: emit the current request and start a new one
            merged.append(tuple(cur))
            cur = list(rec)
        
        # Emit the last request
        merged.append(tuple(cur))
        new_outputs.append(merged)
    
    return new_outputs


def lazy_event_scheduler(N, g, k, m, M, s, e, cnt, latency, a, b):
    """
    Main function of the lazy event scheduler
    
    Args:
        N: number of server types
        g: number of NPUs per server type
        k: inference speed coefficient per server type
        m: NPU memory size per server type
        M: number of users
        s: user start times
        e: user deadlines
        cnt: total samples per user
        latency: communication latency matrix
        a, b: memory model parameters
    
    Returns:
        Schedule for each user
    """
    # Initialize data structures
    outputs = [[] for _ in range(M)]  # Output list for each user
    
    # Initialize the NPU free-time heap and current-time array for each server type
    npu_heap = []
    cur_time = []
    for st in range(N):
        h = []
        times = [0] * g[st]  # All NPUs are initially free at time 0
        for nid in range(g[st]):
            heapq.heappush(h, (0, nid))
        npu_heap.append(h)
        cur_time.append(times)
    
    last_assign = [None] * M  # Last (server, NPU) assigned to each user
    event_queue = []          # Event priority queue
    counter = 0               # Tie-breaking counter for equal priorities
    
    # Create the initial scheduling event for each user
    for uid in range(M):
        pr = make_event_priority(s[uid], uid, s, e, cnt)
        heapq.heappush(event_queue, (pr[0], pr[1], pr[2], counter, s[uid], uid, cnt[uid]))
        counter += 1
    
    # Main scheduling loop
    while event_queue:
        _, _, _, _, send_time, uid, remaining = heapq.heappop(event_queue)
        
        # Skip if this user has no samples left
        if remaining <= 0:
            continue
        
        # Make sure the send time is not earlier than the user start time
        if send_time < s[uid]:
            send_time = s[uid]
        
        best = None
        tried_st_nid = set()  # (server, NPU) pairs already tried
        
        # Strategy 1: prefer the previously assigned server and NPU (avoids migrations)
        if last_assign[uid] is not None:
            st, npu_id = last_assign[uid]
            t_recv = send_time + latency[st][uid]  # Request arrival time
            best_B_info = choose_best_B_candidate(st, uid, remaining, t_recv, cur_time[st][npu_id],
                                                  k, m, a, b, latency, e, N, g)
            if best_B_info is not None:
                _, B, t_start, t_proc, t_end, mem_req, proj_end = best_B_info
                best = (proj_end, st, npu_id, B, t_start, t_end, mem_req, proj_end)
                tried_st_nid.add((st, npu_id))
        
        # Strategy 2: otherwise, check the least-busy NPUs of every server type
        if best is None:
            for st in range(N):
                top_k = peek_top_k_npus(npu_heap[st], cur_time[st])
                for npu_time, npu_id in top_k:
                    if (st, npu_id) in tried_st_nid:
                        continue
                    
                    t_recv = send_time + latency[st][uid]
                    best_B_info = choose_best_B_candidate(st, uid, remaining, t_recv, npu_time,
                                                          k, m, a, b, latency, e, N, g)
                    if best_B_info is None:
                        continue
                    
                    _, B, t_start, t_proc, t_end, mem_req, proj_end = best_B_info
                    if best is None or proj_end < best[0]:
                        best = (proj_end, st, npu_id, B, t_start, t_end, mem_req, proj_end)
        
        # If still no suitable NPU, delay the send time and reschedule
        if best is None:
            heapq.heappush(event_queue, (send_time + 1, 0, -cnt[uid], counter, send_time + 1, uid, remaining))
            counter += 1
            continue
        
        # Best option found: update the state
        _, st, npu_id, B, t_start, t_end, mem_req, proj_end = best
        
        # Record the decision (note: server and NPU indices are 1-based)
        outputs[uid].append((send_time, st + 1, npu_id + 1, B))
        
        # Update the NPU free time
        cur_time[st][npu_id] = t_end
        heapq.heappush(npu_heap[st], (t_end, npu_id))
        
        # Remember the user's last assignment
        last_assign[uid] = (st, npu_id)
        remaining -= B
        
        # If the user still has samples left, create the next event
        if remaining > 0:
            # Next possible send time, based on communication latency
            next_send = send_time + latency[st][uid] + 1
            pr = make_event_priority(next_send, uid, s, e, cnt)
            heapq.heappush(event_queue, (pr[0], pr[1], pr[2], counter, next_send, uid, remaining))
            counter += 1
    
    # Post-processing: merge requests to reduce their number
    outputs = postprocess_merge(outputs, a, b, m, MERGE_MAX_GAP)
    
    return outputs


def print_outputs(outputs):
    """
    Print the output in the required format
    
    Args:
        outputs: schedule
    """
    for user_out in outputs:
        print(len(user_out))
        if not user_out:
            print()
            continue
        
        parts = []
        last_time = -1
        
        # Ensure send times are strictly increasing
        for t, st, npu, B in user_out:
            if t <= last_time:
                t = last_time + 1
            last_time = t
            parts.extend([str(int(t)), str(st), str(npu), str(int(B))])
        
        print(" ".join(parts))


if __name__ == "__main__":
    # Read input
    parsed = read_input()
    if parsed is None:
        sys.exit(0)
    
    N, g, k, m, M, s, e, cnt, latency, a, b = parsed
    
    # Run the scheduling algorithm
    outputs = lazy_event_scheduler(N, g, k, m, M, s, e, cnt, latency, a, b)
    
    # Print results
    print_outputs(outputs)