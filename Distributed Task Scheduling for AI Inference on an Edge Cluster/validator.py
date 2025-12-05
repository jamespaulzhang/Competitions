#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整评分器版本 validator.py
- 精确模拟 NPU 内存分配
- 严格遵守通信延迟
- 完整评分计算
- 可直接运行 demo
"""
import sys, math
from collections import defaultdict, namedtuple

# 定义请求的命名元组，用于存储每个请求的完整信息
Request = namedtuple('Request', ['user','send_time','server_type','npu_index','batch','arrival_time','required_ms','mem'])

def parse_instance(lines):
    """
    解析实例输入文件，返回包含所有实例信息的字典
    
    参数:
        lines: 输入文件的文本行列表
    
    返回:
        包含实例所有参数的字典
    """
    # 过滤空行并创建迭代器
    it = iter([ln.strip() for ln in lines if ln.strip()!=''])
    
    # 1. 读取服务器类型数量
    N = int(next(it))
    
    # 2. 读取每个服务器类型的配置
    g=[]; k=[]; m=[]  # 分别存储NPU数量、推理速度系数、内存大小
    for _ in range(N):
        gi, ki, mi = map(int, next(it).split())
        g.append(gi); k.append(ki); m.append(mi)
    
    # 3. 读取用户数量
    M = int(next(it))
    
    # 4. 读取每个用户的需求
    users=[]
    for _ in range(M):
        s,e,c = map(int, next(it).split())
        users.append({'s':s,'e':e,'cnt':c})
    
    # 5. 读取通信延迟矩阵（N行，每行M个整数）
    latency=[]
    for _ in range(N):
        latency.append(list(map(int, next(it).split())))
    
    # 6. 读取每个用户的模型参数
    a=[]; b=[]
    for _ in range(M):
        ai,bi=map(int, next(it).split())
        a.append(ai); b.append(bi)
    
    # 返回包含所有实例信息的字典
    return {'N':N,'g':g,'k':k,'m':m,'M':M,'users':users,'latency':latency,'a':a,'b':b}

def parse_solution(lines, instance):
    """
    解析解决方案输出文件，返回每个用户的调度计划
    
    参数:
        lines: 解决方案文件的文本行列表
        instance: 实例信息字典
    
    返回:
        每个用户的调度计划列表
    """
    # 过滤空行
    lines = [ln.strip() for ln in lines if ln.strip()!='']
    M = instance['M']
    
    idx=0  # 当前行索引
    per_user=[]  # 存储每个用户的调度计划
    
    # 每个用户有2行：第一行是请求数量，第二行是请求详情
    for i in range(M):
        Ti=int(lines[idx])  # 用户i的请求数量
        idx+=1
        
        # 读取请求详情行
        parts=list(map(int, lines[idx].split()))
        idx+=1
        
        # 验证格式：应有4*Ti个整数
        if len(parts)!=4*Ti:
            raise ValueError(f"user {i+1} request line length mismatch")
        
        # 解析请求详情：时间、服务器、NPU、批大小
        times=[]; servers=[]; npus=[]; batches=[]
        for j in range(Ti):
            t,s,n,B=parts[4*j:4*j+4]
            times.append(t); servers.append(s); npus.append(n); batches.append(B)
        
        # 存储用户调度计划
        per_user.append({'T':Ti,'times':times,'servers':servers,'npus':npus,'batches':batches})
    
    return per_user

def simulate_and_score(instance, solution, max_time_limit=1_000_000):
    """
    模拟调度过程并计算得分
    
    参数:
        instance: 实例信息字典
        solution: 解决方案信息
        max_time_limit: 最大模拟时间限制（毫秒）
    
    返回:
        包含模拟结果和得分的字典
    """
    # 解包实例信息
    N,M = instance['N'], instance['M']
    g,k,m = instance['g'], instance['k'], instance['m']
    users, latency, a, b = instance['users'], instance['latency'], instance['a'], instance['b']
    
    all_requests=[]  # 存储所有请求对象
    errors=[]        # 存储错误信息

    # ==================== 解析请求并检查约束 ====================
    for i in range(M):
        sol = solution[i]
        Ti=sol['T']
        times=sol['times']
        servers=sol['servers']
        npus=sol['npus']
        batches=sol['batches']
        
        # 检查样本总数是否匹配
        if sum(batches)!=users[i]['cnt']:
            errors.append(f"user {i+1} total batch {sum(batches)} != cnt_i {users[i]['cnt']}")
        
        # 检查每个请求的约束
        for j in range(Ti):
            st, server, npu, B = times[j], servers[j], npus[j], batches[j]
            
            # 检查服务器索引是否有效
            if not (1 <= server <= N): 
                errors.append(f"user {i+1} req {j+1} server invalid")
            
            # 检查NPU索引是否有效
            if not (1 <= npu <= g[server-1]): 
                errors.append(f"user {i+1} req {j+1} npu invalid")
            
            # 检查内存约束
            mem_req=a[i]*B + b[i]
            if mem_req > m[server-1]: 
                errors.append(f"user {i+1} req {j+1} memory {mem_req}>{m[server-1]}")
            
            # 计算请求到达时间和处理所需时间
            arrival = st + latency[server-1][i]
            speed = k[server-1]
            required = math.ceil(B / (speed * math.sqrt(B)))
            if required<1: required=1
            
            # 创建请求对象并添加到列表（注意：索引从0开始）
            all_requests.append(Request(i,st,server-1,npu-1,B,arrival,required,mem_req))
            
            # 检查发送时间约束：必须在前一个请求发送+延迟+1之后
            if j>0:
                prev_st=times[j-1]
                prev_server=servers[j-1]
                min_next=prev_st+latency[prev_server-1][i]+1
                if st<min_next: 
                    errors.append(f"user {i+1} send_time {st} < prev+latency+1={min_next}")
    
    # 如果有错误，立即返回错误信息
    if errors: 
        return {'valid':False,'errors':errors}

    # ==================== 初始化NPU状态 ====================
    # 为每个NPU创建状态字典，包含总内存和请求队列
    npus_state={(s,n):{'mem_total':m[s],'queue':[]} 
                for s in range(N) for n in range(g[s])}
    
    # 按到达时间组织请求，便于模拟
    arrivals_by_time=defaultdict(list)
    for rid, req in enumerate(all_requests):
        arrivals_by_time[req.arrival_time].append((rid, req))
    
    R=len(all_requests)  # 总请求数
    remaining=[r.required_ms for r in all_requests]  # 每个请求剩余处理时间
    completed_time=[None]*R  # 每个请求完成时间
    processed_count=0  # 已完成的请求数

    # ==================== 时间步模拟 ====================
    min_time=min(arrivals_by_time.keys())
    max_arrival=max(arrivals_by_time.keys())
    t=min_time  # 当前时间
    
    # 模拟循环，直到所有请求完成或达到时间限制
    while t<=max(max_time_limit,max_arrival+1000):
        # 步骤1：处理当前时间到达的请求
        if t in arrivals_by_time:
            for rid,req in arrivals_by_time[t]:
                key=(req.server_type,req.npu_index)
                npus_state[key]['queue'].append((req.arrival_time,req.user,rid))
        
        # 步骤2：处理每个NPU的队列
        for key,data in npus_state.items():
            q = data['queue']
            if not q:
                continue
            
            # 按到达时间和用户ID排序队列（题目要求）
            q.sort(key=lambda x:(x[0],x[1]))
            
            mem_total=data['mem_total']  # NPU总内存
            mem_used=0  # 当前已使用内存
            new_q=[]    # 新队列（未处理的请求）
            
            # 遍历队列，处理可以分配内存的请求
            for arr_time, uid, rid in q:
                if remaining[rid]<=0: 
                    continue  # 请求已完成
                
                req=all_requests[rid]
                
                # 检查是否可以分配内存
                if mem_used + req.mem <= mem_total:
                    mem_used+=req.mem  # 分配内存
                    remaining[rid]-=1   # 处理一个时间单位
                    
                    # 如果请求完成，记录完成时间
                    if remaining[rid]==0:
                        completed_time[rid]=t+1  # 完成于下一个时间单位
                        processed_count+=1
                    else:
                        new_q.append((arr_time,uid,rid))  # 仍需处理
                else:
                    new_q.append((arr_time,uid,rid))  # 内存不足，等待
            
            data['queue']=new_q  # 更新队列
        
        # 如果所有请求都已完成，提前结束模拟
        if processed_count==R: 
            break
        
        t+=1  # 前进到下一个时间单位

    # ==================== 计算用户完成时间 ====================
    # 每个用户的完成时间是其所有请求中最晚的完成时间
    user_end=[None]*M
    for rid, req in enumerate(all_requests):
        u=req.user
        if completed_time[rid] is not None:
            if user_end[u] is None or completed_time[rid]>user_end[u]:
                user_end[u]=completed_time[rid]

    # ==================== 计算用户迁移次数 ====================
    user_moves=[]
    for i in range(M):
        # 提取用户的所有分配序列（服务器，NPU）
        seq=[(solution[i]['servers'][j]-1,solution[i]['npus'][j]-1) 
             for j in range(solution[i]['T'])]
        
        # 迁移次数：序列中相邻两次分配不同的次数
        moves=sum(1 for j in range(len(seq)-1) if seq[j]!=seq[j+1])
        user_moves.append(moves)

    # ==================== 计算得分 ====================
    # K：超过截止时间的用户数
    K=sum(1 for i in range(M) if user_end[i] is not None and user_end[i]>users[i]['e'])
    
    # 定义得分计算函数
    def h(x): return 2**(-x/100)     # 超时惩罚函数
    def p(x): return 2**(-x/200)     # 迁移惩罚函数
    def q_func(i): return 2**(-i/5000)  # 用户权重函数（ID越小权重越高）
    
    # 计算总得分
    total=0.0
    for i in range(M):
        end_i = user_end[i] if user_end[i] is not None else max_time_limit+1
        denom = users[i]['e'] - users[i]['s']
        # 计算完成时间与截止时间的比率（负值表示提前完成）
        ratio = (end_i - users[i]['e'])/denom if denom>0 else 0
        total += h(ratio)*p(user_moves[i])*q_func(i+1)
    
    score = h(K)*total*10000  # 最终得分

    # 返回模拟结果
    return {
        'valid':True,
        'user_end':user_end,      # 每个用户的完成时间
        'user_moves':user_moves,  # 每个用户的迁移次数
        'K':K,                    # 超时用户数
        'score':score,            # 最终得分
        'R':R,                    # 总请求数
        'processed_count':processed_count  # 已处理的请求数
    }

if __name__=='__main__':
    """
    主程序入口：
    1. 如果没有命令行参数，运行演示模式
    2. 否则，读取实例文件和解决方案文件进行验证
    """
    if len(sys.argv)<3:
        # 演示模式：使用内置的小型测试用例
        print("Running demo...")
        
        # 演示实例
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
        # 演示解决方案
        demo_sol="""1
0 1 1 10
2
0 2 1 10 50 2 1 10
"""
        # 解析并运行模拟
        inst=parse_instance(demo_inst.splitlines())
        sol=parse_solution(demo_sol.splitlines(),inst)
        rep=simulate_and_score(inst,sol,10000)
        
        # 打印结果
        import pprint
        pprint.pprint(rep)
        sys.exit(0)
    
    # 正常模式：从命令行参数读取文件
    instance_file=sys.argv[1]   # 第一个参数：实例文件
    solution_file=sys.argv[2]   # 第二个参数：解决方案文件
    
    # 读取文件
    with open(instance_file,'r',encoding='utf-8') as f: 
        inst=parse_instance(f.readlines())
    with open(solution_file,'r',encoding='utf-8') as f: 
        sol=parse_solution(f.readlines(),inst)
    
    # 运行模拟
    rep=simulate_and_score(inst,sol)
    
    # 输出结果
    if not rep['valid']:
        print("INVALID solution. Errors:",rep['errors'])
        sys.exit(1)
    
    print("Simulation complete. Summary:")
    print(f"Total requests R={rep['R']}, Processed={rep['processed_count']}, K={rep['K']}, Score={rep['score']:.2f}")
    
    # 打印每个用户的详细信息
    for i,(end,moves) in enumerate(zip(rep['user_end'],rep['user_moves'])):
        print(f"User {i+1}: end={end}, moves={moves}")