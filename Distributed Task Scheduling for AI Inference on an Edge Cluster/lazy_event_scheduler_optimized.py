#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import math
import heapq

# === 调优参数（最小化调整）===
MIGRATION_PENALTY = 150        # 迁移惩罚权重
DEADLINE_BONUS = -4000        # 截止时间前完成的奖励
DEADLINE_PENALTY = 3000       # 超过截止时间的惩罚
URGENCY_FACTOR = 1.5          # 紧急程度因子
WEIGHT_FACTOR = 1800.0        # 用户权重因子
DEADLINE_RATIO_SCALE = 1.5    # 截止时间比例缩放因子
MAX_B_LIMIT = 1000            # 最大批大小限制
TOP_K_NPU_PEEK = 3            # 每个服务器类型查看的最空闲NPU数量
MERGE_MAX_GAP = 4             # 合并请求的最大时间间隔（毫秒）

# ===========================
def proc_time(B, k_s):
    """
    计算单个NPU处理批大小为B的请求所需的时间
    
    参数:
        B: 批大小
        k_s: 推理速度系数
    
    返回:
        处理时间（毫秒）
    """
    return max(1, math.ceil(B / (k_s * math.sqrt(max(1, B)))))


def read_input():
    """
    从标准输入读取所有输入数据
    
    返回:
        包含所有输入数据的元组
    """
    data = sys.stdin.read().split()
    it = iter(data)
    N = int(next(it))
    g, k, m = [], [], []
    for _ in range(N):
        g.append(int(next(it)))          # 每个服务器的NPU数量
        k.append(float(next(it)))        # 推理速度系数
        m.append(int(next(it)))          # 每个NPU的内存大小
    
    M = int(next(it))
    s, e, cnt = [], [], []
    for _ in range(M):
        s.append(int(next(it)))          # 用户起始时间
        e.append(int(next(it)))          # 用户截止时间
        cnt.append(int(next(it)))        # 用户需要处理的样本总数
    
    # 通信延迟矩阵：N x M
    latency = [[int(next(it)) for _ in range(M)] for _ in range(N)]
    
    a, b = [], []
    for _ in range(M):
        a.append(int(next(it)))          # 内存与批大小的线性系数
        b.append(int(next(it)))          # 内存与批大小的常数项
    
    return N, g, k, m, M, s, e, cnt, latency, a, b


def generate_B_candidates_optimized(max_B_mem, remaining):
    """
    为给定的内存限制和剩余样本数生成优化的批大小候选集
    
    参数:
        max_B_mem: 基于内存的最大批大小
        remaining: 剩余待处理的样本数
    
    返回:
        按降序排列的批大小候选列表
    """
    B_max = min(remaining, max_B_mem, MAX_B_LIMIT)
    if B_max <= 0:
        return [1]
    
    # 生成候选批大小，优先考虑较大批次以提高效率
    candidates = [B_max]
    if B_max > 1:
        candidates.append(max(1, B_max // 2))
    if B_max > 3:
        candidates.append(max(1, B_max // 4))
    if B_max > 7:
        candidates.append(max(1, B_max // 8))
    if B_max > 15:
        candidates.append(max(1, B_max // 16))
    
    # 去重并按降序排列
    return sorted(list(set(candidates)), reverse=True)


def estimate_projected_end(remaining_after, t_end, st, uid, N, g, k, m, latency, a, b):
    """
    估计用户所有剩余样本处理完成的时间
    
    参数:
        remaining_after: 本次请求后剩余的样本数
        t_end: 当前请求的完成时间
        st: 服务器类型索引
        uid: 用户ID
        N, g, k, m, latency, a, b: 全局参数
    
    返回:
        预计的最终完成时间
    """
    if remaining_after <= 0:
        return t_end
    
    # 计算基于内存的最大批大小
    max_B_mem = (m[st] - b[uid]) // a[uid]
    if max_B_mem <= 0:
        return 10**12  # 返回一个很大的值表示无法处理
    
    B_max = min(MAX_B_LIMIT, max_B_mem)
    # 计算剩余请求需要多少个批次
    batches = (remaining_after + B_max - 1) // B_max
    # 计算每个批次所需时间
    per_batch = proc_time(B_max, k[st])
    
    return t_end + batches * per_batch


def choose_best_B_candidate(st, uid, remaining, t_recv, npu_time, k, m, a, b, latency, e, N, g):
    """
    为给定用户和服务器选择最优的批大小
    
    参数:
        st: 服务器类型索引
        uid: 用户ID
        remaining: 用户剩余样本数
        t_recv: 请求到达服务器的时间
        npu_time: NPU的当前可用时间
        k, m, a, b, latency, e: 全局参数
    
    返回:
        最优的批大小及相关信息元组，或None（如果没有合适的批大小）
    """
    # 计算基于内存的最大批大小
    max_B_mem = (m[st] - b[uid]) // a[uid]
    if max_B_mem <= 0:
        return None
    
    # 生成批大小候选
    B_cands = generate_B_candidates_optimized(max_B_mem, remaining)
    best = None
    
    # 评估每个候选批大小
    for B in B_cands:
        if B <= 0:
            continue
        
        # 检查内存约束
        mem_req = a[uid] * B + b[uid]
        if mem_req > m[st]:
            continue
        
        # 计算处理时间
        t_start = max(npu_time, t_recv)
        t_proc = proc_time(B, k[st])
        t_end = t_start + t_proc
        
        # 估计最终完成时间
        remaining_after = remaining - B
        projected_end = estimate_projected_end(remaining_after, t_end, st, uid, N, g, k, m, latency, a, b)
        
        # 使用预计完成时间作为成本
        cost = projected_end
        if best is None or cost < best[0]:
            best = (cost, B, t_start, t_proc, t_end, mem_req, projected_end)
    
    return best


def make_event_priority(send_time, uid, s, e, cnt):
    """
    计算调度事件的优先级
    
    参数:
        send_time: 计划发送时间
        uid: 用户ID
        s, e, cnt: 用户参数（起始时间、截止时间、总样本数）
    
    返回:
        优先级元组（用于堆排序）
    """
    window_len = max(1, e[uid] - s[uid])
    time_until_deadline = max(0, e[uid] - send_time)
    deadline_ratio = (time_until_deadline / window_len) * DEADLINE_RATIO_SCALE
    importance = cnt[uid]
    
    # 返回优先级元组：发送时间越早、截止时间越紧迫、任务量越大的任务优先级越高
    return (send_time, deadline_ratio, -importance)


def peek_top_k_npus(npu_heap_st, cur_time_st, k_peek=TOP_K_NPU_PEEK):
    """
    查看每个服务器类型中最空闲的K个NPU（不弹出堆）
    
    参数:
        npu_heap_st: 服务器类型的NPU空闲时间堆
        cur_time_st: 服务器类型的NPU当前时间数组
        k_peek: 要查看的NPU数量
    
    返回:
        最空闲的K个NPU列表，每个元素为（空闲时间，NPU索引）
    """
    res = []
    tmp = []
    cnt = 0
    
    # 从堆中弹出元素检查，但不永久移除
    while npu_heap_st and cnt < k_peek:
        t, nid = heapq.heappop(npu_heap_st)
        if cur_time_st[nid] != t:
            continue  # 忽略过时的堆元素
        res.append((t, nid))
        tmp.append((t, nid))
        cnt += 1
    
    # 将弹出的元素重新放回堆中
    for item in tmp:
        heapq.heappush(npu_heap_st, item)
    
    # 如果堆为空，直接使用cur_time_st中的信息
    if not res:
        for nid, t in enumerate(cur_time_st):
            res.append((t, nid))
            if len(res) >= k_peek:
                break
    
    return res


def postprocess_merge(outputs, a, b, m, MERGE_MAX_GAP=MERGE_MAX_GAP):
    """
    后处理：合并同一NPU上时间间隔小的连续请求，减少迁移次数
    
    参数:
        outputs: 初始调度输出
        a, b, m: 全局参数
        MERGE_MAX_GAP: 允许合并的最大时间间隔
    
    返回:
        合并后的调度输出
    """
    new_outputs = []
    for uid, ops in enumerate(outputs):
        if not ops:
            new_outputs.append([])
            continue
        
        merged = []
        cur = list(ops[0])  # 当前正在构建的合并请求
        
        for rec in ops[1:]:
            # 尝试合并同一服务器同一NPU上的连续请求
            if rec[1] == cur[1] and rec[2] == cur[2]:
                time_gap = rec[0] - cur[0]
                if time_gap <= MERGE_MAX_GAP:
                    totalB = cur[3] + rec[3]
                    au = a[uid]
                    bu = b[uid]
                    m_server = m[cur[1] - 1]  # 服务器内存
                    
                    # 检查合并后是否满足内存约束
                    if au * totalB + bu <= m_server:
                        cur[3] = totalB  # 合并批大小
                        continue
            
            # 无法合并，添加当前请求，开始新的合并
            merged.append(tuple(cur))
            cur = list(rec)
        
        # 添加最后一个请求
        merged.append(tuple(cur))
        new_outputs.append(merged)
    
    return new_outputs


def lazy_event_scheduler(N, g, k, m, M, s, e, cnt, latency, a, b):
    """
    懒事件调度器主函数
    
    参数:
        N: 服务器类型数量
        g: 每个服务器类型的NPU数量列表
        k: 每个服务器类型的推理速度系数列表
        m: 每个服务器类型的NPU内存大小列表
        M: 用户数量
        s: 用户起始时间列表
        e: 用户截止时间列表
        cnt: 用户总样本数列表
        latency: 通信延迟矩阵
        a, b: 内存模型参数
    
    返回:
        每个用户的调度计划
    """
    # 初始化数据结构
    outputs = [[] for _ in range(M)]  # 每个用户的输出列表
    
    # 为每个服务器类型初始化NPU空闲时间堆和当前时间数组
    npu_heap = []
    cur_time = []
    for st in range(N):
        h = []
        times = [0] * g[st]  # 所有NPU初始空闲时间为0
        for nid in range(g[st]):
            heapq.heappush(h, (0, nid))
        npu_heap.append(h)
        cur_time.append(times)
    
    last_assign = [None] * M  # 记录每个用户上次分配的服务器和NPU
    event_queue = []          # 事件优先级队列
    counter = 0               # 用于打破优先级平局的计数器
    
    # 为每个用户创建初始调度事件
    for uid in range(M):
        pr = make_event_priority(s[uid], uid, s, e, cnt)
        heapq.heappush(event_queue, (pr[0], pr[1], pr[2], counter, s[uid], uid, cnt[uid]))
        counter += 1
    
    # 主调度循环
    while event_queue:
        _, _, _, _, send_time, uid, remaining = heapq.heappop(event_queue)
        
        # 如果该用户已完成所有请求，跳过
        if remaining <= 0:
            continue
        
        # 确保发送时间不早于用户起始时间
        if send_time < s[uid]:
            send_time = s[uid]
        
        best = None
        tried_st_nid = set()  # 记录已尝试的服务器-NPU组合
        
        # 策略1：优先考虑上次分配的服务器和NPU（减少迁移）
        if last_assign[uid] is not None:
            st, npu_id = last_assign[uid]
            t_recv = send_time + latency[st][uid]  # 请求到达时间
            best_B_info = choose_best_B_candidate(st, uid, remaining, t_recv, cur_time[st][npu_id],
                                                  k, m, a, b, latency, e, N, g)
            if best_B_info is not None:
                _, B, t_start, t_proc, t_end, mem_req, proj_end = best_B_info
                best = (proj_end, st, npu_id, B, t_start, t_end, mem_req, proj_end)
                tried_st_nid.add((st, npu_id))
        
        # 策略2：如果没有找到合适的，检查所有服务器类型中最空闲的NPU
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
        
        # 如果仍未找到合适的NPU，延迟发送时间并重新调度
        if best is None:
            heapq.heappush(event_queue, (send_time + 1, 0, -cnt[uid], counter, send_time + 1, uid, remaining))
            counter += 1
            continue
        
        # 找到了最佳调度，更新状态
        _, st, npu_id, B, t_start, t_end, mem_req, proj_end = best
        
        # 记录调度决策（注意：服务器和NPU索引从1开始）
        outputs[uid].append((send_time, st + 1, npu_id + 1, B))
        
        # 更新NPU的空闲时间
        cur_time[st][npu_id] = t_end
        heapq.heappush(npu_heap[st], (t_end, npu_id))
        
        # 记录用户的上次分配
        last_assign[uid] = (st, npu_id)
        remaining -= B
        
        # 如果用户还有剩余样本，创建下一个调度事件
        if remaining > 0:
            # 根据通信延迟计算下一次可发送时间
            next_send = send_time + latency[st][uid] + 1
            pr = make_event_priority(next_send, uid, s, e, cnt)
            heapq.heappush(event_queue, (pr[0], pr[1], pr[2], counter, next_send, uid, remaining))
            counter += 1
    
    # 后处理：合并请求以减少迁移次数
    outputs = postprocess_merge(outputs, a, b, m, MERGE_MAX_GAP)
    
    return outputs


def print_outputs(outputs):
    """
    按指定格式打印输出
    
    参数:
        outputs: 调度输出
    """
    for user_out in outputs:
        print(len(user_out))
        if not user_out:
            print()
            continue
        
        parts = []
        last_time = -1
        
        # 确保时间严格递增
        for t, st, npu, B in user_out:
            if t <= last_time:
                t = last_time + 1
            last_time = t
            parts.extend([str(int(t)), str(st), str(npu), str(int(B))])
        
        print(" ".join(parts))


if __name__ == "__main__":
    # 读取输入
    parsed = read_input()
    if parsed is None:
        sys.exit(0)
    
    N, g, k, m, M, s, e, cnt, latency, a, b = parsed
    
    # 运行调度算法
    outputs = lazy_event_scheduler(N, g, k, m, M, s, e, cnt, latency, a, b)
    
    # 输出结果
    print_outputs(outputs)