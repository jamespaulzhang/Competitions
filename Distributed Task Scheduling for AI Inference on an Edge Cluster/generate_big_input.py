import random

def generate_big_input(N=8, M=200, seed=42, filename="input.txt"):
    """
    生成大型测试用例文件
    
    参数:
        N: 服务器类型数量（默认为8，范围1-10）
        M: 用户数量（默认为200，范围1-500）
        seed: 随机种子（默认为42，确保结果可复现）
        filename: 输出文件名（默认为"input.txt"）
    
    生成内容:
        1. 服务器配置（N行，每行：NPU数量 推理速度系数 内存大小）
        2. 用户需求（M行，每行：起始时间 截止时间 样本总数）
        3. 通信延迟矩阵（N行，每行M个延迟值）
        4. 模型参数（M行，每行：a_i b_i）
    """
    # 设置随机种子，确保生成的数据可复现
    random.seed(seed)
    
    with open(filename, "w") as f:
        # 1. 写服务器类型数量（N）
        f.write(f"{N}\n")
        
        # 2. 为每个服务器类型生成配置
        for i in range(N):
            # gi: 每个服务器的NPU数量（4-8个）
            gi = random.randint(4, 8)
            # ki: 推理速度系数（2-8，整数）
            ki = random.randint(2, 8)
            # mi: 每个NPU的内存大小（8000-20000 MB）
            mi = random.randint(8000, 20000)
            f.write(f"{gi} {ki} {mi}\n")
        
        # 3. 写用户数量（M）
        f.write(f"{M}\n")
        
        # 4. 为每个用户生成需求
        for i in range(M):
            # si: 用户起始时间（0-100000毫秒）
            si = random.randint(0, 100000)
            # 时间窗口长度（20000-100000毫秒）
            duration = random.randint(20000, 100000)
            # ei: 用户截止时间（起始时间 + 窗口长度）
            ei = si + duration
            # cnti: 需要处理的样本总数（1000-6000个）
            cnti = random.randint(1000, 6000)
            f.write(f"{si} {ei} {cnti}\n")
        
        # 5. 生成通信延迟矩阵（N×M矩阵）
        # 每个延迟值在10-20毫秒之间
        for i in range(N):
            # 为每个服务器类型生成M个延迟值（对应M个用户）
            latency_row = " ".join(str(random.randint(10, 20)) for _ in range(M))
            f.write(f"{latency_row}\n")
        
        # 6. 生成模型参数（每个用户的a_i和b_i）
        for i in range(M):
            # ai: 内存与批大小的线性系数（10-20）
            ai = random.randint(10, 20)
            # bi: 内存与批大小的常数项（100-200）
            bi = random.randint(100, 200)
            f.write(f"{ai} {bi}\n")
    
    print(f"测试用例已生成并保存到 {filename}")
    print(f"服务器类型: {N}, 用户数量: {M}")


# 调用生成函数
# 默认生成包含8种服务器类型和200个用户的测试用例
if __name__ == "__main__":
    generate_big_input()
