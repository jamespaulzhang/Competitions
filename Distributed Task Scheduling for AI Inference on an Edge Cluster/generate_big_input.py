import random

def generate_big_input(N=8, M=200, seed=42, filename="input.txt"):
    """
    Generate a large test case file
    
    Args:
        N: number of server types (default 8, range 1-10)
        M: number of users (default 200, range 1-500)
        seed: random seed (default 42, for reproducibility)
        filename: output file name (default "input.txt")
    
    Generated content:
        1. Server configs (N lines: NPU count, speed coefficient, memory size)
        2. User demands (M lines: start time, deadline, total samples)
        3. Communication latency matrix (N lines of M values)
        4. Model parameters (M lines: a_i b_i)
    """
    # Set the random seed so the data is reproducible
    random.seed(seed)
    
    with open(filename, "w") as f:
        # 1. Write the number of server types (N)
        f.write(f"{N}\n")
        
        # 2. Generate the configuration of each server type
        for i in range(N):
            # gi: number of NPUs per server (4-8)
            gi = random.randint(4, 8)
            # ki: inference speed coefficient (integer, 2-8)
            ki = random.randint(2, 8)
            # mi: memory size of each NPU (8000-20000 MB)
            mi = random.randint(8000, 20000)
            f.write(f"{gi} {ki} {mi}\n")
        
        # 3. Write the number of users (M)
        f.write(f"{M}\n")
        
        # 4. Generate each user's demand
        for i in range(M):
            # si: user start time (0-100000 ms)
            si = random.randint(0, 100000)
            # Time window length (20000-100000 ms)
            duration = random.randint(20000, 100000)
            # ei: user deadline (start time + window length)
            ei = si + duration
            # cnti: total samples to process (1000-6000)
            cnti = random.randint(1000, 6000)
            f.write(f"{si} {ei} {cnti}\n")
        
        # 5. Generate the communication latency matrix (N x M)
        # Each latency is between 10 and 20 ms
        for i in range(N):
            # M latency values per server type (one per user)
            latency_row = " ".join(str(random.randint(10, 20)) for _ in range(M))
            f.write(f"{latency_row}\n")
        
        # 6. Generate model parameters (a_i and b_i for each user)
        for i in range(M):
            # ai: linear coefficient of memory vs. batch size (10-20)
            ai = random.randint(10, 20)
            # bi: constant term of memory vs. batch size (100-200)
            bi = random.randint(100, 200)
            f.write(f"{ai} {bi}\n")
    
    print(f"Test case generated and saved to {filename}")
    print(f"Server types: {N}, users: {M}")


# Call the generator
# By default, generate a test case with 8 server types and 200 users
if __name__ == "__main__":
    generate_big_input()
