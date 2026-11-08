# Distributed Task Scheduling for AI Inference on an Edge Cluster

> Competition: [Huawei 2025 France Tech Arena](https://huawei.agorize.com/en/challenges/2025-france-tech-arena) — **Light Chaser** track · Round 1 (online)
> Language: Python 3 (standard library only) · Limits: 30 s / 512 MB

*Version française : [README.md](README.md)*

---

## 1. Problem overview

Several users submit AI inference requests at different times. The cluster has **N types of heterogeneous servers**: a server of type `i` has `g_i` NPUs, a speed coefficient `k_i` and `m_i` MB of memory per NPU. For each user, we must build a sending plan — when to send, how many samples (batch size) and to which NPU of which server — so that every user gets its `cnt_i` samples processed within its time window `[s_i, e_i)`.

Main constraints and mechanisms:

| Item | Rule |
|---|---|
| Inference time | a batch of size `B` takes `⌈B / (k_i·√B)⌉` ms |
| Memory | `a_i × B + b_i ≤ m_server` (`a_i`, `b_i`: parameters of the user's model) |
| Network latency | user `j` → server type `i`: `latency[i][j]` ms; the next request can be sent at `x + latency + 1` |
| NPU queue | sorted by arrival time (ties broken by user ID); every millisecond, resources are allocated in order as long as memory allows |
| Output format | `1 ≤ T_i ≤ 300` requests per user, strictly increasing send times, `time_1 ≥ s_i`, batch sizes summing to `cnt_i` |

### Scoring

```
Score = h(K) × Σ_i h((end_i − e_i)/(e_i − s_i)) × p(move_i) × q(i) × 10000

h(x) = 2^(−x/100)    # lateness penalty (K = number of late users)
p(x) = 2^(−x/200)    # migration penalty (move_i = number of NPU switches)
q(x) = 2^(−x/5000)   # user weight (smaller ID = more important)
```

The goal is therefore to **finish early, avoid missing deadlines and minimize migrations**.

The full problem statement (English and Chinese) is in the `problem-statement/` folder.

---

## 2. Folder structure

```
Distributed Task Scheduling for AI Inference on an Edge Cluster/
├── lazy_event_scheduler_optimized.py   # Main algorithm: lazy event scheduler (submitted code)
├── validator.py                        # Local scorer: simulates NPU queues and memory, computes the score
├── generate_big_input.py               # Random generator for large test instances
├── input.txt                           # Sample input (official example)
├── output.txt                          # Sample output
└── problem-statement/
    ├── LightChaser - Problem round 1.pdf
    └── 边缘集群上用于AI推理的分布式任务调度.pdf   # Chinese version
```

---

## 3. Approach: Lazy Event Scheduler

The solution is a **greedy, event-driven simulation**. A min-heap holds the "next possible send" event of each user. At each step, the most urgent event is popped, the best (server, NPU, batch size) combination is chosen, and the user's next event is scheduled.

### 3.1 Event priority
Each event is ordered by a triple:

1. **Send time** — earlier first;
2. **Remaining window fraction** `(e_i − t) / (e_i − s_i)` — more urgent first;
3. **Workload** `cnt_i` — larger first.

### 3.2 NPU selection (avoid migrations first)
1. **Sticky assignment**: if the user already has an NPU, reuse it first, which avoids any migration penalty;
2. **Top-K candidates**: otherwise, for each server type, take the `K = 3` NPUs that become free earliest from a free-time heap, instead of scanning every NPU.

### 3.3 Batch size selection
- The memory bound gives `B_max = min(remaining samples, ⌊(m − b_i)/a_i⌋, 1000)`;
- Candidates: `{B_max, B_max/2, B_max/4, B_max/8, B_max/16}`;
- For each candidate, estimate the **projected completion time** (end of the current batch + time to process the rest at the maximum batch size) and keep the smallest.

Since inference time grows roughly as `√B / k`, larger batches are cheaper per sample, so the algorithm naturally favors the largest batch that fits in memory.

### 3.4 Wait and retry
If no option is feasible at the current time (e.g. not enough memory), the event is pushed back by 1 ms and reinserted into the heap.

### 3.5 Post-processing merge
Consecutive requests from the same user to the same NPU, sent at most `MERGE_MAX_GAP` (4 ms) apart, are merged into a single request when memory allows. This reduces the number of requests.

### Complexity
Each event examines only `N × K` candidates and a constant number of batch sizes. The total cost is about `O(R · N · K · log G)` (`R`: number of requests, `G`: total number of NPUs), far below the 30 s limit.

### Tunable parameters
At the top of `lazy_event_scheduler_optimized.py`:

| Parameter | Default | Meaning |
|---|---|---|
| `MAX_B_LIMIT` | 1000 | Maximum batch size (problem constraint) |
| `TOP_K_NPU_PEEK` | 3 | Number of least-busy NPUs examined per server type |
| `MERGE_MAX_GAP` | 4 | Maximum gap (ms) for post-processing merge |
| `DEADLINE_RATIO_SCALE` | 1.5 | Scaling factor of the window fraction (event priority) |

---

## 4. Usage

Requirements: Python 3.8+, no external dependencies.

**Run the scheduler** (reads standard input, writes to standard output):

```bash
python3 lazy_event_scheduler_optimized.py < input.txt > output.txt
```

**Score locally**:

```bash
python3 validator.py input.txt output.txt
# without arguments: runs the built-in demo
python3 validator.py
```

The scorer checks the output's validity (send-time order, NPU indices, memory, total samples, etc.). It then simulates each NPU's queue and memory millisecond by millisecond. It prints the total score, the number `K` of late users, and each user's completion time and migration count.

**Generate a large test instance**:

```bash
python3 generate_big_input.py   # default N=8, M=200, seed=42
```

> ⚠️ The generator writes to `input.txt` by default and **overwrites** the official example. Change the `filename` parameter first.
> Some generator ranges (`k ∈ [2,8]`, `m ∈ [8000,20000]`, times up to 200,000 ms) exceed the official constraints; they are meant for stress testing.

---

## 5. Local test results

| Instance | Users | Requests | Late users K | Migrations | Score | Run time |
|---|---|---|---|---|---|---|
| Official example `input.txt` | 3 | 11 | 0 | 0 | 30,200.13 | < 0.1 s |
| `generate_big_input.py` (N=8, M=200, seed=42) | 200 | 801 | 0 | 0 | 1,986,095.35 | ≈ 0.04 s |

*Scores from the local `validator.py`, not from the official evaluation.*

---

## 6. Possible improvements

- Include the user weight `q(i)` in `make_event_priority`, to favor small IDs when they conflict;
- Explicitly check and cap the number of requests per user (`T_i ≤ 300`);
- Tune the parameters (merging, batch selection…) with a grid search over several random instances;
- Refine the greedy solution with local search or simulated annealing.

---

## 7. References

- Competition page: <https://huawei.agorize.com/en/challenges/2025-france-tech-arena>
- Problem statement: `problem-statement/LightChaser - Problem round 1.pdf`
