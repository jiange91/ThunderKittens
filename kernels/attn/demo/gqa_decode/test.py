import gqa_decode
import csv
import torch
import numpy as np
import math
import heapq
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
from scheduler_v2 import backward_schedule
from scheduler import sample_schedule_generator, priority_schedule_tasks, visualize_schedule, create_arguments_from_task_schedule
from timings import save_gantt_chart
from graphviz import Digraph
from scheduler_regression import estimate_schedule_length


torch.manual_seed(0)

D = 128
PAGE_SIZE = 256
# H = 16                  # set by q_heads
NUM_PAGES = 10000        # number of pages in cache
NUM_PROCESSORS = 132    # number of processors
MAX_NUM_PAGES = 65536 // PAGE_SIZE

ENABLE_TIMINGS = True
TIMING_CLOCK_RATE_MHZ = 1800

PARTIAL_LOAD_BYTES = 2 * PAGE_SIZE // 8 * D * 2
REDUCTION_LOAD_BYTES = 16 * D * 4 + 16 * 4
FINAL_STORE_BYTES = 16 * D * 2
SCRATCH_STORE_BYTES = 16 * D * 4 + 16 * 4

def init_arguments(seq_lengths: List[int], new_tokens: int, q_heads: int=16):

    B = len(seq_lengths)

    # Need to initialize QRot, QV, K_cache, V_cache, Lengths, Table    
    Q       = torch.randn(B, new_tokens, q_heads, D, dtype=torch.bfloat16, device='cuda')
    K_cache = torch.randn(NUM_PAGES, PAGE_SIZE, D, dtype=torch.bfloat16, device='cuda')
    V_cache = torch.randn(NUM_PAGES, PAGE_SIZE, D, dtype=torch.bfloat16, device='cuda')
    Lengths = torch.tensor(seq_lengths, dtype=torch.int32, device='cuda')
    Table = torch.randint(0, NUM_PAGES, (B, MAX_NUM_PAGES), dtype=torch.int32, device='cuda')

    return Q, K_cache, V_cache, Lengths, Table

def create_thundergqa_arguments(seq_lengths, new_tokens, q_heads = 16):
    # Processor assignment heuristic: assign processors proportionally to sequence lengths.
    t0 = time.time()
    processor_assignments = [max(math.floor(s / sum(seq_lengths) * NUM_PROCESSORS), 1) for s in seq_lengths]
    while sum(processor_assignments) < NUM_PROCESSORS:
        min_idx = processor_assignments.index(max(processor_assignments))
        processor_assignments[min_idx] += 1
    new_tokens_for_estimate = new_tokens if q_heads == 16 else new_tokens // 2
    processor_assignments = sorted([(estimate_schedule_length(p, new_tokens_for_estimate, s), p, s, i) for i, (p, s) in enumerate(zip(processor_assignments, seq_lengths))])
    while len(seq_lengths) > 1:
        best, worst = processor_assignments[0], processor_assignments[-1]
        if best[1]-1 == 0: break
        new_t0, new_tn1 = estimate_schedule_length(best[1]-1, new_tokens_for_estimate, best[2]), estimate_schedule_length(worst[1]+1, new_tokens_for_estimate, worst[2])
        new_time = max(new_t0, new_tn1)
        if new_time < worst[0]:
            processor_assignments[0] = (new_t0, best[1]-1, best[2], best[-1])
            processor_assignments[-1] = (new_tn1, worst[1]+1, worst[2], worst[-1])
            processor_assignments = sorted(processor_assignments)
        else:
            break
    num_processors = [None for _ in seq_lengths]
    for _, p, s, i in processor_assignments:
        num_processors[i] = min(p, s//128)
    # Create schedule
    start_processors = [sum(num_processors[:i]) for i in range(len(num_processors))]
    scheduled_tasks = []
    partial_uid, reduction_uid = 0, NUM_PROCESSORS
    for batch_id, (seq_l, start_p, num_p) in enumerate(zip(seq_lengths, start_processors, num_processors)):
        new_tasks, partial_uid, reduction_uid = backward_schedule(
            list(range(start_p, start_p + num_p)), batch_id, seq_l, list(range(new_tokens)), partial_uid, reduction_uid, q_heads
        )
        scheduled_tasks.extend(new_tasks)
    t1 = time.time()
    print(f'Time taken to create schedule: {(t1-t0)*1000} ms')
    Instructions, O_scratch, Lvec_scratch, Semaphore, Timings = create_arguments_from_task_schedule(
        scheduled_tasks, new_tokens, num_processors=NUM_PROCESSORS, enable_timings=ENABLE_TIMINGS, q_heads=q_heads
    )
    visualize_schedule(scheduled_tasks, NUM_PROCESSORS)
    return Instructions, O_scratch, Lvec_scratch, Semaphore, Timings

def run_thundergqa(Q, K_cache, V_cache, Lengths, Table, Instructions, O_scratch, Lvec_scratch, Semaphore, Timings, tic=None):
    q_heads = Q.shape[2]
    if tic is None:
        Semaphore.zero_()
        tic = 1
    O = torch.zeros_like(Q)
    softmax_scale = 1.0 / math.sqrt(D)
    torch.cuda.synchronize()
    gqa_decode_fn = gqa_decode.gqa_decode_8_heads if q_heads == 8 else None
    if Timings is not None:
        gqa_decode_fn(Instructions, Q, K_cache, V_cache, Table, O, O_scratch, Lvec_scratch, Semaphore, softmax_scale, tic, Timings)
        gqa_decode_fn(Instructions, Q, K_cache, V_cache, Table, O, O_scratch, Lvec_scratch, Semaphore, softmax_scale, 1-tic, Timings)
    else:
        gqa_decode_fn(Instructions, Q, K_cache, V_cache, Table, O, O_scratch, Lvec_scratch, Semaphore, softmax_scale, tic)
        gqa_decode_fn(Instructions, Q, K_cache, V_cache, Table, O, O_scratch, Lvec_scratch, Semaphore, softmax_scale, 1-tic)
    torch.cuda.synchronize()
    return O, Timings

def profile_thundergqa(Q, K_cache, V_cache, Lengths, Table, Instructions, O_scratch, Lvec_scratch, Semaphore, Timings, ITERS=100):
    q_heads = Q.shape[2]
    Semaphore.zero_()
    O = torch.zeros_like(Q)
    softmax_scale = 1.0 / math.sqrt(D)
    # execute once to warm up
    gqa_decode_fn = gqa_decode.gqa_decode_8_heads if q_heads == 8 else None
    if Timings is not None:
        gqa_decode_fn(Instructions, Q, K_cache, V_cache, Table, O, O_scratch, Lvec_scratch, Semaphore, softmax_scale, 1, Timings)
    else:
        gqa_decode_fn(Instructions, Q, K_cache, V_cache, Table, O, O_scratch, Lvec_scratch, Semaphore, softmax_scale, 1)
    torch.cuda.synchronize()
    t0 = time.time()
    for it in range(ITERS):
        if Timings is not None:
            gqa_decode_fn(Instructions, Q, K_cache, V_cache, Table, O, O_scratch, Lvec_scratch, Semaphore, softmax_scale, it%2, Timings)
        else:
            gqa_decode_fn(Instructions, Q, K_cache, V_cache, Table, O, O_scratch, Lvec_scratch, Semaphore, softmax_scale, it%2)
    torch.cuda.synchronize()
    t1 = time.time()
    return (t1-t0) / ITERS

def run_gqa_torch(Q, K_cache, V_cache, Lengths, Table):
    q_heads = Q.shape[2]
    full_K = K_cache[Table].reshape(Q.shape[0], -1, Q.shape[-1])
    full_V = V_cache[Table].reshape(Q.shape[0], -1, Q.shape[-1])
    softmax_scale = 1.0 / math.sqrt(D)
    O = torch.zeros_like(Q)
    for b, l in enumerate(Lengths):
        # assert Q.shape[1] == 1, "Q must have shape (B, 1, H, D) for the time being."
        mask = torch.ones(Q.shape[1], l, dtype=torch.bool).tril(diagonal=l-Q.shape[1]).to(Q.device)
        O[b:b+1] = torch.nn.functional.scaled_dot_product_attention(
            Q[b:b+1].transpose(1, 2),
            full_K[b:b+1, :l].unsqueeze(-2).repeat((1,1,q_heads,1)).transpose(1, 2),
            full_V[b:b+1, :l].unsqueeze(-2).repeat((1,1,q_heads,1)).transpose(1, 2),
            is_causal=False,
            attn_mask=mask,
            scale=softmax_scale
        ).transpose(1, 2)
    return O

def save_estimated_bandwidth_chart(Timings, Instructions, bin_width_us=0.25, name=None):
    timings_us = Timings.float().cpu().numpy() / TIMING_CLOCK_RATE_MHZ
    instructions = Instructions.cpu().numpy()

    valid_end_times = timings_us[:, :, 63]
    max_time_us = float(valid_end_times.max()) if valid_end_times.size else 0.0
    if max_time_us <= 0:
        print("Skipping bandwidth plot: no valid timing data.")
        return

    num_bins = max(1, int(np.ceil(max_time_us / bin_width_us)))
    bin_edges = np.linspace(0.0, num_bins * bin_width_us, num_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    load_bw_gbps = np.zeros(num_bins, dtype=np.float64)
    store_bw_gbps = np.zeros(num_bins, dtype=np.float64)
    total_load_bytes = np.zeros(num_bins, dtype=np.float64)
    total_store_bytes = np.zeros(num_bins, dtype=np.float64)
    task_rows = []

    for proc in range(instructions.shape[0]):
        for instr in range(instructions.shape[1]):
            opcode = int(instructions[proc, instr, 0])
            if opcode not in (1, 2):
                continue

            start_time = float(timings_us[proc, instr, 0])
            end_time = float(timings_us[proc, instr, 63])
            if start_time <= 0 or end_time <= start_time:
                continue

            duration = end_time - start_time
            load_bytes = 0.0
            event_bytes = PARTIAL_LOAD_BYTES if opcode == 1 else REDUCTION_LOAD_BYTES
            for event_id in range(32, 56):
                event_time = float(timings_us[proc, instr, event_id])
                if event_time <= 0:
                    continue
                load_bytes += event_bytes

            if opcode == 1:
                dst = int(instructions[proc, instr, 2])
            else:
                dst = int(instructions[proc, instr, 3])
            store_bytes = FINAL_STORE_BYTES if dst >= 0 else SCRATCH_STORE_BYTES

            start_bin = max(0, int(np.floor(start_time / bin_width_us)))
            end_bin = min(num_bins - 1, int(np.floor((end_time - 1e-12) / bin_width_us)))

            for bin_idx in range(start_bin, end_bin + 1):
                overlap_start = max(start_time, bin_edges[bin_idx])
                overlap_end = min(end_time, bin_edges[bin_idx + 1])
                overlap = max(0.0, overlap_end - overlap_start)
                if overlap > 0:
                    frac = overlap / duration
                    total_load_bytes[bin_idx] += load_bytes * frac
                    total_store_bytes[bin_idx] += store_bytes * frac
                    load_bw_gbps[bin_idx] += (load_bytes / duration) / 1e3
                    store_bw_gbps[bin_idx] += (store_bytes / duration) / 1e3

            task_rows.append({
                "proc": proc,
                "instr": instr,
                "opcode": opcode,
                "start_time_us": start_time,
                "end_time_us": end_time,
                "duration_us": duration,
                "load_bytes": load_bytes,
                "store_bytes": store_bytes,
                "load_bw_gbps": (load_bytes / duration) / 1e3,
                "store_bw_gbps": (store_bytes / duration) / 1e3,
                "total_bw_gbps": ((load_bytes + store_bytes) / duration) / 1e3,
            })

    total_bw_gbps = load_bw_gbps + store_bw_gbps

    fig, ax = plt.subplots(figsize=(15, 4), dpi=200)
    ax.plot(bin_centers, total_bw_gbps, color="#1f3c88", linewidth=1.8, label="Total")
    ax.plot(bin_centers, load_bw_gbps, color="#1F01B9", linewidth=1.2, alpha=0.9, label="Load")
    ax.plot(bin_centers, store_bw_gbps, color="#E07A5F", linewidth=1.2, alpha=0.9, label="Store")
    ax.fill_between(bin_centers, total_bw_gbps, color="#1f3c88", alpha=0.12)
    ax.set_xlabel("Time (microseconds)")
    ax.set_ylabel("Estimated Aggregate BW (GB/s)")
    ax.set_title("Estimated Aggregate Memory Bandwidth from ThunderGQA Timings")
    ax.grid(alpha=0.2, linewidth=0.5)
    ax.legend()
    plt.tight_layout()
    timestamp = int(time.time())
    if name is not None:
        plt.savefig(f'bandwidth_{name}_{timestamp}.png', dpi=200)
        csv_name = f'bandwidth_{name}_{timestamp}.csv'
        events_name = f'bandwidth_events_{name}_{timestamp}.csv'
    else:
        plt.savefig(f'bandwidth_{timestamp}.png', dpi=200)
        csv_name = f'bandwidth_{timestamp}.csv'
        events_name = f'bandwidth_events_{timestamp}.csv'
    plt.close(fig)

    with open(csv_name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_us", "load_bw_gbps", "store_bw_gbps", "total_bw_gbps", "load_bytes", "store_bytes"])
        for idx in range(num_bins):
            writer.writerow([
                float(bin_centers[idx]),
                float(load_bw_gbps[idx]),
                float(store_bw_gbps[idx]),
                float(total_bw_gbps[idx]),
                float(total_load_bytes[idx]),
                float(total_store_bytes[idx]),
            ])

    with open(events_name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "proc",
            "instr",
            "opcode",
            "start_time_us",
            "end_time_us",
            "duration_us",
            "load_bytes",
            "store_bytes",
            "load_bw_gbps",
            "store_bw_gbps",
            "total_bw_gbps",
        ])
        for row in task_rows:
            writer.writerow([
                row["proc"],
                row["instr"],
                row["opcode"],
                row["start_time_us"],
                row["end_time_us"],
                row["duration_us"],
                row["load_bytes"],
                row["store_bytes"],
                row["load_bw_gbps"],
                row["store_bw_gbps"],
                row["total_bw_gbps"],
            ])

def main(seq_lengths, new_tokens, q_heads=16):
    print(f' ----------- starting seq_lengths: {seq_lengths} new_tokens: {new_tokens} q_heads: {q_heads} -----------')
    seq_lengths = sorted(seq_lengths)
    Q, K_cache, V_cache, Lengths, Table = init_arguments(seq_lengths, new_tokens, q_heads)
    ref = run_gqa_torch(Q, K_cache, V_cache, Lengths, Table)
    Instructions, O_scratch, Lvec_scratch, Semaphore, Timings = create_thundergqa_arguments(seq_lengths, new_tokens, q_heads)
    O, Timings = run_thundergqa(Q, K_cache, V_cache, Lengths, Table, Instructions, O_scratch, Lvec_scratch, Semaphore, Timings)
    print("ref mean:", torch.mean(ref.abs()))
    print("Kernel output mean", torch.mean(O.abs()))
    print("Max absolute diff", torch.max(torch.abs(O - ref)))
    print("Avg absolute diff", torch.mean(torch.abs(O - ref)))

    time_per_iter = profile_thundergqa(Q, K_cache, V_cache, Lengths, Table, Instructions, O_scratch, Lvec_scratch, Semaphore, Timings)
    print(f"Time per iter: {time_per_iter*1000} ms")

    save_gantt_chart(Timings, Instructions, name='new')
    save_estimated_bandwidth_chart(Timings, Instructions, name='new')

if __name__ == "__main__":
    # main([4641,45118,1730,1696], 4, 8)
    main([65536], 1, 8)
    # main([512]*64, 2, 8)
    # main([4096]*132, 4, 8)
    # main([871,568,711,329,617,1015,348,978,543,837,650,1020,924,679,560,497,650,406,381,423,511,423,569,943,645,820,829,883,937,765,711,847,722,546,519,279,516,315,664,845,850,546,670,871,527,329,446,764,582,1011,453,655,532,985,1019,810,317,305,949,317,669,768,530,349], 4, 8)
