# 2. Supporting distributed training

This page is the infrastructure view of multi-node PyTorch training: what traffic each
parallelism strategy puts on which link, how jobs start under Slurm, which NCCL knobs ops
engineers actually touch, and how to debug hangs, slow steps and failed nodes.

Maps to the posting: *"Support and optimize distributed training workloads (e.g., PyTorch),
including multi-node, multi-GPU jobs that depend on efficient GPU interconnects and
collective communication (e.g., NCCL)."*

The hardware links (NVLink, PCIe, NUMA) and the NCCL/MPI software stack are covered in
[Multi-GPU and NCCL](../notes/05-multi-gpu.md) and
[How GPUs talk to each other](../notes/10-multi-gpu-communication.md). The fabric between
nodes is in [InfiniBand and Ethernet fabrics](03-interconnects.md).

## Parallelism strategies and the traffic they create

Every strategy splits something across GPUs and pays for it with a collective. The
infrastructure question is always: **how many bytes, how often, and over which link?**

| Strategy | What is split | Collectives per step | Volume | Where it should run |
|---|---|---|---|---|
| **DDP** (data parallel) | the batch; every GPU holds the full model | all-reduce of gradients (bucketed, overlapped with backward) | ~2 × model size per GPU per step | anywhere; tolerates the inter-node network |
| **FSDP / ZeRO-3** | parameters, gradients, optimizer state | all-gather params (forward and backward), reduce-scatter grads | ~3 × model size per GPU per step | intra-node preferred; HSDP shards in node, replicates across |
| **ZeRO-1/2** | optimizer state (and gradients) | reduce-scatter grads, all-gather params after the update | ~2 × model size | like DDP |
| **Tensor parallel (TP)** | each matmul's weights | all-reduce (or reduce-scatter + all-gather) of activations, **twice per layer**, forward and backward | large, latency-sensitive, on the critical path | **inside one NVLink domain only** |
| **Sequence / context parallel** | the sequence dimension | all-gather / reduce-scatter of activations; ring attention passes K/V between neighbours | grows with sequence length | NVLink, or a fast rail |
| **Pipeline parallel (PP)** | layers into stages | point-to-point send/recv of activations between stages | small (one activation tensor per micro-batch) | tolerates the inter-node network well |
| **Expert parallel (EP, MoE)** | experts | **all-to-all** of tokens, twice per MoE layer | bursty, uneven, hard on the fabric | NVLink domain, or a non-blocking fabric |

Rules of thumb that follow from the table:

- **TP stays inside a node** (or an NVL72 rack). It is on the critical path every layer.
- **PP and DP cross nodes.** PP sends little; DP all-reduce overlaps with backward.
- **All-to-all (MoE) is the hardest pattern for a fabric.** Every GPU talks to every
  other GPU at once, so oversubscription and congestion show up first here.
- Large jobs combine them ("3-D/4-D parallelism"): e.g. TP=8 inside a node, PP across a
  few nodes, DP (or FSDP) across the rest.

```mermaid
flowchart LR
    subgraph N0["Node 0 (NVLink)"]
        A0[GPU0..7<br/>TP group]
    end
    subgraph N1["Node 1 (NVLink)"]
        A1[GPU0..7<br/>TP group]
    end
    subgraph N2["Node 2 (NVLink)"]
        A2[GPU0..7<br/>TP group]
    end
    subgraph N3["Node 3 (NVLink)"]
        A3[GPU0..7<br/>TP group]
    end
    A0 -- "PP send/recv<br/>(IB)" --> A1
    A2 -- "PP send/recv<br/>(IB)" --> A3
    A0 <-. "DP all-reduce<br/>(IB, per rail)" .-> A2
    A1 <-. "DP all-reduce<br/>(IB, per rail)" .-> A3
```

*TP=8 inside each node, PP=2 across node pairs, DP=2 across the pairs. Only PP and DP
traffic touches InfiniBand.*

### Worked size: DDP on a 7B model

- Gradients in bf16: 7e9 × 2 bytes = 14 GB.
- Ring all-reduce sends ~2 × 14 = 28 GB per GPU per step.
- Each GPU with its own 400 Gb/s NIC (~50 GB/s, ~40–45 GB/s achieved): ~0.6–0.7 s of
  communication per step, if not overlapped. With good overlap and a long backward pass,
  most of it hides. If the backward pass is shorter than that, the network sets the step time.

## Launching: torchrun and rendezvous

`torchrun` starts one process per GPU and sets the environment that
`torch.distributed.init_process_group` reads.

| Variable | Meaning |
|---|---|
| `WORLD_SIZE` | total number of processes (GPUs) |
| `RANK` | this process's global id, 0 … WORLD_SIZE-1 |
| `LOCAL_RANK` | id within the node; selects the GPU |
| `LOCAL_WORLD_SIZE` | processes on this node |
| `MASTER_ADDR`, `MASTER_PORT` | where the TCP store (rank 0) listens |

**Rendezvous** is how processes find each other. The `c10d` backend runs a TCPStore on one
host; all ranks connect, exchange addresses, then NCCL builds its own connections
(bootstrapped over TCP, then IB/NVLink for data).

Two ways to launch under Slurm:

1. **`srun` starts every process directly** (one task per GPU). Map Slurm's variables to
   PyTorch's yourself. No torchrun, no extra layer.
2. **`srun` starts one torchrun per node**, and torchrun forks the per-GPU workers. Easier
   for elastic restarts; one more process layer.

| Slurm | PyTorch |
|---|---|
| `SLURM_PROCID` | `RANK` |
| `SLURM_LOCALID` | `LOCAL_RANK` |
| `SLURM_NTASKS` | `WORLD_SIZE` |
| `SLURM_NODEID` | node rank (torchrun `--node_rank`) |
| first host of `SLURM_JOB_NODELIST` | `MASTER_ADDR` |

### Example sbatch (one task per GPU)

```bash
#!/bin/bash
#SBATCH --job-name=train
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29500

# NCCL: log init once, stay quiet otherwise
export NCCL_DEBUG=WARN
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

srun --cpu-bind=cores --gpu-bind=closest \
  bash -c 'export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS;
           exec python train.py --config cfg.yaml'
```

### Example sbatch (one torchrun per node)

```bash
#SBATCH --nodes=4 --ntasks-per-node=1 --gpus-per-node=8 --cpus-per-task=96
head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)

srun torchrun \
  --nnodes="$SLURM_NNODES" --nproc-per-node=8 \
  --rdzv-backend=c10d --rdzv-endpoint="$head:29500" --rdzv-id="$SLURM_JOB_ID" \
  train.py
```

Common startup failures:

- **Hang at init** → a node cannot reach `MASTER_ADDR:MASTER_PORT` (firewall, wrong
  interface, hostname resolving to a non-routable address).
- **`Address already in use`** → two jobs on one node using the same port. Derive it
  from the job id: `MASTER_PORT=$((10000 + SLURM_JOB_ID % 50000))`.
- **Wrong GPU per rank** → `--gpu-bind` and `CUDA_VISIBLE_DEVICES` disagree with how
  the script picks `LOCAL_RANK`. Print `torch.cuda.current_device()` and the PCI bus id.

## NCCL internals that matter to operations

You do not need NCCL's source, but you need the vocabulary in its logs.

### Algorithms

| Algorithm | Shape | Good for |
|---|---|---|
| **Ring** | each GPU sends to the next; bandwidth-optimal | large messages |
| **Tree** | double binary tree across nodes; log(n) latency | small/medium messages at many nodes |
| **NVLS** | reduction done inside NVSwitch (H100+) | intra-node all-reduce; halves traffic |
| **NVLS-Tree** | NVLS inside nodes, tree across | multi-node on NVSwitch systems |
| **CollNet** | reduction inside the network switch (SHARP) | IB clusters with SHARP enabled |

NCCL picks per call from a tuning model. `NCCL_ALGO` overrides it; use only to test.

### Protocols

| Protocol | How | Trade-off |
|---|---|---|
| **LL** (low latency) | 8-byte stores with a flag in each | lowest latency, ~25–50% of peak bandwidth |
| **LL128** | 128-byte lines with a flag | near-peak bandwidth on NVLink; needs hardware ordering guarantees |
| **Simple** | large chunks plus memory fences | peak bandwidth, higher latency |

### Channels

A **channel** is one parallel lane of the collective, run by one CUDA block, with its own
ring/tree. More channels use more NICs and NVLinks at once but take SMs away from compute.
`NCCL_MIN_NCHANNELS`/`NCCL_MAX_NCHANNELS` bound it.

### Transports

| Transport | Used between | Path |
|---|---|---|
| **P2P** | GPUs in one node with P2P access | NVLink, or PCIe peer-to-peer |
| **SHM** | GPUs in one node without P2P | through host shared memory |
| **NET** | GPUs on different nodes | IB verbs, RoCE, sockets, or a net plugin |

With **GPUDirect RDMA (GDR)**, the NIC reads and writes GPU memory directly, so network
data never stages through host memory. Needs the `nvidia-peermem` kernel module (or
DMA-BUF with recent kernels and drivers) and a NIC close enough on PCIe
(`NCCL_NET_GDR_LEVEL`). The log line to look for is `NET/IB ... GDRDMA`.

**Net plugins** replace NCCL's built-in network code:

- **aws-ofi-nccl** maps NCCL onto libfabric, which drives **EFA** on AWS.
- **nccl-rdma-sharp-plugins** adds SHARP (CollNet) on NVIDIA InfiniBand.
- Cloud-specific plugins exist for GCP (gIB, TCPXO) and others.

If the plugin fails to load, NCCL **silently falls back to TCP sockets** and the job runs
5–20× slower. Always check the init log for `NET/Plugin` and `Using network`.

## NCCL environment variables

| Variable | What it does | When you touch it |
|---|---|---|
| `NCCL_DEBUG=INFO` (`WARN`, `TRACE`) | log level | `INFO` on any new cluster or new image |
| `NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,ENV` | limit which subsystems log | keep INFO readable |
| `NCCL_DEBUG_FILE=/path/nccl.%h.%p` | one log per host/pid | large jobs |
| `NCCL_SOCKET_IFNAME=eth0` (or `^lo,docker`) | interface for bootstrap and socket transport | multi-homed hosts, containers |
| `NCCL_IB_HCA=mlx5_0,mlx5_1` (or `^mlx5_4`) | which IB devices to use | exclude a storage/management HCA |
| `NCCL_IB_GID_INDEX=3` | GID index for RoCE (usually the RoCEv2 IPv4 entry) | RoCE clusters |
| `NCCL_TOPO_DUMP_FILE=topo.xml` | dump the detected topology | check NIC-GPU affinity |
| `NCCL_TOPO_FILE` | load a hand-written topology | VMs that hide the PCIe tree |
| `NCCL_ALGO=Ring` / `Tree` / `NVLS` | force an algorithm | benchmarking, working around a bug |
| `NCCL_PROTO=Simple` / `LL` / `LL128` | force a protocol | same; `LL128` off if you see data corruption on odd hardware |
| `NCCL_P2P_DISABLE=1` | no NVLink/PCIe P2P | test whether P2P is the problem |
| `NCCL_SHM_DISABLE=1` | no shared-memory transport | same, for SHM |
| `NCCL_IB_DISABLE=1` | no IB/RoCE; fall back to sockets | prove the fabric is the problem |
| `NCCL_NET_GDR_LEVEL=PHB` (`PIX`, `PXB`, `SYS`) | max PCIe distance for GPUDirect RDMA | GDR not used when you expect it |
| `NCCL_CROSS_NIC=0/1/2` | allow rings to use different NICs on different nodes | rail-optimized fabrics want 0 |
| `NCCL_IB_TIMEOUT`, `NCCL_IB_RETRY_CNT` | IB transport timeout/retries | large or congested fabrics |
| `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` (old: `NCCL_ASYNC_ERROR_HANDLING`) | abort the communicator and crash on timeout instead of hanging | always in production |
| `TORCH_NCCL_BLOCKING_WAIT=1` | make `wait()` block and raise on timeout | debugging only, costs performance |
| `init_process_group(timeout=timedelta(minutes=30))` | collective timeout (default 10 min for NCCL) | long checkpoints or first-step compiles |
| `TORCH_NCCL_TRACE_BUFFER_SIZE=2000` | flight recorder ring buffer | hang forensics |
| `TORCH_NCCL_DUMP_ON_TIMEOUT=1` | write the flight recorder on timeout | hang forensics |

Most clusters ship good defaults in `/etc/nccl.conf` or the container's environment.
Overrides in user scripts are a common source of "it got slower after the upgrade".

## Validating the fabric: nccl-tests

Run [nccl-tests](https://github.com/NVIDIA/nccl-tests) on every new node, after every
driver/firmware change, and when a job is slow.

```bash
# Build (MPI optional, needed for multi-node launch via mpirun/srun)
make MPI=1 MPI_HOME=/opt/openmpi CUDA_HOME=/usr/local/cuda NCCL_HOME=/usr

# One node, 8 GPUs
./build/all_reduce_perf -b 8 -e 8G -f 2 -g 8

# Many nodes, one process per GPU
srun -N 16 --ntasks-per-node=8 --gpus-per-node=8 \
  ./build/all_reduce_perf -b 8 -e 16G -f 2 -g 1
```

| Flag | Meaning |
|---|---|
| `-b`, `-e` | min and max message size |
| `-f 2` | multiply size by 2 each step |
| `-g` | GPUs per process |
| `-n`, `-w` | iterations, warm-up iterations |
| `-c 0` | skip correctness check (faster) |
| `-o sum` / `-d bfloat16` | reduction op / data type |

Other binaries: `all_gather_perf`, `reduce_scatter_perf`, `alltoall_perf`,
`sendrecv_perf`, `broadcast_perf`.

### algbw vs busbw

- **algbw** = bytes / time. Depends on the number of ranks, so it is not comparable across sizes.
- **busbw** = algbw × correction. For all-reduce the correction is **2(n−1)/n**; for
  all-gather and reduce-scatter it is **(n−1)/n**. busbw estimates per-link speed and is
  comparable to hardware specs regardless of n.

What good looks like at large message sizes (approximate; depends on NCCL version and tuning):

| Setup | Expected all-reduce busbw |
|---|---|
| 8× H100 SXM in one node (NVLink 4 + NVLS) | ~450+ GB/s |
| 8× A100 SXM in one node (NVLink 3) | ~230 GB/s |
| Multi-node H100, 8 × 400 Gb/s NDR per node | ~350–400 GB/s (~90% of 8 × 50 GB/s) |
| Multi-node, 8 × 400 Gb/s EFA (p5) | lower than IB; compare to your own baseline |
| Multi-node over TCP sockets (fallback) | a few GB/s: something is wrong |

A single node 20% below the others in a multi-node test usually has a bad NIC, a
degraded link, or GDR disabled. Bisect: run pairs of nodes until the slow one is isolated.

## Debugging hangs and slow steps

A distributed hang is almost always **one rank** that is stuck, slow, or took a different
code path. Every other rank waits for it in a collective.

```mermaid
flowchart TD
    H[Job stopped making progress] --> A{Any rank crashed?}
    A -- yes --> B[Read that rank's log first:<br/>OOM, Xid, NCCL WARN]
    A -- no --> C[py-spy dump on every rank]
    C --> D{All ranks in the same collective?}
    D -- no --> E[Code path diverged:<br/>data-dependent branch, uneven batches]
    D -- yes --> F[Flight recorder:<br/>which seq number differs]
    F --> G[Check that rank's node:<br/>GPU Xid, NIC errors, slow disk]
```

Tools:

```bash
# Python stack of every process on a node
py-spy dump --pid $(pgrep -f train.py | head -1)
for p in $(pgrep -f train.py); do py-spy dump --pid $p; done

# Native + Python stacks (including NCCL threads)
py-spy dump --native --pid <pid>
gdb -p <pid> -batch -ex "thread apply all bt"

# PyTorch-side checks
export TORCH_DISTRIBUTED_DEBUG=DETAIL    # checks collective shapes/order across ranks; slow
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1
# then analyse dumps with the flight-recorder tool shipped in torch (fr_trace)
```

**Stragglers** (slow, not stuck):

- Time each rank's step and log it; a straggler has short compute time but the others
  have long "wait in all-reduce" time.
- Common causes: thermal throttling (`nvidia-smi -q -d PERFORMANCE`), a GPU with ECC
  row remapping pending, a NIC trained at lower speed, a noisy neighbour on shared
  storage, CPU frequency scaling, a data loader worker starved of cores.
- Nsight Systems on one node, with NVTX ranges per step, shows whether time goes to
  compute, NCCL kernels, or idle gaps.

## Checkpointing at scale

Checkpoints are the largest bursts most training jobs send to storage.

- **Size:** model + optimizer state. With Adam in mixed precision, roughly
  **12–16 bytes per parameter** (fp32 master weights, two moments, plus bf16 weights).
  A 70B model checkpoint is ~1 TB.
- **Sharded checkpoints** (`torch.distributed.checkpoint`, DCP): every rank writes its own
  shard in parallel. Aggregate write bandwidth scales with ranks, up to what the
  filesystem can absorb. Also allows resharding on load (different world size).
- **Async checkpoints**: copy state to host (pinned) memory, return to training, write
  to storage in a background thread. Training stalls only for the GPU→host copy.
- **Storage burst:** 1,000 GPUs each writing 1 GB at once hits the metadata server
  (file creates) and the backend. Spread files across directories, prefer fewer larger
  files, and size the filesystem's write bandwidth for "checkpoint in < N minutes".
- **Tiering:** write to node-local NVMe or a fast tier first, then drain to parallel
  storage or object storage. See [Data movement](06-data-movement.md).
- **Frequency:** pick it from failure rate. If a 1,000-GPU job loses a node every few
  hours, checkpoint every ~30–60 minutes; the expected lost work is half the interval.

## The data loader as a bottleneck

GPU utilisation that dips at the start of every step usually means the input pipeline.

- `DataLoader(num_workers=k)`: CPU worker processes decode/augment in parallel.
  Start with a few per GPU; watch for CPU saturation (`top`, `mpstat`).
- `pin_memory=True`: batches go into page-locked memory so `.to(device, non_blocking=True)`
  is a real async DMA.
- `prefetch_factor`: batches each worker keeps ready; `persistent_workers=True` avoids
  re-forking workers every epoch.
- **Small-file reads** from parallel storage kill throughput (metadata ops per sample).
  Pack samples into large shards (WebDataset tar, Parquet, Arrow, TFRecord) and read
  sequentially. See [File formats and compression](05-file-formats-compression.md).
- Decoding on GPU (NVIDIA DALI, nvJPEG) when CPU is the limit.
- Quick test: replace the dataset with a synthetic tensor. If step time drops, the
  pipeline is the bottleneck.

## MFU: the number that ties infra to training

**Model FLOPs utilisation** = achieved model FLOPs per second / peak FLOPs per second.

For a dense transformer, training FLOPs per token ≈ **6 × parameters** (2 forward, 4
backward), plus an attention term that grows with sequence length.

```text
MFU = (6 × N_params × tokens_per_second) / (n_gpus × peak_flops_per_gpu)
```

Typical well-tuned large runs reach roughly 35–55% MFU on H100-class hardware. Infra
that lowers MFU:

| Cause | Where it shows |
|---|---|
| Exposed communication (slow fabric, poor overlap) | NCCL kernels not overlapped in Nsight |
| Stragglers | per-rank step time spread |
| Input pipeline | GPU idle at step start |
| Checkpoint stalls | periodic long steps |
| Thermal/power throttling | clocks below base in `nvidia-smi` |
| Failures and restarts | goodput (useful time / wall time) far below 100% |

Track **goodput** too: the fraction of reserved GPU-hours that produced kept training
progress. Restarts, lost work since the last checkpoint and queue time all count against it.

## Failure handling

At thousands of GPUs, something fails every few hours. Plan for it.

- **Fail fast.** Async error handling plus timeouts so a dead rank crashes the job
  instead of hanging it for hours.
- **Health checks before start**: a prolog that runs `nvidia-smi`, `dcgmi diag -r 1`,
  checks IB ports, and drains the node if anything fails. See
  [Slurm and meta-schedulers](07-slurm-and-meta-schedulers.md).
- **Node exclusion on restart**: `sbatch --exclude=<bad nodes>`, or
  `scontrol update NodeName=x State=DRAIN Reason="xid 79"` so no job lands there.
- **Spare nodes**: reserve a few more nodes than the job needs; on failure, restart
  on the spares without waiting in the queue.
- **Elastic training** (`torchrun --nnodes=MIN:MAX`, `--max-restarts`): the job continues
  or restarts with a different number of nodes. Only works if the training code can
  reshard state (DCP) and adjust the global batch.
- **Auto-resume**: the job script loads the latest complete checkpoint; requeue with
  `#SBATCH --requeue` or a wrapper loop.
- Classify failures from logs (Xid codes, NCCL timeouts, IB link down, OOM) so you
  know whether the fix is hardware, fabric, or code. See
  [Troubleshooting across the stack](08-troubleshooting.md).

## Check yourself

1. A job does DDP across 32 nodes and runs fine. After switching to FSDP the step time doubles. What do you check?

    ??? note "Answer"
        FSDP sends ~1.5× the bytes of DDP (all-gather in forward and backward plus
        reduce-scatter) and puts all-gathers on the critical path of every layer. Check whether
        the inter-node fabric can carry it (nccl-tests all_gather/reduce_scatter busbw), whether
        prefetching/overlap is on, and consider HSDP: shard inside a node over NVLink and
        replicate across nodes, so only a gradient all-reduce crosses the network.

2. Why is tensor parallelism kept inside a node?

    ??? note "Answer"
        TP does an activation all-reduce (or reduce-scatter + all-gather) twice per layer in
        forward and backward, on the critical path, with no compute to hide it. NVLink gives
        ~10× the bandwidth of a node's network and much lower latency; across nodes TP would
        stall every layer.

3. What is the difference between algbw and busbw in nccl-tests, and why use busbw?

    ??? note "Answer"
        algbw is message size divided by time. busbw multiplies it by a correction for the
        collective (2(n−1)/n for all-reduce) to estimate the bandwidth each link actually
        carried. busbw is comparable to link specs and across different rank counts; algbw is not.

4. A multi-node job is 10× slower than expected and NCCL_DEBUG=INFO shows 'NET/Socket'. What happened?

    ??? note "Answer"
        NCCL did not find or could not use the IB/RoCE transport or the net plugin (for
        example aws-ofi-nccl for EFA) and fell back to TCP sockets. Check that the plugin and
        libfabric/rdma-core are in the container, that `/dev/infiniband` is mounted, that
        `NCCL_IB_DISABLE` is not set, and `NCCL_IB_HCA`/`NCCL_SOCKET_IFNAME` are correct.

5. How do you confirm GPUDirect RDMA is in use?

    ??? note "Answer"
        NCCL INFO logs show `GDRDMA` on the NET transport lines. The `nvidia-peermem` module
        (or DMA-BUF support) must be loaded, and the NIC must be within `NCCL_NET_GDR_LEVEL`
        PCIe distance of the GPU. `nvidia-smi topo -m` shows the GPU–NIC distance.

6. A 512-GPU job hangs with no error. Walk through your steps.

    ??? note "Answer"
        Confirm no rank crashed (check all logs for OOM, Xid, NCCL WARN). Take `py-spy dump`
        on every rank: if ranks are in different collectives or code paths, it is a code bug
        (data-dependent branch, uneven last batch). If all are in the same collective, use the
        flight recorder dump to find the rank whose sequence number lags, then inspect that node
        (GPU Xid, IB port errors, slow disk). Make sure async error handling and timeouts are
        on so the next hang fails fast.

7. How large is a checkpoint for a 13B model trained with Adam in mixed precision, and how would you write it?

    ??? note "Answer"
        Roughly 12–16 bytes per parameter, so ~160–210 GB. Use sharded checkpoints so every
        rank writes in parallel, write asynchronously from pinned host memory, ideally to a
        fast tier first, and size the filesystem's write bandwidth so the checkpoint finishes
        in minutes.

8. GPU utilisation drops to near zero at the start of every step. Likely cause and quick test?

    ??? note "Answer"
        The input pipeline. Replace the dataset with synthetic tensors; if utilisation
        recovers, increase `num_workers`, use `pin_memory` and prefetching, pack small files
        into large shards, or move decode to GPU.

9. How do you compute MFU, and what infrastructure issues lower it?

    ??? note "Answer"
        MFU = 6 × params × tokens/s ÷ (GPUs × peak FLOP/s) for a dense transformer.
        Infrastructure lowers it through exposed communication, stragglers, input stalls,
        checkpoint pauses, throttling, and (for goodput) failures and restarts.

10. What makes a training job resilient to node failure on a Slurm cluster?

    ??? note "Answer"
        Fast failure detection (async NCCL error handling, timeouts), prolog health checks
        that drain bad nodes, frequent sharded checkpoints with auto-resume, requeue or a
        wrapper loop that excludes bad nodes, spare nodes in the allocation, and optionally
        elastic launch with resharding.
