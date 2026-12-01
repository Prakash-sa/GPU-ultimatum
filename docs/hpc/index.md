# HPC and ML infrastructure

The GPU notes cover what happens **inside** a GPU. This section covers everything around it: the
Linux nodes, the network, the storage, the scheduler and the people who run jobs on them.
It is written as study material for an HPC / ML-infrastructure engineer role on a
research cluster that runs large-scale training and data-heavy research, where every layer
from the interconnect to the filesystem to the scheduler has to work well together.

```mermaid
flowchart TB
    R["Researchers and ML engineers<br/>PyTorch, Ray, Polars, notebooks"] --> S
    S["Scheduling<br/>Slurm, HyperQueue, Ray"] --> C
    C["Compute nodes<br/>Linux, NUMA, CPUs, GPUs, NVLink"] <--> N
    N["Fabric<br/>InfiniBand, RoCE, Ethernet"] <--> ST
    ST["Storage<br/>VAST, DDN/Lustre, GPFS, NFS, NVMe, object, tape"]
    C <--> ST
    A["Automation and monitoring<br/>provisioning, Prometheus, DCGM, health checks"] -.-> S
    A -.-> C
    A -.-> N
    A -.-> ST
```

## Pages

| # | Page | What it covers |
|---|---|---|
| 1 | [Linux for HPC nodes](01-linux-for-hpc.md) | Node roles, images, kernel tunables, NUMA, hugepages, cgroups, NVIDIA driver stack, DCGM, XIDs, time sync |
| 2 | [Supporting distributed training](02-distributed-training.md) | DDP / FSDP / TP / PP and the traffic each creates, torchrun under Slurm, NCCL internals and env vars, nccl-tests, hangs, checkpoints |
| 3 | [InfiniBand and Ethernet fabrics](03-interconnects.md) | IB architecture, subnet manager, fat-tree and rail-optimized topologies, SHARP, RDMA, RoCEv2 with PFC/ECN, kernel bypass, diagnostics |
| 4 | [Parallel and distributed storage](04-parallel-storage.md) | Lustre, GPFS, VAST, DDN, NFS, metadata vs bandwidth, small files, **parallel storage vs memory**, GPUDirect Storage, IOR/mdtest/fio |
| 5 | [File formats, compression and feature pipelines](05-file-formats-compression.md) | Parquet, Arrow, HDF5/Zarr, shards, LZ4/zstd, byte shuffle, time-series compression, feature-engineering infrastructure |
| 6 | [Data movement](06-data-movement.md) | Bandwidth-delay product, transfer tools, checksums, ingest, replication, tiering, archive, a 500 TB move runbook |
| 7 | [Slurm and meta-schedulers](07-slurm-and-meta-schedulers.md) | slurm.conf, GRES, fair-share and multifactor priority, QOS, backfill, pending reasons; HyperQueue and Ray on Slurm |
| 8 | [Troubleshooting across the stack](08-troubleshooting.md) | Method, per-layer tools, eight playbooks (slow training, NCCL hang, straggler, Lustre metadata storm, GPU off the bus, ...) |
| 9 | [Automation, monitoring and lifecycle](09-automation-observability.md) | Provisioning, Ansible, Prometheus + DCGM exporter, alerts, health checks, burn-in, drain → repair → RMA |
| 10 | [Advising researchers and evaluating hardware](10-advising-and-evaluation.md) | Job design checklist, checkpoint interval math, benchmarks, acceptance tests, TCO, scored evaluations |
| | [HPC cheat sheet](cheatsheet.md) | Commands and numbers on one page |
| | [HPC interview Q&A](interview-qa.md) | Questions for this kind of role, with short answers |

Related GPU notes: [How GPUs talk to each other](../notes/10-multi-gpu-communication.md),
[Inside AWS GPU instances](../notes/11-aws-gpu-instances.md),
[Multi-GPU and NCCL](../notes/05-multi-gpu.md), [Profiling](../notes/06-profiling.md).

## The posting, line by line

Each line of the posting and where it is covered.

| The posting asks for | Read |
|---|---|
| Design, deploy and operate CPU/GPU clusters, networks and parallel storage | [1](01-linux-for-hpc.md), [3](03-interconnects.md), [4](04-parallel-storage.md), [9](09-automation-observability.md) |
| Support distributed training (PyTorch), multi-node multi-GPU, NCCL | [2](02-distributed-training.md), [../notes/10](../notes/10-multi-gpu-communication.md) |
| Operate and tune InfiniBand and Ethernet fabrics | [3](03-interconnects.md) |
| VAST, DDN, Lustre, GPFS, NFS; what to serve from storage vs memory | [4](04-parallel-storage.md) |
| File formats, compression (LZ4, zstd, time-series, columnar), feature-engineering inputs | [5](05-file-formats-compression.md) |
| Ingest, replication, tiering, archiving | [6](06-data-movement.md) |
| Slurm, HyperQueue, Ray; fair and efficient utilization | [7](07-slurm-and-meta-schedulers.md) |
| Troubleshoot performance and reliability across compute, GPU, network, storage | [8](08-troubleshooting.md) |
| Automation for provisioning, monitoring, lifecycle | [9](09-automation-observability.md) |
| Advise researchers on job design, data layout, I/O, tuning | [10](10-advising-and-evaluation.md) |
| Evaluate new hardware, software and architectures | [10](10-advising-and-evaluation.md) |
| Strong Linux administration | [1](01-linux-for-hpc.md) |
| Python, Bash, C/C++ for tooling and performance-sensitive code | [9](09-automation-observability.md), the tools below, the [C++ course](../cpp/index.md) |
| How CPU, GPU, network and storage interact | [8](08-troubleshooting.md), [../notes/11](../notes/11-aws-gpu-instances.md) |

## Tested tools

Three small Python programs in [`docs/hpc/src/`](https://github.com/Prakash-sa/GPU-ultimatum/tree/main/docs/hpc/src),
standard library only, tested by `tests/hpc/test_hpc_tools.py`:

| Tool | What it shows | Used in |
|---|---|---|
| [`busbw.py`](src/busbw.py) | nccl-tests algbw → busbw; alpha-beta model of ring, tree and hierarchical all-reduce; where tree stops beating ring | [2](02-distributed-training.md), [8](08-troubleshooting.md) |
| [`fairshare.py`](src/fairshare.py) | Usage decay, classic fair-share `2^(-U/S)`, Fair Tree ranking, multifactor priority | [7](07-slurm-and-meta-schedulers.md) |
| [`ts_compress.py`](src/ts_compress.py) | Delta, delta-of-delta, zigzag + varint, byte shuffle and Gorilla XOR, measured against zlib/lzma (and zstd/lz4 if installed) on synthetic ticks | [5](05-file-formats-compression.md) |

```bash
python docs/hpc/src/busbw.py
python docs/hpc/src/fairshare.py
python docs/hpc/src/ts_compress.py
python -m unittest discover -s tests/hpc -v
```

What the compression demo shows on 100k synthetic ticks (zlib/lzma only):

| Column | Best generic codec | Best domain encoding |
|---|---|---|
| Timestamps (int64 ns, ~1 ms grid) | lzma 2.8× | delta-of-delta + varint + zlib **28.6×** |
| Prices (float64, rarely change) | lzma 25.4× | Gorilla XOR only 4.0×: generic codecs win on long repeats |

The lesson is not that one codec is best. It is that **knowing the data** (regular
timestamps, prices that are integer ticks) is worth more than a better codec.

## Numbers to know

| Thing | Rough value |
|---|---|
| HBM3 (H100 SXM) | ~3.35 TB/s |
| NVLink 4, per H100 | 900 GB/s both directions |
| PCIe 5.0 x16 | ~64 GB/s per direction |
| InfiniBand NDR port | 400 Gb/s = 50 GB/s |
| One NVMe Gen4 SSD | ~7 GB/s sequential read |
| DDR5 per socket (8–12 channels) | ~300–500 GB/s |
| RDMA small-message latency | ~1–2 µs |
| TCP small-message latency (kernel) | ~10–30 µs |
| Lustre/NFS metadata op (open/stat) | ~0.1–1 ms, contended |
| all-reduce busbw factor | 2(n−1)/n |
| Bandwidth-delay product | bandwidth × RTT (10 Gb/s × 80 ms = 100 MB in flight) |
| Young/Daly checkpoint interval | √(2 × checkpoint cost × MTBF) |

## Suggested study order

1. **Week 1, the node and the fabric.** Pages 1, 3, 2. Run `busbw.py`. Read
   [How GPUs talk to each other](../notes/10-multi-gpu-communication.md) alongside page 3.
2. **Week 2, the data.** Pages 4, 5, 6. Run `ts_compress.py` and change the synthetic
   data (more price moves, irregular timestamps) to see which encodings break.
3. **Week 3, operations.** Pages 7, 8, 9, 10. Run `fairshare.py`. Then do the
   [Q&A](interview-qa.md) out loud, without reading the answers first.
