# 10. Advising researchers and evaluating new hardware

Two parts of the job that are about judgement more than configuration: helping researchers
design jobs that use the cluster well, and deciding which hardware and software to buy or
adopt next.

Maps to the posting: *"Advise researchers and application teams on best practices for job
design, data layout, I/O patterns, and performance tuning"* and *"Evaluate and integrate new
hardware, software, and architectures as requirements evolve."*

## Part 1: Advising researchers

Researchers want results, not infrastructure. Good advice is specific, measured on their own
job, and saves them time.

### Right-size the job

Most waste on a shared cluster is jobs that ask for more than they use.

```bash
seff 123456                          # CPU and memory efficiency of a finished job
sacct -j 123456 --format=JobID,Elapsed,Timelimit,AllocTRES,MaxRSS,TotalCPU
```

| Check | Signal | Advice |
|---|---|---|
| GPU utilization (DCGM SM activity) | under ~50% for most of the run | input pipeline or CPU bound; fewer GPUs, or fix the dataloader |
| GPU memory used | a small fraction of the card | bigger batch, or a smaller GPU / MIG slice |
| CPU efficiency (`seff`) | low, many cores idle | ask for fewer cores |
| `MaxRSS` vs `--mem` | far below the request | lower `--mem`, so other jobs fit |
| Elapsed vs time limit | 1 hour used of 3 days asked | realistic `--time` gets backfilled sooner |
| Scaling | 2× GPUs gives much less than 2× throughput | use fewer GPUs per job, more jobs |

Scaling advice: measure throughput at 1, 2, 4, 8, 16 nodes. Stop where parallel efficiency
drops below what the team considers worth it (often around 70–80%). See
[Distributed training](02-distributed-training.md).

### Checkpoint at the right frequency

Large jobs will be interrupted: node failures, preemption, time limits.

**Young/Daly approximation** for the optimal checkpoint interval:

$$
\tau_{opt} \approx \sqrt{2\,C\,M}
$$

- $C$ = time to write one checkpoint
- $M$ = mean time between failures **for the whole job** (node MTBF divided by node count)

Example: a node fails about once every 50,000 hours, the job uses 500 nodes, so job MTBF
≈ 100 hours. A checkpoint takes 2 minutes (≈ 0.033 h).

$$
\tau \approx \sqrt{2 \times 0.033 \times 100} \approx 2.6\ \text{hours}
$$

Checkpointing much more often wastes time writing; much less often wastes time redoing
work. Also:

- Write checkpoints **asynchronously** (copy to host memory, write in the background) so the
  cost $C$ seen by training is small.
- Use **sharded** checkpoints (each rank writes its part) rather than gathering to rank 0.
- Keep the last few, not all. Large checkpoints fill parallel storage fast.
- Handle `--signal` to checkpoint before the time limit or preemption.

### Data layout and I/O

| Do | Avoid |
|---|---|
| Pack small files into large shards (tar/WebDataset, Parquet, HDF5, Zarr) | millions of small files on Lustre/GPFS |
| Stage hot data to node-local NVMe at job start | every rank reading the same file from shared storage |
| Read with large sequential requests (MBs) | small random reads from parallel storage |
| Columnar formats for features; read only needed columns | CSV for anything large |
| Compress with fast codecs (LZ4, zstd low levels) when CPU is free | heavy compression that makes the dataloader CPU bound |
| Install Python environments in a container image | thousands of ranks importing from a shared filesystem |
| Write outputs once at the end or in big chunks | `print`/log lines flushed per step to a shared file by every rank |

See [Parallel storage](04-parallel-storage.md) and
[File formats and compression](05-file-formats-compression.md).

### Many tasks

- Thousands of independent tasks: **job arrays** (`--array=0-9999%200`), not thousands of
  `sbatch` calls.
- Millions of short tasks: **HyperQueue** or **Ray** inside an allocation. See
  [Slurm and meta-schedulers](07-slurm-and-meta-schedulers.md).
- Use dependencies (`--dependency=afterok`) for pipelines instead of polling scripts.

### Profile before tuning

Ask for one profile before giving advice. A PyTorch profiler trace or an Nsight Systems
timeline of a few steps answers "is it compute, communication, or data?" in minutes. See
[Profiling](../notes/06-profiling.md) and the
[profiling cheat sheet](../notes/profiling-cheatsheet.md).

### How to advise well

- **Documentation**: a "getting started" page, example job scripts per framework, a page of
  known pitfalls. Most questions repeat.
- **Office hours** and a support channel with a short response time.
- **Show their numbers**: a weekly email or dashboard with each user's GPU-hours, efficiency
  and idle allocated GPUs changes behaviour more than rules.
- **Templates** that already do the right thing (binding, NCCL settings, staging, checkpoint
  signal handling).
- **Do not block research** to enforce best practice. Fix the platform so the easy path is
  the efficient one.

### Job design checklist (for researchers)

```markdown
- [ ] Measured throughput at 2–3 scales; chose a size with good efficiency
- [ ] GPU utilization above ~70% in a short test run (dcgm / nvidia-smi)
- [ ] --time is about 1.2-1.5x the expected run time, not the partition maximum
- [ ] --mem and --cpus-per-task based on a previous run (seff / sacct)
- [ ] Checkpoints: sharded, async, interval from Young/Daly, handles SIGUSR1/--signal
- [ ] Job can resume from the latest checkpoint automatically (--requeue safe)
- [ ] Data in large shards; hot data staged to local NVMe
- [ ] No per-rank writes of small files to shared storage
- [ ] Environment in a container image or a local venv, not imported from Lustre by every rank
- [ ] Many small tasks run as an array or under HyperQueue/Ray
- [ ] One profile taken of a few steps; the biggest bottleneck known
- [ ] Logs from rank 0 only, or per-rank to local disk
```

## Part 2: Evaluating new hardware and software

### Start from the workloads

1. **List the workloads that matter** by GPU-hours and by business value: e.g. large model
   training, hyperparameter sweeps, feature engineering, inference, CPU backtests.
2. **Pick representative benchmarks** for each: a real training job at a fixed number of steps,
   a real feature pipeline on a fixed dataset. These matter more than vendor numbers.
3. **Add microbenchmarks** to explain the results and to catch configuration faults.
4. **Fix the software stack** for the comparison (same framework versions where possible) and
   record everything.

### Microbenchmarks

| Benchmark | Measures | Use for |
|---|---|---|
| HPL | dense FP64 linear algebra (Top500) | peak FP64; burn-in |
| HPL-MxP | mixed-precision HPL | low-precision throughput |
| HPCG | sparse, memory-bound conjugate gradient | memory/network-bound reality check |
| STREAM | CPU memory bandwidth | CPU node acceptance, NUMA config |
| OSU micro-benchmarks | MPI latency, bandwidth, collectives | MPI and fabric |
| nccl-tests (`all_reduce_perf` etc.) | GPU collective busbw | multi-GPU and multi-node fabric |
| perftest (`ib_write_bw`, `ib_write_lat`) | RDMA point-to-point | NIC, cables, switches |
| IOR | parallel file I/O bandwidth | parallel filesystem throughput |
| mdtest | metadata ops/s (create, stat, delete) | small-file and metadata performance |
| fio | block / file I/O on one node | local NVMe, single-client storage |
| MLPerf Training / Inference | standard ML workloads | cross-vendor comparison |
| `dcgmi diag -r 3/4`, gpu-burn | GPU health under load | acceptance and burn-in |

### Acceptance testing and burn-in

New hardware fails early (infant mortality). Before users get it:

1. **Inventory check**: right CPUs, memory, GPUs, NICs, firmware versions, PCIe link widths
   and speeds, cabling matches the design.
2. **Per-node**: `dcgmi diag -r 4`, gpu-burn or HPL for 24–72 hours, STREAM, fio on local
   NVMe, memory tests.
3. **Fabric**: `ibdiagnet` clean, `ib_write_bw` on every link, nccl-tests at full scale,
   compared to the expected busbw for the link speed.
4. **Storage**: IOR and mdtest at the contracted performance.
5. **Full-scale run**: HPL or a real training job across the whole system for many hours.
6. **Record all results** as the baseline. See [Troubleshooting](08-troubleshooting.md).

Contracts often tie payment to passing acceptance; write the tests and pass criteria down
before delivery.

### Total cost of ownership

| Cost | Notes |
|---|---|
| Hardware purchase | GPUs dominate; NICs, switches and optics are a large share at scale |
| Power | per-GPU power keeps rising (an H100 SXM is up to ~700 W; Blackwell parts higher) |
| Cooling | air cooling has limits per rack; dense racks such as GB200 NVL72 are liquid cooled |
| Rack density and floor space | whether the data center can supply the power and cooling per rack |
| Network | rail-optimized fabrics need many switches and optics per GPU |
| Storage | capacity and performance tiers |
| Software and support | licenses, support contracts |
| People | admin effort; a new architecture or vendor costs time to learn |
| Utilization | an idle GPU costs the same; a cheaper system that is used more can win |

Compare **cost per unit of useful work** (e.g. dollars and watts per training run of the
reference model), not cost per GPU or peak FLOPS.

### Comparing GPU generations

See the [GPU spec sheets](../gpu-spec-sheets.md) for detailed numbers. What to compare:

| Question | Why |
|---|---|
| Memory capacity per GPU | decides model size per GPU and how much sharding is needed (H200 and MI300X have more HBM than H100) |
| Memory bandwidth | most training and inference kernels are memory-bound |
| Low-precision support (FP8, FP4) | large speedups if the software stack uses it |
| Scale-up domain (NVLink 8 GPUs vs NVL72) | bigger domains keep tensor/expert parallel traffic off the network |
| Software maturity | CUDA ecosystem vs ROCm: check your own models and kernels run and are fast |
| Power and cooling | whether your data center can host it |
| Availability and lead time | often the deciding factor |

Run **your** representative workloads on evaluation systems (vendor labs or cloud instances)
before deciding.

### CPU, network and storage choices

- **CPUs**: core count and memory bandwidth per core matter for data loading and feature
  engineering; cores per GPU (often 12–24) matter on GPU nodes; AVX-512/AMX for CPU workloads;
  PCIe lanes to feed GPUs and NICs.
- **Network**: InfiniBand (mature, lossless by design, strong collectives offload such as
  SHARP) vs RoCE on Ethernet (one technology for everything, but needs careful lossless
  tuning or newer congestion control) vs plain Ethernet for CPU and storage traffic. See
  [Interconnects](03-interconnects.md).
- **Storage**: all-flash parallel (VAST, DDN, Weka, Lustre on NVMe) for training data and
  checkpoints; capacity tiers or object storage for archives; node-local NVMe as cache. See
  [Parallel storage](04-parallel-storage.md).

### Evaluating software

| Area | Options | Trade-offs |
|---|---|---|
| Containers | Apptainer (Singularity), Enroot + Pyxis (`srun --container-image`), Podman | unprivileged, works with Slurm and GPUs/IB; Docker images reused |
| Package building | Spack, EasyBuild | many compiler/MPI/CUDA variants; reproducible builds |
| Environment modules | Lmod | users switch versions with `module load` |
| Python | conda/mamba, uv, pip in containers | avoid huge envs on parallel storage |
| Orchestration | Slurm, Kubernetes, both | HPC topology control vs cloud-native tooling |

Evaluation criteria: does it work with the scheduler, GPUs and RDMA; who supports it;
security model (no root in containers); upgrade path.

### Pilot and canary rollout

1. **Lab**: a few nodes; run the benchmark suite.
2. **Pilot**: a small partition opened to a few friendly users with real workloads.
3. **Canary**: a slice of production (e.g. 5% of nodes) with automatic rollback.
4. **Full rollout** in batches with health checks between batches.
5. **Keep the old stack available** (old image, old module) until the new one is proven.

### Scored evaluation template

Weight the criteria before seeing the results, then score each option 1–5.

| Criterion | Weight | Option A | Option B | Option C |
|---|---|---|---|---|
| Throughput on workload 1 (e.g. training) | 25% | | | |
| Throughput on workload 2 (e.g. features) | 15% | | | |
| Cost per unit of work (3-year TCO) | 20% | | | |
| Power and cooling fit | 10% | | | |
| Software maturity / compatibility | 10% | | | |
| Operability (monitoring, tooling, our skills) | 10% | | | |
| Availability and lead time | 5% | | | |
| Vendor support and roadmap | 5% | | | |
| **Weighted total** | 100% | | | |

Write the result up with the raw benchmark data and the assumptions, so the decision can be
revisited when prices or software change.

## Check yourself

1. A researcher asks for 64 GPUs. How do you decide whether that is the right number?

    ??? note "Answer"
        Measure throughput at a few scales (e.g. 8, 16, 32, 64 GPUs) and compute parallel
        efficiency. Check GPU utilization at the current scale. If efficiency drops sharply,
        fewer GPUs per job and more jobs in parallel gives more total research throughput.

2. Explain the Young/Daly checkpoint formula and use it.

    ??? note "Answer"
        Optimal interval ≈ sqrt(2 · C · M), C = checkpoint write time, M = job MTBF (node MTBF
        / node count). With C = 2 minutes and M = 100 hours, the interval is about 2.6 hours.
        It balances time spent writing checkpoints against work lost on failure.

3. A user's dataset is 20 million small JPEGs on Lustre. What do you advise?

    ??? note "Answer"
        Pack them into large shards (WebDataset tar or similar, hundreds of MB to a few GB
        each), read shards sequentially, and stage hot shards to local NVMe. This turns
        millions of metadata operations into a few large sequential reads.

4. What do you test before accepting a new GPU cluster?

    ??? note "Answer"
        Inventory and firmware, PCIe links, per-node GPU diagnostics and multi-day burn-in,
        STREAM and local NVMe, fabric scan and per-link bandwidth, nccl-tests at full scale,
        storage IOR/mdtest, and a full-scale run. Results become the baseline.

5. How would you compare H200 and MI300X for your workload?

    ??? note "Answer"
        Run your own representative training and inference jobs on both, with matched
        software where possible, and compare throughput, cost per unit of work, power, and
        how much engineering the software stack needs (ROCm support for your kernels and
        libraries). Spec sheets only tell you where to look.

6. Why compare cost per unit of work rather than cost per GPU?

    ??? note "Answer"
        Because GPUs differ in speed, memory and power, and utilization differs between
        systems. The number that matters is dollars (and watts) per training run or per
        feature pipeline run.

7. Enroot+Pyxis vs Apptainer: what problem do they solve?

    ??? note "Answer"
        Both run containers unprivileged on HPC clusters with GPUs and RDMA. Pyxis adds
        `srun --container-image` so Slurm jobs run in container images directly; Apptainer
        uses single-file SIF images. Both avoid giving users root, unlike Docker.

8. How do you roll out a new CUDA/NCCL stack safely?

    ??? note "Answer"
        Benchmark in a lab, pilot with a few users, canary on a small slice of production
        with baselines compared, then roll out in batches. Keep the old image or module
        available so users can roll back.
