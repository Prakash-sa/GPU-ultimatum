# HPC infrastructure interview Q&A

Questions for HPC and ML-infrastructure engineer roles that span compute, GPUs, network,
storage and scheduling. Each answer is the short version you would say out loud, with a
link to the page that goes deeper. Try answering before you open one.

GPU-programming and NCCL-algorithm questions are in the main
[interview Q&A](../interview-qa.md#multi-gpu-and-communication); this page does not repeat them.

**How to answer any "it is slow / it is broken" question:** say what you would measure
first, which layer that would rule in or out, and what known-good baseline you would
compare against. Change one thing at a time.

## Linux and nodes

??? question "A compute node is 20% slower than its identical neighbours on the same job. What do you check?"
    Compare it against a known-good node, layer by layer:

    - **CPU:** governor (`performance`?), C-states, a stuck process, thermal throttling,
      a BIOS setting that differs (SMT, NUMA-per-socket, power profile).
    - **Memory:** a failed DIMM leaves channels unbalanced and cuts bandwidth; check
      `dmesg` for EDAC errors and run STREAM.
    - **GPU:** `nvidia-smi -q -d PERFORMANCE` for throttle reasons, clocks, power cap,
      ECC / row-remap state.
    - **PCIe:** `lspci -vv` link width and speed. A GPU or NIC trained at x8 or Gen3 is a
      classic silent slowdown.
    - **Network:** port rate in `ibstat`, error counters.

    Firmware and driver versions should match the fleet. See
    [Troubleshooting](08-troubleshooting.md).

??? question "Why does NUMA matter on a GPU node?"
    Each GPU and NIC hangs off the PCIe root of one CPU socket. If a rank's CPU threads,
    its pinned host buffers, its GPU and its NIC are not on the same socket, every
    copy crosses the socket link: more latency and less bandwidth, and GPUDirect RDMA may be
    turned off. Bind each rank to the cores and memory nearest its GPU
    (`nvidia-smi topo -m`, `numactl`, Slurm `--cpu-bind`, `--gpu-bind`). See
    [Linux for HPC](01-linux-for-hpc.md).

??? question "Why must memlock be unlimited for RDMA?"
    RDMA NICs read and write host memory directly, so the buffers must be pinned
    (registered) and never swapped. Pinning counts against `RLIMIT_MEMLOCK`. With the
    default small limit, memory registration fails and MPI/NCCL fall back to slower paths or
    crash. Set it in `limits.conf` and, under Slurm, make sure slurmd itself runs with
    unlimited memlock, because jobs inherit its limits.

??? question "Transparent hugepages: on or off?"
    It depends on the workload. Huge pages cut TLB misses for big arrays. THP's background
    compaction (khugepaged) and page faults that stop to defragment cause latency spikes,
    which latency-sensitive services and some databases dislike. A common HPC setting is
    `madvise`: only programs that ask get them. Reserved (explicit) hugepages give
    predictable behaviour for things like DPDK. Measure on the real workload.

??? question "What does `nvidia-persistenced` do and why run it?"
    It keeps the driver initialised when no process uses the GPU. Without it, the driver
    tears down state after the last client exits, and the next job pays seconds of
    initialisation and can race with health checks. On NVSwitch systems,
    `nvidia-fabricmanager` must also run, or multi-GPU jobs fail to start.

??? question "Why does time sync matter on a cluster, and more so at a trading firm?"
    Logs, traces and distributed debugging need clocks that agree; Kerberos/munge and some
    filesystems fail if clocks drift. In trading, timestamps on market data and orders
    must be accurate (often to microseconds) and traceable for regulators, which is why
    PTP with hardware timestamping is used instead of only NTP/chrony.

## Distributed training

??? question "A researcher's 8-node job is much slower than 8× a single node. How do you work out why?"
    1. Check scaling efficiency step by step: 1 GPU, 8 GPUs on one node, 2 nodes, 8 nodes.
       Where it drops tells you the layer.
    2. Run `nccl-tests` all-reduce across the same nodes. Compare busbw with what the
       fabric should give (about one NIC's line rate per GPU on a rail-optimized fabric).
    3. `NCCL_DEBUG=INFO`: is it using IB with GPUDirect RDMA, or fell back to sockets?
    4. Profile one step (Nsight Systems / torch profiler): is communication overlapped with
       backward compute? Is the data loader stalling?
    5. Look for stragglers: one slow node slows every collective.

    See [Distributed training](02-distributed-training.md).

??? question "What traffic does DDP create vs FSDP vs tensor parallel?"
    - **DDP:** one all-reduce of all gradients per step, in buckets, overlapped with
      backward. Bandwidth-bound, tolerant of inter-node links.
    - **FSDP / ZeRO-3:** all-gather parameters before each layer's forward and backward,
      reduce-scatter gradients after. About 1.5× DDP's volume, but memory per GPU drops.
    - **Tensor parallel:** all-reduce (or all-gather + reduce-scatter) inside every layer,
      on the critical path: needs NVLink, so it stays inside a node.
    - **Pipeline:** point-to-point activations between stages; small but
      latency-sensitive, with bubbles.
    - **Expert parallel (MoE):** all-to-all, the hardest pattern for a fabric.

??? question "What is busbw in nccl-tests and why does it exist?"
    algbw is bytes / time. busbw multiplies by a factor (2(n−1)/n for all-reduce) that
    accounts for how much each rank really sends, so the number can be compared with the
    hardware link speed whatever the number of ranks. If all-reduce busbw across nodes is
    far below the per-GPU NIC rate, something on the path is wrong. See
    [`busbw.py`](src/busbw.py).

??? question "A multi-node job hangs at startup. What are the usual causes?"
    Bootstrap cannot connect: wrong `MASTER_ADDR`/port, a firewall, or NCCL picking a
    wrong interface (set `NCCL_SOCKET_IFNAME`). Ranks disagree on world size or rank
    (bad env mapping from Slurm). One node is missing a driver, fabric manager or IB
    link. A RoCE GID index mismatch. Run `NCCL_DEBUG=INFO` and look at the last line
    each rank printed; the rank that is missing a line is the one to look at.

??? question "A job hangs in the middle of training. How do you find which rank and why?"
    `py-spy dump` on every rank shows the Python stack: usually most ranks wait in a
    collective and one is elsewhere (stuck in data loading, a crashed worker, a different
    code path). The PyTorch NCCL flight recorder shows the last collectives each rank
    issued, so a mismatch in sequence number points to the bad rank. Then check that
    node: XID errors, link flaps, filesystem hangs. Set a collective timeout so hangs
    become errors.

??? question "Why does checkpointing stress storage, and what helps?"
    Every rank writes at the same moment: a burst of many large writes (plus metadata)
    every N minutes, while the GPUs sit idle. Helps: sharded checkpoints (each rank
    writes its own slice, in parallel); asynchronous checkpoints (copy to host memory, keep
    training, write in the background); writing to local NVMe and draining to the
    parallel FS; striping checkpoint directories across many OSTs; sizing the interval
    with Young/Daly.

## Networking

??? question "InfiniBand vs RoCE: what are the trade-offs?"
    IB is lossless by design (credit-based flow control), has a central subnet manager,
    adaptive routing and SHARP, and works well out of the box for RDMA. RoCEv2 runs RDMA
    over routable Ethernet, so it uses standard switches and ops skills, but it needs
    lossless configuration (PFC, ECN, DCQCN) done correctly end to end; misconfigured, it
    gives pause storms and tail latency. At large scale both work; IB is less tuning,
    Ethernet is more vendor choice. See [Interconnects](03-interconnects.md).

??? question "What is a rail-optimized topology?"
    On an 8-GPU node with 8 NICs, NIC *i* of every node connects to the same leaf switch
    ("rail" *i*). GPU *i* on one node talks to GPU *i* on another through a single leaf
    switch, with no spine hop. Collective libraries arrange rings so that most traffic
    stays on rails; NVLink handles the cross-rail part inside the node.

??? question "What does the subnet manager do?"
    It discovers the IB fabric, assigns LIDs, computes forwarding tables for every switch,
    configures partitions and QoS, and reacts to link changes. If it dies, the fabric
    keeps forwarding but cannot heal; run a standby SM. A slow or flapping link makes the
    SM recompute routes repeatedly, which can disturb the whole fabric.

??? question "Why do single TCP streams underperform over a long-distance link?"
    Throughput is capped at window / RTT. At 10 Gb/s and 80 ms RTT you need ~100 MB in
    flight; default socket buffers are far smaller. And one loss halves cubic's
    window, which then grows back slowly. Fixes: larger buffers (`tcp_rmem`/`tcp_wmem`),
    BBR, and above all many parallel streams (Globus, `fpsync`, `s5cmd`). See
    [Data movement](06-data-movement.md).

??? question "What causes a PFC pause storm and how do you spot it?"
    A receiver that cannot drain (a stuck NIC, a congested port, a host that stopped
    processing) keeps sending pause frames; the pause spreads upstream and can freeze
    traffic that has nothing to do with the original flow. You see rapidly rising pause
    counters on `ethtool -S` and switch ports, with throughput collapsing. Mitigations: ECN
    and DCQCN so congestion is signalled before PFC triggers, PFC watchdogs on the
    switches, and lossless only for the RDMA traffic class.

## Storage

??? question "When do you serve data from parallel storage and when from memory?"
    Do the arithmetic: dataset size, how many times it is read (epochs, jobs), aggregate
    RAM across the job's nodes, and what bandwidth the FS can give this job alongside everyone
    else. If the working set fits in aggregate RAM (or local NVMe) and is read many
    times, load it once and serve from memory (page cache, `/dev/shm`, Ray object store,
    a memory-mapped Arrow file). If it is read once or is far larger than RAM, stream it
    from the parallel FS in large sequential reads. Random small reads go to
    memory or local NVMe, never straight to Lustre. See
    [Parallel storage](04-parallel-storage.md#parallel-storage-vs-memory).

??? question "Why are millions of small files bad on Lustre or GPFS, and what do you do?"
    Each open/stat/close is a metadata operation served by a few metadata servers, so a
    job opening millions of files is limited by metadata ops per second, not bandwidth,
    and it slows the filesystem for everyone. Fixes: pack into shards (tar/WebDataset,
    Parquet, HDF5, squashfs images), read with large sequential I/O, cache on local NVMe,
    and teach users to check `df -i` and their file counts.

??? question "Explain Lustre striping. When would you stripe wide?"
    A file is split into stripe-size chunks spread round-robin over `stripe_count`
    OSTs. Wide striping gives one big file the bandwidth of many OSTs: good for large
    shared files written by many ranks (checkpoints, N-to-1 output). Small files should
    use a stripe count of 1 (or Data-on-MDT), because each extra stripe adds overhead and
    more servers to contact. Progressive file layouts start narrow and widen as the
    file grows.

??? question "VAST vs Lustre: how would you describe the difference?"
    Lustre is a parallel filesystem with separate metadata and object servers and a kernel
    client; it scales bandwidth very well, but needs tuning and is sensitive to metadata
    load. VAST is an all-flash, disaggregated system served over NFS (with RDMA and
    multipath) and S3. It is simpler to operate and handles small files and metadata well,
    at flash cost. The choice depends on workload mix, scale, team and budget, not on
    which is "faster".

??? question "What is GPUDirect Storage?"
    A path that DMAs data between storage (local NVMe or an RDMA-capable network
    filesystem) and GPU memory without a bounce buffer in host RAM, through the cuFile
    API. It saves CPU and host memory bandwidth when GPUs read large data directly;
    it needs filesystem and driver support and helps most when the host path is the
    bottleneck.

## Data formats and pipelines

??? question "Why use a columnar format like Parquet for research data?"
    Queries usually read a few columns of many rows. Columnar storage reads only those
    columns (projection), skips row groups whose min/max statistics exclude the filter
    (predicate pushdown), and compresses far better because a column holds one type with
    similar values. Row formats are better when you write or read whole records one at a
    time. See [File formats](05-file-formats-compression.md).

??? question "LZ4 vs zstd: how do you choose?"
    LZ4 is very fast (GB/s per core) with a modest ratio: use it when CPU or latency is the
    limit, or the medium is fast (NVMe, in-memory). zstd at low levels is nearly as fast
    with a better ratio; at high levels it compresses much better but much slower,
    while decompression stays fast. That makes high levels good for write-once, read-many
    archives. Choose by measuring on your data and asking where the bottleneck is: if the
    network or disk is slower than decompression, a higher ratio wins.

??? question "How do you compress tick timestamps and prices well?"
    Timestamps are nearly regular, so delta-of-delta leaves mostly zeros or tiny values;
    zigzag + varint (or Simple8b) packs them into a few bits. Prices are really integers
    (ticks), so store them as integers and delta-encode; for genuine floats, Gorilla-style
    XOR coding works on slowly changing values. Symbols get dictionary encoding. Then
    run a fast generic codec on top. The [`ts_compress.py`](src/ts_compress.py) demo gets
    28× on timestamps this way vs 2.8× for lzma alone.

??? question "What is point-in-time correctness in feature engineering?"
    A feature computed for time *t* may only use data that was known at *t*. Joining on
    the latest value instead of the value as of the event time leaks future information,
    so models look great in backtests and fail live. Infrastructure has to support as-of
    joins, keep history (not only latest values) and record when data arrived as well as
    the event time it refers to.

## Data movement

??? question "How would you move 500 TB to another site?"
    Measure the path first (iperf3 with parallel streams, RTT, loss). Do the arithmetic:
    500 TB at 10 GB/s effective is ~14 hours; at 1 GB/s ~6 days. Split by directory into
    many parallel transfers (Globus, `fpsync`, `mpiFileUtils`), tune TCP for the
    bandwidth-delay product, checksum end to end with a manifest, move cold data first,
    then an incremental final sync during a short freeze. If the network math says weeks,
    consider shipping drives. See [Data movement](06-data-movement.md).

??? question "What is tiering and how would you set a policy?"
    Keep hot data on fast storage (NVMe, flash parallel FS), and move cold data to cheaper
    tiers (capacity disks, object storage, tape) automatically. The policy uses access time,
    age, size and project. Users must be told what moves and how long recall takes. Common
    tools: GPFS ILM policies, Lustre HSM with a copytool, VAST/S3 lifecycle rules.

## Scheduling

??? question "How does Slurm decide which job runs next?"
    The multifactor plugin computes priority as a weighted sum of factors in [0, 1]: age,
    fair-share, job size, partition, QOS (and TRES). The main scheduler starts jobs in
    priority order while resources allow; the backfill scheduler then starts lower-priority
    jobs that fit in the gaps without delaying the reservation of the top jobs. This
    is why accurate time limits matter. See [Slurm](07-slurm-and-meta-schedulers.md).

??? question "Explain fair-share."
    Each account has shares (its entitlement). Usage is recorded and decays with a
    half-life. Classic fair-share gives factor 2^(−U/S): 0.5 when you used exactly your
    share, toward 0 when you used more, toward 1 when you used less. Fair Tree ranks
    siblings at each level of the account tree by shares/usage, so one heavy user cannot
    hurt users in other accounts. See [`fairshare.py`](src/fairshare.py).

??? question "Users complain the cluster is full while GPUs show low utilization. What do you look at?"
    Allocated vs used: jobs holding GPUs but idle (waiting on data, CPU-bound
    preprocessing, interactive sessions left open). Check GPU utilization per job
    (DCGM job stats), `seff`, CPU:GPU ratios. Fixes: right-size requests, time limits on
    interactive partitions, separate CPU preprocessing jobs, MIG or MPS for small jobs,
    dashboards that show each team its idle allocation, and policy for idle reaping.

??? question "When would you use HyperQueue or Ray instead of Slurm job arrays?"
    When there are very many short tasks (seconds each): submitting each as a Slurm job
    overloads slurmctld and wastes time on scheduling. HyperQueue runs inside a Slurm
    allocation and schedules tasks onto it itself, with resource requests and
    dependencies. Ray fits dynamic Python workflows (tasks that spawn tasks, actors,
    shared object store, hyperparameter search, Ray Data pipelines). Job arrays are fine
    for hundreds to thousands of tasks of a few minutes or more.

??? question "What should a Slurm prolog/epilog do?"
    Prolog: a fast health check before the job starts (GPUs present, no pending XIDs, IB
    up, filesystems mounted), set up per-job scratch, reset GPU state. If the check fails,
    drain the node so the job is requeued elsewhere. Epilog: kill leftover processes,
    clean scratch, check GPU health after the job, collect job stats. Keep both fast:
    they run on every job.

## Operations and automation

??? question "How do you roll out a driver or firmware update to a 1,000-node cluster?"
    Test on a canary set, including burn-in and real workloads. Then roll out in
    waves: drain a batch (`scontrol reboot ASAP` lets running jobs finish), update, run
    health checks and a short benchmark, return to service only if it passes. Automate it
    (Ansible or the provisioning system), keep the old image to roll back, and track the
    version of every node so the fleet does not drift.

??? question "What would you monitor on a GPU cluster?"
    Per GPU: utilization, SM activity, memory, power, temperature, clocks and throttle
    reasons, ECC and XID events, NVLink errors (DCGM exporter). Per node: CPU, memory,
    load, disk, network (node_exporter), IB port counters. Fabric: link errors, congestion.
    Storage: throughput, metadata ops, per-job I/O (Lustre jobstats). Scheduler: queue
    depth, wait times, allocated vs idle GPUs. Alert on things that need action (node
    dead, XID 79, link down, FS full), and use dashboards for the rest. See
    [Automation and monitoring](09-automation-observability.md).

??? question "What happens to a node from failure to return to service?"
    Detection (health check, XID, job failures) → automatic drain with a reason → triage
    (logs, `dcgmi diag`, reseat or swap part) → vendor RMA if hardware → burn-in and
    acceptance tests → return to service. Track it in a ticket and record the
    failure, so repeat offenders and bad batches of parts show up.

## Advising and evaluation

??? question "How often should a long training job checkpoint?"
    Young/Daly: interval ≈ √(2 × checkpoint time × MTBF). Cluster MTBF is node MTBF divided
    by node count, so big jobs fail often. Example: 2-minute checkpoint, 512 nodes each with
    a 5-year MTBF gives a job MTBF of ~3.6 days, so the interval is ≈ √(2 × 2 × 5,130) min ≈ 2.4 hours.
    Async checkpoints lower the cost and so allow more frequent ones. See
    [Advising](10-advising-and-evaluation.md).

??? question "How would you evaluate a new GPU platform or storage system?"
    Start from the real workloads: pick representative jobs and define success metrics
    (time-to-train, throughput per dollar, per watt). Run microbenchmarks to check the
    hardware meets spec (nccl-tests, perftest, STREAM, IOR/mdtest, fio), then real
    workloads, then failure and operations tests (what happens when a node or disk dies,
    how upgrades work). Include TCO: power, cooling, space, support, staff time. Score
    options in a table and run a pilot before committing.

??? question "A researcher asks for 'more GPUs' because training is slow. What do you do first?"
    Profile before allocating. Check whether the job is GPU-bound at all (utilization,
    data loader stalls, CPU preprocessing, I/O wait), whether it scales (efficiency at 1, 2,
    4 nodes), and whether simple fixes apply: mixed precision, larger batch, better data
    format, local caching, pinned memory. More GPUs on a job that is not scaling well just
    wastes them.

## Scenario questions

??? question "Training throughput dropped 30% since last week, nothing changed in the code. Walk through it."
    Something changed somewhere, so find it: compare software versions (driver, NCCL,
    container, kernel), firmware, which nodes the job ran on, fabric changes, storage
    load. Rerun on the nodes from a good week. Run nccl-tests and an I/O benchmark against
    their baselines. Check for a straggler node, a degraded link, a filesystem
    under heavy load from another job, a dataset that changed format. Keep baselines so this
    comparison is possible. See [Troubleshooting](08-troubleshooting.md).

??? question "The parallel filesystem is slow for everyone. How do you find the cause?"
    Look at the server side first: MDS operation rates, OSS bandwidth, which clients and
    jobs generate the load (Lustre jobstats / per-client stats). Usually one job is doing
    something pathological: millions of stats or opens, small random writes, many ranks
    writing to one file without striping. Contact the user, throttle or suspend the job,
    then help them fix the I/O pattern. Also check for a failing disk or a degraded OST.

??? question "Design the storage for a new research cluster with 512 GPUs."
    Ask first: dataset sizes, read patterns (streaming vs random), checkpoint sizes and
    frequency, number of users, small-file share, retention. Then a typical answer: a
    fast all-flash parallel tier (VAST, DDN/Lustre or GPFS) sized for checkpoint bursts
    and training reads; local NVMe on every node for caching and scratch; an object or
    capacity tier for cold data; tape or cloud archive for retention. Plus backups for
    home and code, quotas, a purge policy for scratch, and monitoring per job.
