# 4. Parallel and distributed storage

How the shared filesystems behind an HPC or ML cluster work, how they differ, and how to
decide what is served from storage and what is held in memory. Maps to the posting's
"manage parallel and distributed storage systems (VAST, DDN, Lustre, GPFS, NFS)" and
"decisions about what is served from parallel storage versus held in memory".

## Why a parallel filesystem

A single NFS server has one box's worth of disks, NICs and CPUs. A cluster of 500 nodes
reading a training set at once needs far more than that.

A parallel filesystem fixes two things:

- **Aggregate bandwidth.** File data is split across many storage servers. A client reads
  pieces of one file from many servers at once, and many clients read from all servers at
  once. Bandwidth grows with the number of servers.
- **One shared namespace.** Every node sees the same `/lustre/project/...` path with POSIX
  semantics, so jobs can be scheduled anywhere.

The price is that **metadata** (open, stat, create, readdir, unlink) goes through a
small number of metadata servers. Data scales out easily; metadata does not.

```mermaid
flowchart LR
  subgraph Clients
    C1[compute node] --- C2[compute node] --- C3[compute node]
  end
  C1 & C2 & C3 -- "open / stat / create" --> MDS[(Metadata servers)]
  C1 & C2 & C3 -- "read / write data" --> OSS1[(Storage server 1)]
  C1 & C2 & C3 -- "read / write data" --> OSS2[(Storage server 2)]
  C1 & C2 & C3 -- "read / write data" --> OSS3[(Storage server N)]
```

Two kinds of load, two different bottlenecks:

| Workload | Looks like | Limited by |
|---|---|---|
| Bandwidth | few large files, big sequential reads/writes (checkpoints, shards) | storage servers, disks, network |
| Metadata (IOPS) | millions of small files, `ls -l`, `find`, Python imports, `os.stat` loops | metadata servers, lock traffic |

Always ask which one a job is before tuning anything.

## Lustre

Open-source and widely used on large TOP500 systems. DDN EXAScaler is a Lustre distribution.

### Components

| Component | Role |
|---|---|
| **MGS** (management server) | holds the configuration; clients and servers fetch it at mount |
| **MDS** / **MDT** | metadata server and its target (the disk holding the namespace: names, permissions, layouts) |
| **OSS** / **OST** | object storage server and its targets; each OST holds file data objects |
| **Client** | kernel module on each compute node; presents POSIX, talks to MDS and OSS directly |
| **LNet** | Lustre's network layer; runs over InfiniBand (o2ib), TCP, or other fabrics; LNet routers bridge networks |

Opening a file: the client asks the MDS for the file's **layout** (which OSTs hold which
stripes). After that it talks to the OSSes directly; the MDS is out of the data path.

### Striping

A file is cut into **stripe_size** chunks spread round-robin over **stripe_count** OSTs.

```bash
lfs getstripe /lustre/proj/data.bin          # show layout of a file
lfs setstripe -c 8 -S 4M /lustre/proj/ckpt/  # new files in dir: 8 OSTs, 4 MiB stripes
lfs setstripe -c -1 /lustre/proj/big/        # -1 = stripe over all OSTs
lfs df -h                                    # per-MDT/OST capacity and usage
lfs quota -u $USER /lustre                   # user quota
```

Rules of thumb:

- **Small files: stripe count 1.** Striping a 100 KB file over 8 OSTs means 8 objects to
  create and lock for no gain.
- **Large shared files** written by many ranks (N-to-1 checkpoint): stripe wide, and align
  each rank's write offset to stripe boundaries to avoid lock contention.
- **File-per-process** (N-to-N): stripe count 1 is usually best; the parallelism comes from
  having many files.
- Layout is fixed at creation. To change it, copy the file or use `lfs migrate`.

### Newer layout features

- **PFL (progressive file layout)**: layout changes with file offset. Example: first
  64 MB on 1 OST, up to 1 GB on 4, rest on all. Good default when file sizes are unknown.

  ```bash
  lfs setstripe -E 64M -c 1 -E 1G -c 4 -E -1 -c -1 /lustre/proj/mixed/
  ```

- **DoM (Data-on-MDT)**: the first part of a file lives on the MDT itself. Small files
  then need one round trip instead of MDS + OSS. Needs MDTs on fast flash with space.
- **DNE (distributed namespace)**: several MDTs. Directories can be placed on different
  MDTs (`lfs mkdir -i`) or striped across them (`lfs mkdir -c`), so metadata scales.
- **OST pools**: named groups of OSTs (for example flash vs disk); `lfs setstripe -p flash`.
- **FLR (file-level redundancy)**: mirrored files via `lfs mirror create`.

### Operating it

- **Jobstats**: servers tag I/O with the Slurm job ID (`jobid_var=SLURM_JOB_ID`).
  `lctl get_param mdt.*.job_stats` / `obdfilter.*.job_stats` tell you which job is hammering
  the MDS. This is the first tool when "Lustre is slow".
- **Client stats**: `lctl get_param llite.*.stats`, `osc.*.rpc_stats` (RPC size histogram;
  you want full 1–4 MB RPCs for bandwidth jobs).
- **Health**: `lctl dl` (devices), `lfs check servers`, `dmesg` for evictions
  (`evicted`, `LustreError`). A client evicted by a server loses its locks and its cached
  dirty data errors out to the application.
- **Quotas**: user, group and project quotas on both inodes and space.
- **Full OSTs**: one full OST makes writes to files striped on it fail with `ENOSPC`
  even when `lfs df` shows plenty of total space. Rebalance with `lfs migrate` and
  set the full OST to inactive for new allocations (`max_create_count=0`).

## IBM Storage Scale (GPFS)

Commercial parallel filesystem, common in enterprise and finance.

- **NSDs (network shared disks)**: block devices exported by NSD servers. Data and
  metadata are both striped across NSDs in **blocks**; there are no separate object
  servers.
- **Block size** is set at filesystem creation (commonly 4–16 MiB for large-file
  workloads). Small files fit in **sub-blocks**; very small files can live in the inode.
- **Distributed metadata.** No single metadata server: any node can be the "metanode" for
  a file, coordinated by a distributed **token manager**. Metadata can go on separate
  flash NSDs (`metadataOnly` pool).
- **Pagepool**: GPFS's own client cache, pinned memory sized by `pagepool`. Larger pagepool
  helps re-read and prefetch.
- **Policy engine**: SQL-like rules for placement, migration and deletion. Scans billions of
  inodes quickly, so it drives tiering (see [data movement](06-data-movement.md)).

  ```sql
  RULE 'cold' MIGRATE FROM POOL 'flash' TO POOL 'capacity'
       WHERE CURRENT_TIMESTAMP - ACCESS_TIME > INTERVAL '30' DAYS
  ```

- **AFM (active file management)**: a fileset that caches or replicates a remote
  filesystem or S3 bucket. Used for multi-site and cloud bursting.
- **Filesets, snapshots, quotas** per fileset; `mmlsfs`, `mmdf`, `mmlsquota`, `mmdiag`.

## VAST Data

All-flash, scale-out, presents **NFS** (and SMB, S3) rather than a custom client.

- **DASE (disaggregated shared everything)**: stateless **CNodes** (protocol and logic
  servers) connect over NVMe-oF to **DBoxes** (enclosures of flash). Every CNode sees every
  drive, so CNodes scale independently of capacity.
- **QLC flash + SCM**: cheap dense QLC holds data; fast storage-class memory absorbs writes
  and metadata, then data is written to QLC in large stripes to protect its endurance.
- **Data reduction**: global compression, dedup and **similarity reduction** (compresses
  blocks against similar, not just identical, blocks). Ratios depend heavily on data;
  already-compressed formats gain little.
- **Client side**: standard NFS, but with **NFS over RDMA**, **nconnect** and VAST's
  **multipath** NFS driver so one client spreads traffic over many CNodes. GPUDirect
  Storage is supported over NFS/RDMA.
- Strength: good small-file and metadata performance on flash without a parallel client;
  simple to run. Weakness: performance is bounded by protocol node count and the NFS client.

## DDN

- **EXAScaler**: a Lustre appliance (DDN builds hardware, ships Lustre with its tools and
  support). Everything in the Lustre section applies. Has hot pools / tiering and client
  caching extensions.
- **Infinia**: DDN's newer software-defined data platform (object, multi-protocol), aimed
  at AI pipelines.
- **AI400X** family: appliances commonly used as the storage for NVIDIA DGX SuperPODs.

## WEKA

Software-defined parallel filesystem on NVMe servers with its own client (runs in user
space with DPDK) plus NFS/SMB/S3 front ends. Very strong small-file and metadata
performance; tiers cold data to S3. Common in GPU clouds.

## NFS

The default for home directories, software and small clusters.

| | NFSv3 | NFSv4.1 / 4.2 |
|---|---|---|
| State | stateless; locking via separate NLM | stateful sessions, built-in locking, delegations |
| Parallel | no | **pNFS**: server hands out layouts; clients read data servers directly |
| Security | AUTH_SYS mostly | Kerberos, ACLs |

Client options that matter:

```bash
mount -t nfs -o vers=4.1,nconnect=8,rsize=1048576,wsize=1048576,hard server:/export /mnt
mount -t nfs -o vers=3,proto=rdma,port=20049 server:/export /mnt   # NFS over RDMA
nfsstat -c ; mountstats /mnt     # per-op latency and retransmits
```

- **nconnect** opens several TCP connections per mount; one TCP stream is often capped
  near a few GB/s.
- **Attribute caching** (`actimeo`, `ac`/`noac`): clients cache `stat` results for seconds.
  Fast, but a file written on node A may look stale on node B. `noac` fixes consistency
  and destroys metadata performance.
- **close-to-open consistency**: data written and closed on one node is visible to the next
  `open` elsewhere. Concurrent writers to one file are not safe.

Why NFS falls over at scale: one server (or HA pair) handles all metadata and data;
thousands of clients doing `stat` on the same directory, or `import torch` from an NFS
venv on 1,000 nodes, saturate it. Fixes: put software in container images or squashfs,
read-only replicas, or a scale-out NAS (VAST, Isilon, NetApp FlexGroup).

## Comparison

| | Lustre / EXAScaler | Storage Scale (GPFS) | VAST | WEKA | NFS (single server) |
|---|---|---|---|---|---|
| Client | kernel module | kernel module | standard NFS (+multipath) | own client or NFS | standard |
| Metadata | MDS/MDT, scale via DNE | distributed, token manager | across all CNodes on SCM | distributed | one server |
| Large sequential I/O | excellent | excellent | very good | excellent | limited |
| Small files / metadata | weak unless DoM/DNE/flash MDT | good with flash metadata | strong | strong | weak at scale |
| Tiering | HSM, pools | policy engine, ILM, AFM | built-in reduction | to S3 | none |
| Ops effort | high | high | low | medium | low |
| Typical home | national labs, HPC centres | enterprise, finance | AI clusters, mixed | GPU clouds | home dirs, tools |

## The small-file problem

Ten million 50 KB images is 500 GB, which any filesystem can stream in minutes, but ten
million `open`/`read`/`close` calls go through metadata servers that handle perhaps tens
to a few hundred thousand ops/s across the whole cluster. All users share that.

Fixes, best first:

1. **Pack into shards.** WebDataset tar shards, Parquet, HDF5, TFRecord, Mosaic MDS: a few
   thousand files of 100 MB–1 GB each. Reads become sequential. See
   [file formats](05-file-formats-compression.md).
2. **Loopback images.** Put the directory tree in a squashfs or ext4 image file on Lustre;
   mount it on each node. The parallel FS sees one big file; small-file lookups hit the
   local kernel.
   ```bash
   mksquashfs dataset/ dataset.sqsh -comp zstd
   squashfuse dataset.sqsh /tmp/ds     # or mount -o loop as root
   ```
3. **Stage to local NVMe** at job start (one big sequential copy), then read locally.
4. **Flash metadata**: DoM, DNE, flash MDTs, or a filesystem built for small files.
5. Code fixes: no `os.listdir` of a million-entry directory per epoch; cache the file list.
   Do not `stat` files you are about to `open`.

## Checkpoint bursts

Large-model training writes checkpoints of hundreds of GB to TB every N minutes, all
ranks at once. The filesystem sees a write spike, then idleness.

- Size the write: checkpoint bytes / acceptable stall time = required bandwidth.
  A 2 TB checkpoint in 60 s needs ~33 GB/s sustained.
- **Asynchronous checkpointing** (PyTorch DCP async save, or copy to host memory then a
  background thread writes) hides the write behind training steps.
- **Sharded checkpoints**: each rank writes its own shard (N-to-N) instead of gathering to
  rank 0.
- **Tiered**: write to local NVMe first, drain to the parallel FS in the background; keep
  only the last K checkpoints on fast tiers.
- Stripe the checkpoint directory wide on Lustre.

## Caches and fast tiers close to the job

| Layer | Where | Notes |
|---|---|---|
| Page cache | client RAM, automatic | free re-reads; evicted under memory pressure; `vmtouch` shows residency |
| `/dev/shm` (tmpfs) | client RAM | explicit; counts against job memory in cgroups; gone at job end |
| GPFS pagepool | client RAM, pinned | fixed size |
| fscache / cachefilesd | local disk for NFS (and others) | persistent read cache |
| Lustre **PCC** (persistent client cache) | local NVMe, per file | file attached to local copy, transparent to the app |
| Local NVMe scratch | per node | fastest sequential and random; not shared; wiped between jobs |
| Burst buffer | shared flash tier (DataWarp-style, or flash pool) | absorbs checkpoints; staged in/out by the scheduler |

### GPUDirect Storage (GDS)

Normally a read goes storage → host bounce buffer → `cudaMemcpy` → GPU. GDS (`cuFile`
API, `nvidia-fs` driver) lets the NIC or NVMe DMA straight into GPU memory, skipping the
host copy and CPU. Supported on local NVMe, Lustre, GPFS, VAST, WEKA, DDN and others.
Helps when the host memory path or CPU is the bottleneck; does nothing if storage itself
is slow. Check with `gdscheck -p`; benchmark with `gdsio`.

## Parallel storage vs memory

The key question: should each epoch read from the filesystem, or should the data be held
in RAM?

### Options for holding data in memory

- **Page cache.** Just read the files; the second epoch is served from RAM if it fits. Zero
  code. Not guaranteed: other processes evict it.
- **`/dev/shm` or tmpfs.** Copy once at job start. Shared by all processes on the node
  (all 8 GPU workers read one copy). Must fit in node RAM alongside everything else.
- **Memory-mapped files** (`np.memmap`, `mmap`, Arrow `memory_map`). The OS pages data in on
  demand and shares pages between processes. Combine with a local copy for best results.
- **Arrow shared memory** (Arrow IPC files in `/dev/shm`, Plasma in older Arrow releases):
  columnar data many processes read zero-copy.
- **Ray object store**: per-node shared memory store (Plasma-derived); objects are
  zero-copy for workers on that node and spill to disk when full.
- **In-process cache** (dataset object holds arrays): simplest, but each DataLoader worker
  may copy it; use shared memory or fork before loading.

### Sizing math

Let:

- `D` = dataset bytes, `M` = usable RAM per node for data, `N` = nodes,
- `E` = epochs, `B_fs` = filesystem bandwidth available to this job,
- `R` = bytes/s the training job consumes per node.

Rules:

1. If `D ≤ M`: replicate to every node (RAM or local NVMe). Read once from the FS
   (`N × D` total, or `D` with a broadcast), then epochs are free.
2. If `D ≤ N × M` but `D > M`: **shard** the dataset so each node holds `D / N` and only
   ever samples from its own shard (or reshuffles shards between epochs). Works when
   per-node shuffling is acceptable.
3. If `D > N × M`: stream from the FS. You need `B_fs ≥ N × R`. If not, the GPUs wait.
4. Compare total FS reads: streaming costs `E × D`; caching costs about `D` (or `N × D`
   replicated). With many epochs, caching wins quickly.

### Worked example

64 nodes × 8 H100, 2 TB RAM per node, about 1.2 TB usable for data. Each node's training
step consumes 3 GB/s of decoded input. Parallel FS gives this job ~150 GB/s.

| Dataset | Decision |
|---|---|
| 800 GB | fits in one node's RAM: stage once to `/dev/shm` or local NVMe on every node. 64 × 800 GB = 51 TB read once, about 6 minutes at 150 GB/s; or read once and broadcast over InfiniBand. |
| 40 TB | does not fit one node (1.2 TB) but fits 64 × 1.2 = 77 TB: shard, ~625 GB per node, held in RAM. One full read of 40 TB ≈ 4.5 min. |
| 300 TB | stream. Demand is 64 × 3 = 192 GB/s > 150 GB/s, so the job is I/O-bound. Fixes: compress shards (if decode is cheap, fewer bytes from FS), use local NVMe as a cache for hot shards, or get more FS bandwidth. |

Also count CPU: decoding JPEG or decompressing zstd can bottleneck before the FS does.
Measure each stage separately (read only, read + decode, full step).

## Benchmarks

Always benchmark from the clients, with enough clients and data to defeat caches
(data ≥ 2× aggregate client RAM, or use `O_DIRECT`).

### IOR (bandwidth)

```bash
# 64 nodes x 16 ranks, file-per-process, 4 MiB transfers, 16 GiB per rank, POSIX, fsync
mpirun -np 1024 --map-by ppr:16:node ior -a POSIX -F -t 4m -b 16g -e -C -w -r -o /lustre/bench/ior
# shared file (N-to-1): drop -F, stripe the directory wide first
```

`-C` reorders ranks so a rank reads data written by another node (defeats page cache).
Read the "Max Write" and "Max Read" MiB/s and compare to the vendor's aggregate number.
N-to-1 much slower than N-to-N points at locking or stripe misalignment.

### mdtest (metadata)

```bash
mpirun -np 256 mdtest -n 10000 -F -u -d /lustre/bench/md   # 10k files per rank, unique dirs
```

Output: creates/s, stats/s, removes/s. Run with `-u` (unique dir per rank) and without
(one shared directory) to see directory-lock contention.

### fio (single node, block-level)

```bash
fio --name=seqread --rw=read --bs=1M --size=20G --numjobs=8 --iodepth=32 \
    --ioengine=libaio --direct=1 --directory=/local/nvme --group_reporting
fio --name=randread --rw=randread --bs=4k --size=20G --numjobs=8 --iodepth=64 \
    --ioengine=io_uring --direct=1 --directory=/local/nvme --group_reporting
```

Read bandwidth (sequential) and IOPS plus the latency percentiles (p99, p99.9) for random.

### elbencho (distributed, modern)

```bash
elbencho --hosts node[001-032] -t 16 -w -r -s 10g -b 4m --direct /lustre/bench/elb
elbencho --hosts node[001-032] -t 16 -d -w -n 100 -N 1000 -s 64k /lustre/bench/small
```

Covers large files, small files and S3 with one tool; also supports GPU buffers
(`--gpuids`, GDS via `--cufile`).

How to read any result: compare against (number of servers × per-server limit) and
(number of clients × client NIC). Whichever is lower is the ceiling. If you are far below
both, look at RPC size, stripe count, client CPU or network errors next
([troubleshooting](08-troubleshooting.md)).

## Check yourself

1. A user says "Lustre is slow". What do you check first?

    ??? note "Answer"
        Whether it is metadata or bandwidth, and whether it is the whole filesystem or
        one job. Use jobstats on MDS and OSS to find the job generating the load,
        `lfs df` for full OSTs, `dmesg` on clients for evictions, and the user's access
        pattern (many small files, `ls -l` in huge dirs, stripe settings).

2. How would you stripe a directory used for 2 TB N-to-1 checkpoints vs one holding a million 20 KB files?

    ??? note "Answer"
        Checkpoint: wide striping (`-c -1` or many OSTs), stripe size 4–16 MiB, ranks
        writing aligned to stripe boundaries. Small files: stripe count 1, ideally DoM so
        the data lives on the MDT; better still, pack them into shards.

3. Why does a training job reading 10 million small images bring the whole cluster's filesystem down?

    ??? note "Answer"
        Each file costs open/stat/close on the metadata servers, which are shared by every
        user and scale far worse than data servers. Data bandwidth is fine; metadata ops/s
        are exhausted. Fix by packing into tar/Parquet/HDF5 shards, using a squashfs image,
        or staging to local NVMe.

4. What does DoM change, and when is it a bad idea?

    ??? note "Answer"
        Data-on-MDT stores the first part of each file on the MDT, so small-file reads need
        only the MDS. Bad when the MDT is small or slow, or when large files get a DoM
        component that fills MDT space; limit the DoM size (e.g. 64 KB–1 MB).

5. How does VAST differ architecturally from Lustre?

    ??? note "Answer"
        VAST is shared-everything: stateless protocol nodes all see all flash over NVMe-oF
        and serve NFS/S3; metadata lives on SCM across the system. Lustre is
        shared-nothing with dedicated MDS and OSS servers and a custom kernel client.
        VAST is simpler and better on small files; Lustre gives more raw sequential
        bandwidth per dollar at very large scale.

6. A 40 TB dataset, 64 nodes with 1 TB usable RAM each, 20 epochs. Stream or cache?

    ??? note "Answer"
        Cache, sharded: 40 TB / 64 = 625 GB per node fits in RAM. One read of 40 TB from the
        FS instead of 20 × 40 = 800 TB. Needs each node to sample from its own shard (or
        rotate shards between epochs).

7. When does GPUDirect Storage help and when doesn't it?

    ??? note "Answer"
        It removes the host bounce buffer and CPU copy, so it helps when host memory
        bandwidth, PCIe topology or CPU is the limit and data goes straight to GPU unchanged.
        It doesn't help if storage bandwidth is the limit or the data needs CPU decoding
        (JPEG, zstd on CPU) anyway.

8. Why does NFS attribute caching cause "file not found" or stale-size bugs in multi-node jobs?

    ??? note "Answer"
        Clients cache attributes and directory entries for several seconds (`actimeo`). A
        file created on node A may not appear on node B until the cache expires. Use
        close-to-open semantics (writer closes before reader opens), signal via the
        scheduler rather than polling the FS, or reduce `actimeo` for that mount only.

9. Your IOR read result is 3× the filesystem's rated bandwidth. What went wrong?

    ??? note "Answer"
        You measured the page cache. Use `-C` (task reordering) so ranks read data written by
        other nodes, make the data set larger than client RAM, or use `O_DIRECT`
        (`--posix.odirect`), and drop caches between phases.
