# 6. Data movement: ingest, replication, tiering, archive

How data gets into the cluster, between sites, down to cheaper tiers and finally into an
archive, and the tools and math behind each step. Maps to the posting's "own data movement
workflows across environments, including ingest, replication, tiering, and archiving".

```mermaid
flowchart LR
  SRC[Vendors / exchanges / other sites] --> LZ[Landing zone]
  LZ --> VAL[Validate + checksum]
  VAL --> CONV[Convert to columnar]
  CONV --> HOT[Hot: NVMe / flash tier]
  HOT -->|policy: age, access| WARM[Warm: parallel FS]
  WARM -->|policy| COLD[Cold: object store]
  COLD -->|retention| ARCH[Archive: tape / Glacier]
  WARM <-->|replication| DR[Second site]
```

## Why a single copy is slow over distance

TCP keeps at most one **window** of unacknowledged data in flight. Throughput of one
stream is limited by:

$$\text{throughput} \le \frac{\text{window}}{\text{RTT}}$$

The window needed to fill a link is the **bandwidth-delay product** (BDP):

$$\text{BDP} = \text{bandwidth} \times \text{RTT}$$

Worked example: 100 Gb/s link between New York and Chicago, RTT ≈ 20 ms.

- BDP = 100 × 10⁹ b/s × 0.020 s = 2 × 10⁹ bits = **250 MB** in flight.
- Linux default max receive buffer is a few MB. With a 6 MB window:
  6 MB / 0.020 s = 300 MB/s = 2.4 Gb/s, **2.4% of the link**.
- Packet loss makes it worse: classic TCP throughput falls roughly as
  MSS / (RTT × √loss). A 0.01% loss rate over 20 ms caps one Reno-style stream to a
  few hundred Mb/s.

Fixes:

1. **Tune buffers** on both ends (and use BBR on long paths):
   ```bash
   sysctl -w net.core.rmem_max=268435456 net.core.wmem_max=268435456
   sysctl -w net.ipv4.tcp_rmem="4096 87380 268435456"
   sysctl -w net.ipv4.tcp_wmem="4096 65536 268435456"
   sysctl -w net.ipv4.tcp_congestion_control=bbr
   ```
2. **Parallel streams**: many TCP connections each with a smaller window (GridFTP,
   bbcp, rclone `--transfers`, parallel rsync).
3. **Many files at once**: per-file overhead (open, checksum, close) also dominates for
   small files; parallelism hides it.
4. **Dedicated transfer nodes** (DTNs) on a clean path (Science DMZ pattern): tuned hosts,
   no firewall doing deep inspection, direct access to the parallel FS.

## Tools

| Tool | Parallel | Good for | Limits |
|---|---|---|---|
| `rsync` | no (one stream, one file at a time) | incremental sync, small trees, preserving metadata | slow on WAN and on millions of files; builds the file list up front |
| parallel rsync (`fpsync`, `msrsync`, `parsyncfp`) | yes | splitting a big tree across many rsync workers | still rsync per file |
| `bbcp` | many streams per file | point-to-point bulk copies over WAN | needs both ends; not a sync tool |
| GridFTP / **Globus** | streams + files, managed | research site-to-site transfers, retries, checksums, endpoints | needs Globus endpoints |
| `rclone` | yes (`--transfers`, `--checkers`) | any cloud / object store / SFTP | object semantics, not POSIX |
| `s5cmd` | very high | bulk S3 copy, many objects | S3 only |
| `aws s3 sync` / `cp` | moderate | simple S3 jobs | slower than s5cmd at scale |
| **mpiFileUtils** (`dcp`, `dsync`, `dcmp`, `drm`, `dwalk`) | MPI across nodes | copying/comparing/deleting huge trees on parallel FS | needs MPI; within reach of one cluster |
| `lfs migrate`, `lfs mirror` | per file | moving between OST pools, rebalancing, mirroring inside Lustre | Lustre only |
| NFS server-side copy (`copy_file_range`, NFSv4.2) | — | copying within one NFS server without client traffic | server support needed |

Examples:

```bash
# parallel rsync over 16 workers
fpsync -n 16 -v /lustre/src/ /gpfs/dst/

# MPI copy of a tree with 1M files, 64 ranks over 4 nodes
srun -N4 -n64 dcp --preserve /lustre/proj/run42 /gpfs/archive/run42
srun -N4 -n64 dcmp /lustre/proj/run42 /gpfs/archive/run42    # verify

# S3 bulk upload
s5cmd --numworkers 256 cp '/data/shards/*' s3://bucket/shards/
rclone copy /data/shards remote:bucket/shards --transfers 64 --checkers 128

# WAN bulk copy, 16 streams
bbcp -s 16 -w 8M -P 10 bigfile.tar user@remote:/data/
```

## Integrity

A copy is not done until it is verified.

- **Checksums**: xxHash (xxh64/xxh128, several GB/s per core) for speed; SHA-256 when it
  must be cryptographic or for audit; MD5 only for compatibility (S3 ETag is MD5 only for
  non-multipart uploads).
- **End-to-end**: checksum at the source before sending, recompute at the destination
  after writing (after a cache flush, reading back from disk). Checksumming in flight only
  proves the network was fine.
- **Manifests**: a file listing path, size, mtime and checksum for every file, stored with
  the data. Diffs between manifests show what changed and what is missing.

  ```bash
  find /data/2026-11-02 -type f -print0 | xargs -0 -P 32 -n 100 xxh128sum > manifest.xxh
  xxh128sum -c manifest.xxh       # at destination
  ```
- Tools that verify for you: Globus (checksum option), `rclone check`, `dcmp`, `rsync -c`
  (slow: full reads both ends).

## Ingest pipelines

External data (market data vendors, exchanges, alt data) arrives on a schedule and must
be safe to use.

```mermaid
flowchart LR
  A[Vendor SFTP / S3 / feed] --> B[landing/2026-11-02/<br/>raw, immutable]
  B --> C{validate:<br/>checksums, row counts,<br/>schema, ranges}
  C -- fail --> Q[quarantine + alert]
  C -- pass --> D[convert: CSV/FIX/PCAP<br/>to Parquet or kdb+]
  D --> E[staging/.tmp-xyz]
  E -->|atomic rename| F[published/date=2026-11-02]
```

Principles:

- **Raw is immutable.** Keep what the vendor sent, exactly, so any later stage can be rerun.
- **Idempotent stages.** Rerunning a stage for the same date gives the same output and
  does not duplicate rows. Key outputs by (dataset, date, version).
- **Atomic publish.** Write to a temporary path on the same filesystem, then `rename` to the
  final name (or swap a symlink). Readers never see half-written data. Across object
  stores, write the data, then write a `_SUCCESS` marker or commit a table snapshot
  (Iceberg/Delta) last.
- **Validation**: file count and sizes, checksums, schema, row counts vs vendor control
  totals, value ranges, timestamp monotonicity, gaps in symbols or times.
- **Late and corrected data**: vendors restate. Write a new version, never edit in place,
  so backtests stay reproducible (see point-in-time correctness in
  [file formats](05-file-formats-compression.md)).
- **Orchestration**: Airflow, Dagster, Prefect or cron + Slurm; alert on missing or late
  data, not only on failures.

## Replication

| | Synchronous | Asynchronous |
|---|---|---|
| Write completes when | both sites have it | local site has it |
| Data loss on site failure (RPO) | zero | up to the replication lag |
| Write latency | + inter-site RTT | unchanged |
| Distance | metro only (a few ms RTT) | any |

- **RPO** (recovery point objective): how much data you can lose. **RTO** (recovery time
  objective): how long until service is back.
- **Snapshots** (ZFS, GPFS, VAST, NetApp) give point-in-time copies cheaply;
  **snapshot shipping** (send only changed blocks between snapshots) is efficient async
  replication.
- Filesystem-native: GPFS AFM-DR, VAST replication, Lustre has no built-in async
  replication; use its changelogs to drive incremental copies (`lustre_rsync`, or
  Robinhood-driven sync).
- Object storage: S3 cross-region replication, versioning plus object lock.
- **A replica is not a backup**: deletions and corruption replicate too. Keep snapshots or
  versions with retention on the replica.
- Test failover. An unrehearsed DR site is a guess.

## Tiering

| Tier | Media | Cost | Latency / bandwidth | Holds |
|---|---|---|---|---|
| Hot | local NVMe, flash parallel FS | highest | µs, highest bandwidth | active training sets, scratch, checkpoints |
| Warm | parallel FS (HDD or QLC) | medium | ms, high aggregate | project data, recent history |
| Cold | object storage (on-prem or cloud) | low | 10–100 ms, high with parallelism | older history, model artifacts |
| Archive | tape, Glacier Deep Archive | lowest | minutes to hours to recall | compliance, raw history |

Mechanisms:

- **HSM (hierarchical storage management)**: the file stays in the namespace as a stub;
  its data moves to a lower tier and is recalled on access. Users see one path.
- **Lustre HSM**: a coordinator on the MDT plus **copytools** on agent nodes move file
  data to an archive backend (POSIX, S3, tape via a product). Commands:
  ```bash
  lfs hsm_archive /lustre/proj/old.dat
  lfs hsm_release /lustre/proj/old.dat     # free OST space; stub remains
  lfs hsm_state   /lustre/proj/old.dat
  lfs hsm_restore /lustre/proj/old.dat     # or recalled automatically on read
  ```
  Policies are usually driven by Robinhood, which scans the namespace into a database.
- **GPFS policy engine / ILM**: rules move files between pools and to external pools
  (tape via Storage Protect / HPSS, or cloud via TCT):
  ```sql
  RULE EXTERNAL POOL 'tape' EXEC '/usr/lpp/mmfs/bin/...'
  RULE 'to_tape' MIGRATE FROM POOL 'capacity' TO POOL 'tape'
       WHERE FILE_SIZE > 1048576 AND CURRENT_TIMESTAMP - ACCESS_TIME > INTERVAL '180' DAYS
  ```
- **VAST / WEKA / DDN**: tier or replicate to S3 targets built-in.
- **S3 lifecycle rules**: transition to Infrequent Access / Glacier classes after N days,
  expire after M.

Choosing policy:

- By **access time** (atime may be disabled or `relatime`; use the FS's own access tracking
  if available), by **size** (only move big files; tiny files cost more in recall overhead
  than they save), by **project** (closed projects go cold).
- Recalls from tape are slow and serial per tape; bundle small files (tar) before
  archiving so one recall gets a whole dataset.

## Archiving

- **Tape (LTO)**: cheapest per TB, long life, offline (air gap protects from ransomware).
  LTO-9 holds 18 TB native per cartridge. Recall is minutes per tape plus seek; plan
  recalls as batch jobs.
- **Cloud archive classes**: S3 Glacier Instant Retrieval (ms), Flexible Retrieval
  (minutes to hours), Deep Archive (hours, lowest price). Minimum storage durations and
  retrieval fees apply; small objects are inefficient.
- **Retention and legal hold** (important in finance): regulations (for example SEC
  17a-4, FINRA, MiFID II record keeping) can require records to be kept for years in
  non-rewritable, non-erasable form. Implement with WORM storage: S3 Object Lock in
  compliance mode, immutable snapshots, WORM tape. A **legal hold** blocks deletion
  regardless of normal retention until released.
- Keep enough metadata (manifest, schema, format version, code version) with the archive
  that it can be read in ten years.

## Lifecycle and capacity

- **Scratch purge**: delete files not accessed in N days (often 30–90) from scratch;
  warn users first; run with Robinhood, `lfs find`, GPFS policies or `mpiFileUtils drm`,
  never `rm -rf` from one node on billions of files.
  ```bash
  lfs find /lustre/scratch -type f -atime +60 -print0 | xargs -0 -P 16 rm -f
  ```
- **Quotas** per user/project on space and inodes; inode quotas catch small-file abuse early.
- **Capacity planning**: track growth per dataset per month; add ingest rate × retention
  per tier; keep parallel filesystems below ~80% full (performance degrades and
  fragmentation grows as they fill); plan procurements a year ahead.
- Report usage per project so owners see their cost.

## Runbook: moving 500 TB between sites

Goal: copy 500 TB (say 40 million files) from site A's Lustre to site B's GPFS over a
100 Gb/s link with ~25 ms RTT, verified, with minimal disruption.

1. **Size it.** 500 TB at 100 Gb/s line rate is 500 × 10¹² × 8 / 10¹¹ = 40,000 s ≈
   11 hours. Expect 50–80% of line rate in practice: **plan 1–2 days** of transfer, plus
   verification. If the link is shared or slower, compute again; shipping drives
   (or a cloud data box) may win below ~10 Gb/s.
2. **Survey the data.** File count, size histogram, largest directories (`dwalk`,
   Robinhood, `lfs find`). Small files: tar them into ~1–10 GB bundles first, or use a tool
   that handles many files in parallel.
3. **Prepare endpoints.** Dedicated transfer nodes on each side with 100 GbE, tuned TCP
   buffers (BDP = 100 Gb/s × 25 ms ≈ 312 MB), BBR, jumbo frames end to end (check with
   `ping -M do -s 8972`), direct mounts of both filesystems. Test with `iperf3 -P 8`
   to confirm the network delivers before blaming storage.
4. **Benchmark storage** at both ends (IOR or `dd`/fio on the DTN mount) so the
   filesystems are not the bottleneck; stripe the destination directories appropriately.
5. **Choose the tool.** Globus (managed, retries, checksum verification) or several
   `bbcp`/`rclone`/parallel rsync workers across multiple DTNs, each owning a
   subset of top-level directories.
6. **Build source manifests** (path, size, mtime, xxh128) in parallel before copying.
7. **Bulk copy** while the source stays live. Monitor throughput per worker, retransmits
   (`ss -ti`, `nstat`), and storage load; throttle if production jobs suffer.
8. **Verify** with destination checksums against the manifest; recopy mismatches.
9. **Delta pass.** Freeze writes (or snapshot), run a final incremental sync of files changed
   since the manifest, verify again. This window is short because only changes move.
10. **Cut over**: switch paths/mount points or job configs, keep the source read-only for an
    agreed period, then decommission. Record what moved, checksums and timings.

## Check yourself

1. One `scp` between two sites on a 100 Gb/s link gets 2 Gb/s. Why, and how do you fix it?

    ??? note "Answer"
        One TCP stream is limited to window / RTT; default buffers are far below the
        bandwidth-delay product, and scp adds encryption on one core. Raise socket buffers
        to the BDP, use BBR, and use parallel streams and files (bbcp, Globus, rclone,
        parallel rsync) from tuned transfer nodes.

2. Compute the BDP for 400 Gb/s with 50 ms RTT.

    ??? note "Answer"
        400 × 10⁹ × 0.05 = 2 × 10¹⁰ bits = 2.5 GB in flight. No single stream will hold
        that; you need many streams.

3. Why is rsync a poor choice for copying 100 million small files on a parallel FS, and what would you use instead?

    ??? note "Answer"
        rsync is single-threaded per invocation, builds a full file list first and does
        one file at a time, so metadata latency dominates. Use mpiFileUtils `dcp`/`dsync`
        across nodes, or fpsync/msrsync with many workers; or tar the data first.

4. How do you make a daily ingest safe against partial writes and reruns?

    ??? note "Answer"
        Keep raw data immutable, make every stage idempotent and keyed by date/version,
        write to a temp path and atomically rename (or commit a table snapshot) only after
        validation, and quarantine failures with alerts.

5. What is the difference between replication and backup?

    ??? note "Answer"
        Replication copies the current state, including deletions and corruption, to
        another place for availability. Backup keeps point-in-time versions with
        retention so you can go back. You need versions/snapshots on the replica to have
        both.

6. Explain RPO and RTO, and which replication mode gives RPO = 0.

    ??? note "Answer"
        RPO: maximum acceptable data loss (time). RTO: maximum acceptable downtime.
        Synchronous replication gives RPO 0 at the cost of write latency, so only over
        metro distances.

7. Design a tiering policy for a 10 PB research filesystem.

    ??? note "Answer"
        Hot flash for active datasets and checkpoints; warm parallel FS for project data;
        move files larger than ~1 MB not accessed for 90–180 days to object or tape via
        HSM/policy engine; bundle small files before archive; scratch purge after 30–60
        days; quotas on space and inodes; report per-project usage.

8. Why should small files be bundled before going to tape?

    ??? note "Answer"
        Tape is sequential with slow seeks and mounts; recalling thousands of small
        files means thousands of seeks, possibly across many cartridges. One tar per
        dataset recalls in one sequential read.

9. How do you meet a WORM retention requirement for trade records?

    ??? note "Answer"
        Store them on storage that enforces immutability for the retention period:
        S3 Object Lock in compliance mode, immutable snapshots or WORM tape, with legal
        hold support, audit logs and checksums verified periodically.
