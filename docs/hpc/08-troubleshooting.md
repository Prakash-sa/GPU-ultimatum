# 8. Troubleshooting across the stack

How to find which layer (CPU, memory, GPU, PCIe, network, storage, scheduler) is making a
job slow, hung or failed, and step-by-step playbooks for the incidents that come up most.

Maps to the posting: *"Troubleshoot complex performance and reliability issues across the
compute, GPU, network, and storage stack"* and *"Proven ability to diagnose and resolve
complex performance and reliability issues in distributed systems."*

## Method

1. **Write down the symptom precisely.** "Slow" is not a symptom. "Step time went from 410 ms
   to 540 ms on jobs using 32 nodes since Tuesday" is.
2. **Find what changed.** Driver, firmware, kernel, NCCL or PyTorch version, container image,
   dataset, node set, switch config, other jobs on the fabric. Most incidents follow a change.
3. **Compare against a known-good baseline.** A node, a version or a benchmark result from
   before. Without a baseline you cannot say what "normal" is.
4. **Reproduce small.** One node instead of 64; a microbenchmark (nccl-tests, fio, ib_write_bw)
   instead of the full job.
5. **Bisect by layer and by node.** Halve the node set until the bad node shows up. Swap one
   layer at a time (container, NCCL version, transport).
6. **Change one thing at a time.** And write down each result.
7. **Fix, then prove.** Re-run the benchmark and the real job; add a check so it is caught
   automatically next time.

### USE method

For every resource, check **U**tilization, **S**aturation (queueing), and **E**rrors.

| Resource | Utilization | Saturation | Errors |
|---|---|---|---|
| CPU | `mpstat -P ALL 1` | run queue (`vmstat 1`, `r` column), PSI `/proc/pressure/cpu` | `dmesg` MCEs |
| Memory | `free -g`, `numastat -m` | swapping, PSI `/proc/pressure/memory`, reclaim | OOM kills, ECC (`edac-util`) |
| GPU | `nvidia-smi dmon`, DCGM SM activity | throttling, memory near full | XIDs, ECC, row remap |
| PCIe | `nvidia-smi dmon -s t`, `pcm-pcie` | link downtrained | AER errors |
| Network | `ibstat`, port counters, `sar -n DEV` | congestion, `PortXmitWait` | symbol errors, link down, drops |
| Storage | `iostat -x 1`, `lfs`/client stats | `await`, queue depth, RPCs in flight | I/O errors, evictions |

## Which layer?

```mermaid
flowchart TD
    S[Job slow, hung or failed] --> T{What kind?}
    T -->|Failed| F[Read exit code and<br/>sacct State]
    F --> F1{OUT_OF_MEMORY?}
    F1 -->|yes| MEM[Host memory: dataloader,<br/>pinned memory, /dev/shm]
    F1 -->|no| F2{NODE_FAIL or<br/>CUDA error?}
    F2 -->|yes| GPU[GPU / node:<br/>dmesg XIDs, dcgmi diag]
    F2 -->|no| APP[Application bug:<br/>stack trace, reproduce]
    T -->|Hung| H{All ranks hung<br/>or one?}
    H -->|at init| NET[NCCL bootstrap:<br/>NCCL_DEBUG=INFO, ifaces, firewall]
    H -->|mid-run| H2[py-spy dump each rank;<br/>find the rank not in the collective]
    H2 --> H3{Stuck in I/O?}
    H3 -->|yes| STO[Storage: D state,<br/>mount, OST down]
    H3 -->|no| NET2[Network or a GPU fault<br/>on one node]
    T -->|Slow| P{Slow on every node<br/>or a few?}
    P -->|few| STRAG[Straggler: compare<br/>per-node step time]
    P -->|all| P2[Profile one step:<br/>compute vs comm vs data wait]
    P2 -->|data wait| STO2[Storage / dataloader / CPU]
    P2 -->|comm| NET3[Fabric: nccl-tests busbw]
    P2 -->|compute| GPU2[GPU clocks, throttling,<br/>kernel regressions]
```

## Signals and tools by layer

### CPU and memory

```bash
top -H -p <pid>                 # per-thread CPU; a dataloader at 100% on one core
mpstat -P ALL 1                 # are all cores busy, or one?
perf top -p <pid>               # where the CPU time goes
perf stat -e cycles,instructions,cache-misses -p <pid> sleep 10
numastat -p <pid>               # is memory on the wrong NUMA node?
free -g; cat /proc/pressure/memory
dmesg -T | grep -i -E 'oom|killed process'
cat /sys/fs/cgroup/<job cgroup>/memory.events   # oom, oom_kill counts per job
```

### GPU

```bash
nvidia-smi                                  # processes, memory, util, power
nvidia-smi -q -d PERFORMANCE                # clock throttle reasons
nvidia-smi -q -d ECC,ROW_REMAPPER           # ECC counts, pending row remaps
nvidia-smi dmon -s pucvmet                  # power, util, clocks, violations, mem, ECC, PCIe
nvidia-smi topo -m                          # GPU/NIC/CPU affinity matrix
dcgmi diag -r 3                             # medium diagnostic (minutes); -r 4 for long
dmesg -T | grep -i xid
```

Common XID errors (from `NVRM: Xid` lines in `dmesg`):

| XID | Meaning | Usually |
|---|---|---|
| 13 | Graphics engine exception | application bug (bad memory access); check the job first |
| 31 | GPU memory page fault | application bug (illegal address); rarely hardware |
| 43 | GPU stopped processing | follows a user fault; the context was killed |
| 48 | Double-bit ECC error | hardware; the GPU needs a reset, row remap may follow |
| 63 | ECC page retirement / row remap recorded | hardware degraded; watch counts |
| 64 | ECC page retirement / row remap failed | hardware; RMA candidate |
| 74 | NVLink error | NVLink link problem; check other GPUs on the board |
| 79 | GPU has fallen off the bus | hardware, power or PCIe; node needs a reboot, often RMA |
| 94 | Contained ECC error | the affected application was killed; GPU continues |
| 95 | Uncontained ECC error | all applications on the GPU affected; reset needed |

Throttle reasons to know: `SW Power Cap`, `HW Slowdown`, `HW Thermal Slowdown`,
`SW Thermal Slowdown`. Thermal throttling on one node out of many usually means a cooling
or fan problem in that chassis.

### PCIe

```bash
lspci | grep -i -E 'nvidia|mellanox'
sudo lspci -vv -s <bus:dev.fn> | grep -E 'LnkCap|LnkSta'
# LnkCap: Speed 32GT/s, Width x16   <- what the slot supports
# LnkSta: Speed 16GT/s (downgraded), Width x8 (downgraded)   <- a problem
dmesg -T | grep -i -E 'aer|pcie bus error'
```

A GPU or NIC that trained at a lower speed or width runs, but slowly. Often a seating or
riser problem. GPU links can show a lower speed at idle because of power saving, so check
under load.

### Network

```bash
ibstat; ibstatus                       # port state, rate (e.g. 400 Gb/s NDR)
perfquery -x                           # extended port counters
ibdiagnet                              # fabric-wide scan: errors, bad links, speeds
ib_write_bw -d mlx5_0 --report_gbits <server>   # point-to-point bandwidth (perftest)
ib_write_lat -d mlx5_0 <server>
ethtool -S eth0 | grep -i -E 'drop|discard|pause|ecn|cnp'   # RoCE / Ethernet
```

Watch `SymbolErrorCounter`, `LinkDownedCounter`, `PortRcvErrors` (bad cables or optics) and
`PortXmitWait` (congestion). See [Interconnects](03-interconnects.md).

NCCL bandwidth across nodes:

```bash
srun -N 16 --ntasks-per-node=8 --gpus-per-node=8 \
    ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1
```

Compare **busbw** at large message sizes with your baseline. [src/busbw.py](src/busbw.py)
converts nccl-tests algbw to busbw and has an alpha-beta model of ring and tree all-reduce,
so you can tell whether a number is plausible for the link speed.

### Storage

```bash
iostat -x 1                         # local disks: %util, await, aqu-sz
df -h; df -i                        # space and inodes (inode exhaustion fails writes too)
strace -c -f -p <pid>               # syscall counts: thousands of open/stat = metadata storm
strace -f -e trace=openat,stat -p <pid> 2>&1 | head
lfs df -h /lustre                   # per-OST fullness
lfs check servers                   # can the client reach every MDT/OST?
lctl get_param osc.*.rpc_stats      # client RPC sizes and RPCs in flight
lctl get_param llite.*.stats        # client ops: open, close, getattr counts
nfsstat -c; mountstats              # NFS client
```

See [Parallel storage](04-parallel-storage.md).

## Playbooks

### (a) Multi-node training is 30% slower than last week

1. Confirm with numbers: step time per job from logs, same model, same node count.
2. List what changed: image, NCCL/PyTorch versions, driver, firmware, switch config, dataset,
   node set. Check change logs.
3. Profile one step (PyTorch profiler or Nsight Systems, [Profiling](../notes/06-profiling.md)):
   is the extra time in compute, communication, or waiting for data?
4. **Communication**: run nccl-tests on the same nodes; compare busbw to the baseline. Check
   `NCCL_DEBUG=INFO` output: is it using IB/RDMA (`NET/IB`) or did it fall back to sockets
   (`NET/Socket`)? Is GPUDirect RDMA on (`GDRDMA`)? Did the topology placement change (more
   switch hops)?
5. **Compute**: check clocks and throttle reasons across nodes; check for a kernel regression
   after a framework upgrade (compare per-kernel times).
6. **Data**: dataloader workers at 100% CPU? Storage latency higher? Another job hammering the
   filesystem?
7. Bisect: old image on the same nodes; same image on old nodes.

### (b) NCCL hangs at init or during all-reduce

At init:

1. `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET` and read the first lines of every rank.
2. Wrong interface: set `NCCL_SOCKET_IFNAME` to the right one (bootstrap uses TCP sockets).
3. Firewall or different subnets between nodes; check `MASTER_ADDR`/port reachability.
4. Mismatched NCCL versions between ranks or containers.
5. IB devices not visible in the container (missing `/dev/infiniband`, missing
   `--device` or the wrong `NCCL_IB_HCA`).

During a run:

1. Find which rank is not in the collective: `py-spy dump --pid <pid>` on each rank, or
   PyTorch's NCCL flight recorder (`TORCH_NCCL_TRACE_BUFFER_SIZE`) and watchdog timeout logs.
2. Usually one rank took a different code path (data-dependent branch, exception swallowed),
   one rank is stuck in I/O, or one node has a hardware fault (check XIDs, IB link down).
3. Set `TORCH_NCCL_ASYNC_ERROR_HANDLING=1` (default in recent PyTorch) so a hang becomes an
   error after the timeout instead of hanging forever.

### (c) One straggler node

Synchronous training runs at the speed of the slowest rank.

1. Log per-rank step time or per-rank compute time; find the outlier.
2. On that node: clocks and throttle reasons, XIDs, PCIe link width, IB port counters,
   `numastat`, other processes (`ps`, leftover processes from earlier jobs), CPU frequency
   governor.
3. Run single-node tests: `dcgmi diag -r 3`, local nccl-tests, `ib_write_bw` to a good node.
4. Drain it with a clear reason; replace; add the failing check to the health check.

### (d) Slow I/O on Lustre, or a metadata storm

Symptoms: `ls` on the filesystem hangs for everyone; job is slow in the first minutes; MDS
load is high.

1. Who: Lustre jobstats (`lctl get_param mdt.*.job_stats`) show ops per job ID.
2. What: `strace -c` on the job shows thousands of `open`/`stat` calls; dataset is millions of
   small files; Python imports from a shared filesystem at 1000 ranks.
3. Fix now: pause or reduce the job; ask the user to stage data.
4. Fix properly: pack small files into large shards (WebDataset tar, Parquet, HDF5,
   [File formats](05-file-formats-compression.md)); stage to node-local NVMe; put
   environments in a container image rather than on Lustre; set a sensible stripe count for
   large files and keep small files unstriped.

### (e) A GPU fell off the bus (XID 79)

1. `nvidia-smi` shows `ERR!` or lists fewer GPUs; `dmesg` shows XID 79.
2. Drain the node (`scontrol update ... state=drain reason="xid79 gpu3"`). The job on it has
   failed; requeue it elsewhere.
3. Collect `nvidia-bug-report.sh`, BMC logs (power, thermal), `lspci` output.
4. Reboot; run `dcgmi diag -r 3` and a burn-in. If it repeats, RMA.
5. Track per serial number: repeat offenders are hardware.

### (f) Out of memory on the host (dataloader)

1. `sacct` State `OUT_OF_MEMORY`, or `dmesg` shows the OOM killer.
2. Common causes: many dataloader workers each copying the dataset (Python copy-on-write
   breaks because of reference counts); large `prefetch_factor`; pinned memory buffers;
   `/dev/shm` counted against the job.
3. Measure: `MaxRSS` in `sacct`, per-process RSS, `memory.events` in the cgroup.
4. Fix: fewer workers; memory-map data (NumPy memmap, Arrow) instead of loading it in each
   worker; keep the dataset in shared memory once; ask for the right `--mem`.

### (g) Jobs pending forever with idle nodes

1. `squeue -o "%i %u %R"` for reasons; `sinfo -R` for drained nodes.
2. Reservations (`scontrol show res`) holding nodes.
3. Limits: `AssocGrpGRES`, `QOSMaxGRESPerUser`.
4. Fragmentation: idle GPUs spread across partially used nodes.
5. Backfill not reaching the job: `sdiag` backfill depth; increase `bf_max_job_test`, cap per
   user.
6. Constraints that no node satisfies (`BadConstraints`). See
   [Slurm](07-slurm-and-meta-schedulers.md).

### (h) Intermittent packet loss on RoCE

RoCE needs a (near) lossless network; drops cause go-back-N retransmits and large slowdowns.

1. NIC counters: `ethtool -S` for `out_of_sequence`, `packet_seq_err`, `rx_discards`,
   `np_cnp_sent`/`rp_cnp_handled` (ECN congestion notifications).
2. Switch counters per port: drops per priority, PFC pause frames sent and received, ECN
   marks, buffer use.
3. Check config consistency: the RoCE traffic class/priority and DSCP mapping must match on
   the NIC and every switch; PFC enabled only on that priority; MTU consistent.
4. Look for a PFC storm (one port pausing for a long time) or a bad optic (CRC errors).
5. Reproduce with `ib_write_bw` across the suspect path while watching counters.

## Known-good baselines

- Keep a **baseline per node type**: `dcgmi diag`, single-node and multi-node nccl-tests busbw,
  `ib_write_bw` per port, STREAM, fio and IOR to each filesystem, a short real training job's
  step time.
- Run them in **acceptance** and after every driver, firmware, kernel or fabric change.
- Store results with version metadata (driver, CUDA, NCCL, firmware, kernel) so you can diff.
- Run a lightweight subset in the **prolog/health check** and the full set weekly or when a
  node comes back from repair.

## Postmortem template

```markdown
## Summary
One paragraph: what happened, impact, duration.

## Impact
Jobs/users affected, GPU-hours lost, deadlines missed.

## Timeline (UTC)
- 09:12 First alert / report
- 09:40 Identified as ...
- 10:05 Mitigated by ...
- 12:30 Resolved

## Root cause
The technical chain of causes, with evidence (counters, logs, benchmarks).

## Detection
How we found out. How we should have found out sooner.

## What went well / what did not

## Action items
| Action | Owner | Ticket | Due |
|---|---|---|---|
| Add check X to health check | | | |
```

Keep it blameless and specific. The best action items make the same failure automatically
detected or impossible.

## Check yourself

1. A 64-node training job is 30% slower than last week. Walk through your first steps.

    ??? note "Answer"
        Get exact numbers, list what changed (images, versions, firmware, fabric, node set),
        profile one step to split compute vs communication vs data wait, then test the
        suspect layer with a microbenchmark against the baseline (nccl-tests busbw, clocks,
        storage latency). Bisect nodes and versions.

2. NCCL output shows `NET/Socket` instead of `NET/IB`. What does that mean and what do you check?

    ??? note "Answer"
        NCCL fell back to TCP sockets, which is far slower. Check IB devices are visible
        (in the container too), `NCCL_IB_HCA`, that the `rdma-core`/plugin libraries are
        present, `NCCL_IB_DISABLE` is not set, and the ports are up.

3. What is XID 79 and what do you do?

    ??? note "Answer"
        The GPU fell off the PCIe bus. Drain the node, collect `nvidia-bug-report.sh` and
        BMC logs, reboot, run diagnostics and burn-in. Repeats mean RMA.

4. How do you find a straggler in a synchronous job?

    ??? note "Answer"
        Compare per-rank step or compute times; the others wait in the all-reduce, so the slow
        rank is the one with the least communication wait. Then check that node's clocks,
        throttling, PCIe link, IB counters and stray processes.

5. Everyone's `ls` on Lustre is hanging. What is the likely cause and how do you find it?

    ??? note "Answer"
        A metadata storm on the MDS: some job doing huge numbers of open/stat calls on small
        files. Use jobstats on the MDT to find the job ID, confirm with `strace -c`, then
        throttle it and fix the data layout.

6. `lspci -vv` shows `LnkSta: Width x8 (downgraded)` on a GPU. Why does it matter?

    ??? note "Answer"
        The link trained at half width, so host-device and GPUDirect traffic get half the
        bandwidth. It is usually a seating, riser or slot fault. It only shows as slowness,
        so it must be checked explicitly.

7. A job is killed with OUT_OF_MEMORY but GPU memory is fine. Likely cause?

    ??? note "Answer"
        Host memory: dataloader workers each holding a copy of the dataset, prefetch
        buffers, pinned memory or `/dev/shm`. Reduce workers, memory-map data, size `--mem`
        from `sacct` MaxRSS.

8. What is the USE method?

    ??? note "Answer"
        For every resource check Utilization, Saturation (queueing) and Errors. It gives a
        complete checklist so you do not stop at the first plausible cause.

9. Why are known-good baselines essential?

    ??? note "Answer"
        Without them you cannot tell whether a number is bad. With baselines stored per node
        type and software version, you can diff after any change and catch regressions in
        acceptance or health checks.
