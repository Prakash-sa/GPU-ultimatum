# 1. Linux for HPC nodes

Every layer of an HPC or ML cluster sits on a Linux node. This page covers what is on
that node and which knobs matter: boot, kernel tunables, NUMA, the NVIDIA driver stack,
RDMA modules, identity, time and security.

Maps to the posting's "strong Linux systems administration skills" and "design, deploy
and operate HPC and ML infrastructure".

## Node anatomy

A cluster is not one kind of machine. Each role has a different job and a different
failure mode.

```mermaid
flowchart LR
    U[Users] --> L[Login nodes]
    L --> H[Head / controller nodes<br/>slurmctld, slurmdbd, provisioning]
    H --> C1[CPU compute nodes]
    H --> C2[GPU compute nodes]
    C1 --- F[(High-speed fabric<br/>InfiniBand / RoCE)]
    C2 --- F
    F --- S[Storage servers<br/>Lustre, GPFS, VAST, DDN]
    H -. management network .- C1
    H -. management network .- C2
```

| Role | Runs | Notes |
|---|---|---|
| Login | ssh, compilers, editors, `sbatch` | Shared by many users. Limit CPU and memory per user (cgroups). No heavy jobs. |
| Head / controller | `slurmctld`, `slurmdbd`, database, provisioning, DNS/DHCP | Usually a pair for HA. If it dies, running jobs continue but nothing new starts. |
| Compute (CPU) | `slurmd`, user jobs | Many cores, lots of memory bandwidth. |
| Compute (GPU) | `slurmd`, NVIDIA driver, fabric manager, DCGM | 4–8 GPUs, 1 NIC per GPU on training nodes. |
| Storage | Lustre MDS/OSS, GPFS NSD servers, appliance controllers | Often managed by the vendor or a separate team. |
| Service | monitoring, LDAP, license servers, container registry | Keep off compute nodes. |

There are usually several networks:

- **Management / BMC** (IPMI or Redfish): power, console, firmware. Out-of-band.
- **Provisioning / Ethernet**: PXE boot, ssh, config management.
- **High-speed fabric**: InfiniBand or RoCE for MPI, NCCL and storage. See
  [Interconnects](03-interconnects.md).

## Boot and images

Most clusters do not install an OS per node by hand. They boot every node from the same
image.

1. Node powers on, the NIC does **PXE** (or HTTP boot / iPXE).
2. DHCP gives an address and a boot file. TFTP or HTTP serves the kernel and initramfs.
3. The node either:
    - **stateless / diskless**: loads the root filesystem into RAM (tmpfs) or mounts it
      read-only over NFS; local disk is only scratch, or
    - **stateful**: installs the image to local disk (kickstart, autoinstall) and boots
      from it afterwards.
4. Config management (Ansible, Salt) or the provisioning tool applies node-specific
   settings, then `slurmd` starts and the node joins the partition.

| Approach | Pros | Cons |
|---|---|---|
| Stateless (Warewulf, xCAT diskless) | Every reboot is a clean, identical node. Drift is impossible. | Image eats RAM. Changes need an image rebuild and reboot. |
| Stateful + config management | Flexible, easy small changes | Drift creeps in. "Works on node 12 but not 13". |

Image builds and rollouts are covered in [Automation](09-automation-observability.md).

## Kernel tunables

Set them with files in `/etc/sysctl.d/` and apply with `sysctl --system`. Below are the
ones that come up most. Treat the values as starting points, not rules.

### Networking (TCP, for Ethernet storage and data movement)

```bash
# Larger socket buffers for high bandwidth-delay links (e.g. 100 GbE, WAN replication)
net.core.rmem_max = 268435456
net.core.wmem_max = 268435456
net.ipv4.tcp_rmem = 4096 87380 134217728
net.ipv4.tcp_wmem = 4096 65536 134217728
net.core.netdev_max_backlog = 250000
net.ipv4.tcp_mtu_probing = 1
```

- Buffer needed ≈ bandwidth × RTT. 100 Gb/s × 1 ms ≈ 12.5 MB.
- **MTU 9000 (jumbo frames)** on storage and RoCE networks. Every hop must agree, or
  you get silent fragmentation or drops.
- RDMA traffic bypasses the TCP stack, so these do not affect NCCL over InfiniBand.

### Memory

| Setting | Typical HPC value | Why |
|---|---|---|
| `vm.swappiness` | 0–10, or no swap at all | Swapping a compute job is worse than killing it. |
| `vm.overcommit_memory` | 0 (default) or 2 on strict sites | 2 makes `malloc` fail early instead of OOM later. |
| `vm.zone_reclaim_mode` | 0 | 1 makes the kernel reclaim local pages instead of using the other socket; it hurts most workloads. |
| `vm.min_free_kbytes` | raised on large-memory nodes | Keeps room for network and RDMA allocations under pressure. |
| `kernel.numa_balancing` | often 0 on pinned jobs | Automatic page migration fights explicit binding. |

### Transparent hugepages vs hugepages

- **Hugepages** (2 MB or 1 GB) cut TLB misses for large arrays.
- **Transparent Huge Pages (THP)** gives them automatically. Setting is in
  `/sys/kernel/mm/transparent_hugepage/enabled` (`always`, `madvise`, `never`).
- `always` can cause latency spikes from `khugepaged` compaction. Many sites pick
  `madvise`: only programs that ask get hugepages.
- **Explicit hugepages** (`vm.nr_hugepages`, `hugetlbfs`) are reserved at boot. Used by
  DPDK, some MPI libraries and latency-sensitive trading code. Reserved memory is not
  available to anything else.

## NUMA

A two-socket server is two computers sharing a fast link. Memory, PCIe devices (GPUs,
NICs, NVMe) and cores all belong to one socket. Crossing to the other socket costs
latency and bandwidth. [How GPUs talk to each other](../notes/10-multi-gpu-communication.md)
shows the GPU side of this.

```bash
lscpu | grep -i numa              # how many NUMA nodes, which CPUs belong to each
numactl --hardware                # node sizes and the distance matrix
lstopo --no-io                    # hwloc: picture of sockets, caches, cores
lstopo                            # with PCIe devices: which GPU/NIC sits on which socket
nvidia-smi topo -m                # GPU <-> GPU, GPU <-> NIC, and CPU affinity per GPU
cat /sys/class/net/ib0/device/numa_node   # NUMA node of a NIC
```

Rules:

- **Bind each rank to the socket of its GPU and its NIC.** `numactl --cpunodebind=N
  --membind=N`, Slurm `--cpu-bind`, or `srun --gpu-bind=closest`.
- **Pair each GPU with the NIC on the same PCIe switch.** NCCL reads the topology and does
  this when it can (`NCCL_TOPO_DUMP_FILE` to see what it found).
- **Watch for NPS settings** on AMD EPYC (NUMA per socket = 1, 2, 4). More NUMA nodes
  means more locality and more chances to get binding wrong.
- `numastat -p <pid>` shows where a process's memory actually landed.

## CPU power and interrupts

| Knob | Command | HPC choice |
|---|---|---|
| Frequency governor | `cpupower frequency-info`, `cpupower frequency-set -g performance` | `performance` for steady jobs and benchmarks |
| C-states | `cpupower idle-info`, kernel args `intel_idle.max_cstate=1` or `processor.max_cstate=1` | Limit deep C-states on latency-sensitive nodes; costs power |
| Turbo / boost | BIOS or `/sys/devices/system/cpu/cpufreq/boost` | On for throughput; off for reproducible timing |
| SMT (hyperthreads) | BIOS or `/sys/devices/system/cpu/smt/control` | Often off for MPI codes; test both |
| IRQ affinity | `/proc/irq/<n>/smp_affinity_list`, `set_irq_affinity` scripts from NIC vendors | Steer NIC interrupts to cores on the NIC's socket, away from job cores |
| irqbalance | `systemctl stop irqbalance` | Disable or configure when you pin IRQs by hand |
| `tuned` profiles | `tuned-adm profile latency-performance` or `network-latency` | A packaged set of the above |

For trading-adjacent low latency, people also use `isolcpus`, `nohz_full` and
`rcu_nocbs` to keep the kernel off chosen cores. That is rarely needed on batch
training nodes.

## cgroups v2 and systemd

cgroups limit and account for CPU, memory, devices and I/O per group of processes. Slurm
uses them to confine each job to the resources it asked for.

- **v2** has one unified hierarchy at `/sys/fs/cgroup`. Check with
  `stat -fc %T /sys/fs/cgroup` (`cgroup2fs` means v2).
- In Slurm: `ProctrackType=proctrack/cgroup`, `TaskPlugin=task/cgroup,task/affinity`,
  and `cgroup.conf` with `ConstrainCores=yes`, `ConstrainRAMSpace=yes`,
  `ConstrainDevices=yes`. `ConstrainDevices` is what stops a job from touching GPUs it was
  not given.
- On login nodes, systemd slices limit each user:
  `systemctl set-property user-1000.slice MemoryMax=16G CPUQuota=400%`, or a drop-in for
  all users.
- `systemd-cgtop` shows live usage per cgroup.

## Limits

```bash
ulimit -a
cat /etc/security/limits.d/*.conf
```

- **`memlock`** must be `unlimited` for RDMA. Verbs pin (register) memory; with a small
  memlock limit, MPI and NCCL fail with "cannot allocate memory" or fall back to TCP.
  Slurm jobs inherit limits from `slurmd`, so also set `LimitMEMLOCK=infinity` in the
  `slurmd` systemd unit, and check `PropagateResourceLimits` in `slurm.conf`.
- `nofile` (open files): raise for data loaders and parallel filesystems with many files.
- `nproc`, `stack`: occasionally needed by large MPI or Fortran codes.

## The NVIDIA driver stack

```mermaid
flowchart TB
    A[PyTorch / CUDA app] --> R[CUDA runtime<br/>libcudart, shipped with the app]
    R --> D[CUDA driver API<br/>libcuda.so, from the driver]
    D --> K[nvidia.ko kernel module]
    K --> G[GPUs]
    FM[nvidia-fabricmanager<br/>NVSwitch systems] --> K
    PD[nvidia-persistenced] --> K
    DC[DCGM / nv-hostengine] --> K
    PM[nvidia-peermem] --> K
    PM --> M[mlx5 / OFED<br/>RDMA NIC]
```

| Piece | What it does | What goes wrong |
|---|---|---|
| Kernel driver (`nvidia.ko`) | Talks to the hardware | Version must match `libcuda`. Kernel updates break DKMS builds. |
| CUDA driver vs runtime | Driver must be new enough for the app's CUDA version (forward compatibility has limits) | "CUDA driver version is insufficient for CUDA runtime version". |
| `nvidia-persistenced` | Keeps the driver loaded when no process uses the GPU | Without it, every job pays a slow init, and settings reset. |
| `nvidia-fabricmanager` | Configures NVSwitch on HGX/DGX boards | If it is not running or its version does not match the driver, CUDA init fails or GPUs cannot P2P. |
| DCGM | Health, diagnostics, telemetry, job stats | Feeds the DCGM exporter; see [Automation](09-automation-observability.md). |
| MIG (A100/H100) | Splits one GPU into isolated instances | Needs reconfiguration and usually a GPU reset; Slurm must know the slices. |

### Commands you will use daily

```bash
nvidia-smi                                   # overview
nvidia-smi -q -d ECC,RETIRED_PAGES,ROW_REMAPPER   # memory errors and repairs
nvidia-smi -q -d PERFORMANCE                 # throttle reasons (power, thermal, sync boost)
nvidia-smi topo -m                           # interconnect matrix
nvidia-smi nvlink -s                         # NVLink state per link
nvidia-smi -pm 1                             # persistence mode (prefer the daemon)
nvidia-smi -r -i 3                           # reset GPU 3 (no processes on it)
dcgmi discovery -l                           # what DCGM sees
dcgmi diag -r 1                              # quick health check (levels 1-4, higher = longer)
dmesg -T | grep -i xid                       # driver-reported GPU errors
```

### ECC and XID errors

- **ECC** corrects single-bit errors and detects double-bit ones. A100/H100 use **row
  remapping**; older GPUs use page retirement. Pending remaps need a GPU reset to take
  effect.
- **XID** messages in the kernel log are the driver's error codes. Some common ones:

| XID | Meaning (roughly) | Usual action |
|---|---|---|
| 13 | Graphics engine exception | Often an application bug; check if it repeats on other nodes |
| 31 | GPU memory page fault | Usually an application bug (illegal address) |
| 43 | GPU stopped processing | Application problem; reset if it persists |
| 48 | Double-bit ECC error | Reset; drain if it repeats |
| 63 / 64 | Row remapping event / failure | 63: reset to apply; 64: drain and RMA |
| 74 | NVLink error | Check links, fabric manager; drain if it repeats |
| 79 | GPU has fallen off the bus | Drain. Hardware, power or PCIe problem |
| 92 | High single-bit ECC rate | Watch; drain if it grows |
| 94 / 95 | Contained / uncontained ECC error | 94: only the affected app dies; 95: reset the GPU |

Check NVIDIA's XID catalog for the full list. The rule of thumb: **application XIDs
follow the job, hardware XIDs follow the GPU**. If the same GPU throws them for different
users, drain it.

## RDMA kernel modules

- **MLNX_OFED / DOCA-OFED** or the distro's `rdma-core`: drivers (`mlx5_core`, `mlx5_ib`),
  `ib_core`, `ib_uverbs`, user-space verbs libraries.
- **`nvidia-peermem`** (older: `nv_peer_mem`) lets the NIC read and write GPU memory
  directly: **GPUDirect RDMA**. Without it, NCCL stages through host memory and
  inter-node bandwidth drops. Newer drivers can use DMA-BUF instead.
- Check:

```bash
lsmod | grep -E 'mlx5|ib_|peermem'
ibstat ; ibv_devinfo                 # port state Active, rate 400 = NDR
ofed_info -s                         # OFED version
```

Fabric details are in [Interconnects](03-interconnects.md).

## Filesystem mounts

A compute node typically mounts:

| Mount | What | Notes |
|---|---|---|
| `/home` | NFS, small quota | Never point heavy I/O here |
| `/scratch` or `/lustre` | Parallel filesystem | Big, fast, often purged |
| `/projects` | Parallel or NAS | Shared datasets |
| `/tmp`, `/local` | Local NVMe | Fastest; wiped per job or per boot |
| `/apps` or CVMFS | Read-only software tree | Lmod modules, Spack builds |

Use `autofs` or systemd `.mount` units with `_netdev`, and make `slurmd` start only after
the parallel filesystem is mounted, or jobs fail at random. See
[Parallel storage](04-parallel-storage.md).

## Users, identity and auth

- **LDAP or Active Directory** holds users and groups. **SSSD** caches them on each node
  so a directory outage does not stop running jobs.
- **UIDs and GIDs must match on every node and the storage**, or file ownership breaks on
  NFS and Lustre.
- **munge** authenticates Slurm daemons to each other. Every node needs the same
  `/etc/munge/munge.key` and clocks within a few minutes of each other. Test with
  `munge -n | ssh node01 unmunge`.
- **pam_slurm_adopt** lets users ssh only to nodes where they have a running job, and
  puts that ssh session into the job's cgroup.

## Time sync

Clock skew breaks munge, Kerberos, log correlation and distributed tracing. In trading
it also breaks timestamps that compliance and research depend on.

- **chrony** (NTP) is fine for millisecond-level agreement. `chronyc tracking`,
  `chronyc sources -v`.
- **PTP** (IEEE 1588, `ptp4l` + `phc2sys` from linuxptp) gets to sub-microsecond on a
  LAN with hardware timestamping NICs and PTP-aware switches. Used where event order
  across machines matters.
- Make sure only one service owns the clock (not chrony and `systemd-timesyncd` both).

## Security basics

- Separate networks: BMC and management are not reachable from user networks.
- Login nodes are the attack surface. Keep them patched, with MFA where possible.
- Compute nodes: no inbound ssh except via `pam_slurm_adopt`; no internet egress unless
  needed (use proxies or mirrors).
- Keep SELinux/AppArmor policies that do not break RDMA and GPU device files, rather
  than disabling them by reflex.
- Containers: Apptainer/Singularity or Enroot+Pyxis run as the user, not as root.
- Patch cadence: rolling, with drained nodes and canaries. See
  [Automation](09-automation-observability.md).
- Audit `sudo` and keep secrets (munge key, Slurm DB password) out of world-readable
  images.

## First 10 minutes on a new node

Run these before you trust a node with jobs or before you start debugging one.

```bash
# Identity and OS
hostnamectl; uname -r; cat /etc/os-release | head -3; uptime

# CPU, memory, NUMA
lscpu | grep -E 'Model name|Socket|NUMA|Thread|MHz'
free -g; numactl --hardware | head -20
cpupower frequency-info | grep -E 'governor|current'
cat /sys/kernel/mm/transparent_hugepage/enabled

# GPUs
nvidia-smi
nvidia-smi topo -m
nvidia-smi -q -d ECC,ROW_REMAPPER | grep -iE 'pending|uncorr|fail' 
systemctl is-active nvidia-persistenced nvidia-fabricmanager
dmesg -T | grep -iE 'xid|nvrm' | tail

# Fabric
ibstat | grep -E 'State|Rate'; lsmod | grep -E 'mlx5_ib|peermem'
ulimit -l          # should be unlimited

# Storage
df -hT | grep -vE 'tmpfs|overlay'; mount | grep -E 'lustre|gpfs|nfs'

# Identity, time, scheduler
id someuser; chronyc tracking | grep -E 'System time|Leap'
systemctl is-active munge slurmd; scontrol show node $(hostname -s) | grep -E 'State|Reason'

# Recent trouble
journalctl -p err -b --no-pager | tail -30
```

Anything odd here (a GPU missing, a port at the wrong rate, pending row remaps, a missing
mount) is cheaper to catch now than after a 512-GPU job hangs on it. The full
troubleshooting flow is in [Troubleshooting](08-troubleshooting.md).

## Check yourself

1. A user's multi-node PyTorch job falls back to TCP sockets instead of InfiniBand. What
   Linux-level settings do you check first?

    ??? note "Answer"
        `ulimit -l` inside the job (memlock must be unlimited, including in the `slurmd`
        unit's `LimitMEMLOCK`), that `mlx5_ib`/`ib_uverbs` are loaded and the port is
        Active (`ibstat`), that the container sees `/dev/infiniband`, and
        `NCCL_DEBUG=INFO` output for which transport NCCL picked. For GPUDirect RDMA,
        also check `nvidia-peermem` is loaded.

2. Why do many HPC sites set THP to `madvise` instead of `always`?

    ??? note "Answer"
        With `always`, the kernel compacts memory in the background (`khugepaged`) and
        on page faults, which causes unpredictable latency spikes. `madvise` gives
        hugepages only to programs that ask for them, so the benefit stays and the
        jitter goes away for everyone else.

3. A two-socket GPU node shows lower NCCL bandwidth on GPUs 4–7 than 0–3. What do you
   suspect?

    ??? note "Answer"
        NUMA and PCIe locality. Check `nvidia-smi topo -m`: GPUs 4–7 may be using a NIC
        on the other socket, or ranks are bound to the wrong socket so staging buffers
        land in remote memory. Also check NIC rate and PCIe link width/speed for those
        slots (`lspci -vv`, `LnkSta`).

4. What does `nvidia-fabricmanager` do, and what happens if it is down on an HGX H100?

    ??? note "Answer"
        It configures the NVSwitch chips and routing between GPUs. If it is not running,
        or its version does not match the driver, CUDA fails to initialize on those GPUs
        or reports them unavailable, and NVLink P2P does not work. Jobs fail at start.

5. You see XID 79 on a node. What do you do?

    ??? note "Answer"
        "GPU has fallen off the bus" is a hardware, power or PCIe issue, not an
        application bug. Drain the node in Slurm with a reason, collect
        `nvidia-bug-report.sh` and BMC logs, try a cold power cycle, run DCGM diag, and
        RMA if it repeats.

6. Why does Slurm need munge, and what breaks it?

    ??? note "Answer"
        munge signs credentials so `slurmctld` and `slurmd` trust each other's messages
        about which user is running what. It breaks when the key differs between nodes,
        the key file has the wrong permissions, or clocks drift too far apart.

7. What is the difference between chrony and PTP, and when would you need PTP?

    ??? note "Answer"
        chrony uses NTP over the network and gets to roughly millisecond (sometimes
        tens of microseconds) agreement. PTP uses hardware timestamps on NICs and
        switches to reach sub-microsecond. You need PTP when ordering of events across
        machines matters at that scale, such as market data capture and trade
        timestamps.

8. How does Slurm stop one job from using another job's GPUs?

    ??? note "Answer"
        `ConstrainDevices=yes` in `cgroup.conf` with the cgroup task plugin. The job's
        cgroup only allows access to the `/dev/nvidia*` device files it was allocated,
        and `CUDA_VISIBLE_DEVICES` is set to match.

9. Stateless vs stateful node images: which would you choose for a 500-node GPU
   cluster, and why?

    ??? note "Answer"
        Usually stateless (or image-based with frequent reimaging): every node boots the
        same image, so drift cannot build up and a bad node is fixed by a reboot. The
        cost is that changes need an image rebuild and a rolling reboot, and the root
        filesystem uses some RAM. Config management is still used for the small
        node-specific bits.
