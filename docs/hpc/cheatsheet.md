# HPC cheat sheet

Commands and numbers from the [HPC infrastructure](index.md) pages, on one page. Run the
read-only commands freely; the ones that change state (drain, reset, setstripe) are marked.

## Node: first look

```bash
uname -r; cat /etc/os-release | head -2       # kernel, distro
lscpu | grep -E 'Model name|Socket|NUMA|Thread' # CPU layout
numactl -H                                     # NUMA nodes, memory per node, distances
lstopo-no-graphics --no-io | head -40          # hwloc topology
free -g; cat /proc/meminfo | grep -i huge      # memory and hugepages
cat /sys/kernel/mm/transparent_hugepage/enabled
cpupower frequency-info | grep governor        # want 'performance' on compute nodes
ulimit -l                                      # memlock: must be unlimited for RDMA
dmesg -T --level=err,warn | tail -50           # recent kernel trouble
systemctl --failed
chronyc tracking                               # time offset
```

## GPU

```bash
nvidia-smi                                     # overview
nvidia-smi topo -m                             # GPU/NIC/CPU affinity matrix (NV#, PIX, PXB, PHB, SYS)
nvidia-smi -q -d ECC,RETIRED_PAGES,ROW_REMAPPER
nvidia-smi -q -d PERFORMANCE                   # clock throttle reasons
nvidia-smi --query-gpu=index,pci.bus_id,temperature.gpu,power.draw,utilization.gpu,memory.used,ecc.errors.uncorrected.volatile.total --format=csv
nvidia-smi nvlink -s                           # NVLink status per link
dcgmi discovery -l
dcgmi diag -r 1                                # quick (seconds); -r 3 long (~minutes, drain first)
journalctl -k | grep -i xid                    # XID errors
systemctl status nvidia-persistenced nvidia-fabricmanager
```

| XID | Usually means |
|---|---|
| 13 | Graphics engine exception: often an application bug (bad address) |
| 31 | GPU memory page fault: usually application bug |
| 43 | GPU stopped processing: often follows an app fault |
| 48 | Double-bit ECC error |
| 63 / 64 | Row remapping pending / failed |
| 74 | NVLink error |
| 79 | GPU fell off the bus: hardware, PCIe, power, thermal |
| 94 / 95 | Contained / uncontained ECC error |

## InfiniBand / RDMA

```bash
ibstat                                         # State: Active, Physical state: LinkUp, Rate: 400
ibv_devinfo -v | grep -E 'hca_id|state|active_mtu|link_layer'
iblinkinfo | grep -v '4X *NDR\|Active' | head  # look for degraded width/speed
ibnetdiscover > fabric.txt                     # topology dump
perfquery -x                                   # port counters (extended)
ibqueryerrors                                  # fabric-wide error counters
ibdiagnet                                      # full fabric check (from a management node)
mlxlink -d mlx5_0 -m                           # cable/eye info, BER
# perftest: server first, then client
ib_write_bw -d mlx5_0 --report_gbits            # server
ib_write_bw -d mlx5_0 --report_gbits <server>   # client
ib_write_lat -d mlx5_0 <server>
ib_write_bw -d mlx5_0 --use_cuda=0 <server>     # GPUDirect RDMA path
```

## RoCE / Ethernet

```bash
ethtool eth0                                   # speed, link
ethtool -S eth0 | grep -Ei 'discard|drop|pause|pfc|ecn|err' | grep -v ': 0'
ip -s link show eth0
mlnx_qos -i eth0                               # PFC priorities, trust mode
show_gids                                      # RoCE GID table; pick the RoCEv2 index
ss -tin dst <host>                             # per-connection cwnd, rtt, retrans
sysctl net.ipv4.tcp_congestion_control net.core.rmem_max net.core.wmem_max
```

## NCCL / PyTorch

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH torchrun ...   # which transport, which NIC
NCCL_TOPO_DUMP_FILE=/tmp/topo.xml                               # what NCCL thinks the box looks like
./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1                    # one process per GPU under srun/mpirun
TORCH_DISTRIBUTED_DEBUG=DETAIL
TORCH_NCCL_TRACE_BUFFER_SIZE=2000                              # flight recorder for hangs
py-spy dump --pid <pid>                                         # where is each rank stuck
```

| Variable | Use |
|---|---|
| `NCCL_SOCKET_IFNAME` | Interface for bootstrap / socket transport |
| `NCCL_IB_HCA` | Which HCAs NCCL may use (`mlx5_0,mlx5_1,...`) |
| `NCCL_IB_GID_INDEX` | RoCE: GID index for RoCEv2 (often 3) |
| `NCCL_NET_GDR_LEVEL` | How far apart GPU and NIC may be and still use GPUDirect RDMA |
| `NCCL_ALGO` / `NCCL_PROTO` | Force Ring/Tree/NVLS, LL/LL128/Simple. Debug only |
| `NCCL_P2P_DISABLE` / `NCCL_IB_DISABLE` | Bisect a problem to NVLink/P2P or the network |

**busbw** = algbw × 2(n−1)/n for all-reduce. Compare it with the slowest link on the path. See
[`busbw.py`](src/busbw.py).

## Slurm

```bash
sinfo -Nel; sinfo -R                           # nodes; drained nodes and reasons
squeue -u $USER -o '%i %j %T %r %M %D %R'      # %r = pending reason
scontrol show job <id>; scontrol show node <n>
sprio -l; sshare -la                           # priority factors; fair-share tree
sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,AllocTRES%40,NodeList
seff <id>                                      # CPU / memory efficiency
sreport cluster utilization start=now-7days
scontrol update nodename=<n> state=drain reason="xid79"   # CHANGES STATE
scontrol update nodename=<n> state=resume                  # CHANGES STATE
scontrol reboot ASAP nextstate=resume reason="fw" <n>      # CHANGES STATE
```

| Pending reason | Means |
|---|---|
| `Priority` | Others are ahead of you |
| `Resources` | You are next, waiting for nodes to free up |
| `QOSMaxGRESPerUser` / `AssocGrpGRES` | You or your account hit a GPU limit |
| `ReqNodeNotAvail` | Requested nodes are down, drained or reserved |
| `Dependency` | Waiting for another job |

## Storage

```bash
df -h; df -i                                   # space and inodes
lfs df -h                                      # Lustre: per-OST fill
lfs getstripe <file>
lfs setstripe -c 8 -S 4M <dir>                 # CHANGES LAYOUT of new files in <dir>
lfs quota -u $USER /lustre
lctl get_param llite.*.stats                   # client op counts
nfsstat -c; mount | grep nfs                   # NFS client view, mount options (nconnect, rsize)
iostat -xz 1                                   # local disks: util, await
strace -c -f -p <pid>                          # which syscalls a slow job is making
fio --name=r --rw=read --bs=1M --size=10G --numjobs=8 --direct=1 --group_reporting --directory=/scratch
mpirun -np 64 ior -w -r -t 4m -b 16g -F -o /lustre/ior/test
mpirun -np 64 mdtest -n 10000 -d /lustre/mdtest -u
```

## Data movement

```bash
rsync -aHAX --info=progress2 src/ dst/         # single stream: fine on a LAN
fpsync -n 16 -f 2000 src/ dst/                 # parallel rsync
mpirun -np 64 dcp src dst                      # mpiFileUtils parallel copy on a parallel FS
s5cmd --numworkers 256 cp 's3://bucket/prefix/*' /scratch/
xxhsum -H3 file                                # fast checksum
```

Bandwidth-delay product: bytes in flight = bandwidth × RTT. 10 Gb/s × 80 ms = 100 MB. A
TCP window smaller than that caps throughput at window / RTT.

## Formulas

| What | Formula |
|---|---|
| All-reduce busbw | algbw × 2(n−1)/n |
| Ring all-reduce time | 2(n−1)·α + 2(n−1)/n · S/β |
| Classic fair-share factor | 2^(−U/S) |
| Usage decay | usage × 0.5^(age / half-life) |
| Optimal checkpoint interval (Young/Daly) | √(2 · C · MTBF) |
| Cluster MTBF from node MTBF | node MTBF / number of nodes |
| Max TCP throughput | window / RTT |
| Little's law (I/O) | outstanding requests = throughput × latency |
| Training step data rate | samples/s × bytes per sample |
