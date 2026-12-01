# 3. InfiniBand and Ethernet fabrics

This page covers the network between nodes: how InfiniBand works, how RDMA runs over
Ethernet (RoCEv2), how cluster topologies are built for GPU training, how to tune TCP and
low-latency Ethernet, and the tools and fault patterns you meet when operating a fabric.

Maps to the posting: *"Operate and tune high-performance interconnects, including
InfiniBand and Ethernet fabrics, to maximize throughput and minimize latency."*

Links inside a node (NVLink, PCIe, NUMA) are in
[How GPUs talk to each other](../notes/10-multi-gpu-communication.md). How NCCL uses the
fabric is in [Supporting distributed training](02-distributed-training.md).

## InfiniBand architecture

```mermaid
flowchart LR
    subgraph H1[Host A]
        A[App] --> V1[verbs / libibverbs]
        V1 --> HCA1[HCA<br/>ConnectX]
    end
    subgraph H2[Host B]
        HCA2[HCA<br/>ConnectX] --> V2[verbs]
        V2 --> B[App]
    end
    HCA1 --- L1[Leaf switch] --- S[Spine switch] --- L2[Leaf switch] --- HCA2
    SM[Subnet Manager<br/>OpenSM / UFM] -.configures.-> L1 & S & L2
```

| Piece | What it is |
|---|---|
| **HCA** (host channel adapter) | the NIC, e.g. NVIDIA ConnectX-7. Does transport in hardware. |
| **Switch** | forwards packets by destination LID using tables the SM programs |
| **Subnet Manager (SM)** | discovers the fabric, assigns LIDs, computes routes, programs switches. One master, others standby. **OpenSM** (open source) or **UFM** (NVIDIA's managed SM plus monitoring). |
| **GUID** | 64-bit hardware id of a node, port or switch (like a MAC address) |
| **LID** | 16-bit local address the SM assigns to each port; switches route on it |
| **GID** | 128-bit global id (IPv6-shaped); needed for routing between subnets and for RoCE |
| **Partition / PKey** | fabric-level isolation (like a VLAN); ports only talk within shared partitions |
| **Virtual lanes (VLs)** | separate buffers per link; with service levels (SLs) they separate traffic classes and avoid deadlock |

**Lossless by design.** IB uses **credit-based flow control**: a sender transmits only
when the receiver has advertised buffer space. Packets are not dropped because of
congestion; instead, congestion backs up hop by hop. That is what lets the transport be
simple and fast, and why one congested path can spread ("congestion tree").

If the SM is down, the existing routes keep working, but nothing new (a rebooted node, a
replaced cable) comes up. Ports stay in `INIT` instead of `ACTIVE`.

### Speeds

| Generation | Per 4x port | Per lane | Typical use |
|---|---|---|---|
| EDR | 100 Gb/s | 25 Gb/s | older clusters |
| HDR | 200 Gb/s | 50 Gb/s | A100 era (HDR100 splits a port into 2 × 100) |
| NDR | 400 Gb/s | 100 Gb/s | H100 era (ConnectX-7) |
| XDR | 800 Gb/s | 200 Gb/s | Blackwell era (ConnectX-8) |

Divide by 8 for bytes: NDR is ~50 GB/s per direction. GPU nodes usually have **one NIC
per GPU** (8 × 400 Gb/s = 3.2 Tb/s per H100 node), plus a separate NIC for storage and
management.

## Topologies

### Fat-tree (folded Clos)

Leaf switches connect to hosts; every leaf connects to every spine. A **non-blocking**
fat-tree has as many uplinks from each leaf as downlinks, so any half of the hosts can talk
to the other half at full rate.

- **Oversubscription** = downlink bandwidth / uplink bandwidth at a leaf. 1:1 is
  non-blocking; 2:1 halves the bandwidth when all hosts send across the spine at once.
  Cheaper, fine for many HPC/storage workloads, bad for all-to-all and large all-reduce.
- Large clusters add a third tier (leaf-spine-core).
- Size with switch radix: a 64-port NDR switch in a two-tier non-blocking tree supports
  up to 64 × 32 = 2,048 ports.

### Rail-optimized (GPU clusters)

In an 8-GPU node, GPU *i* uses NIC *i*. In a **rail-optimized** design, NIC *i* of every
node connects to the same leaf switch ("rail *i*").

```mermaid
flowchart TB
    subgraph R0[Rail 0 leaf]
    end
    subgraph R1[Rail 1 leaf]
    end
    subgraph R7[Rail 7 leaf]
    end
    N0G0[Node0 GPU0/NIC0] --- R0
    N1G0[Node1 GPU0/NIC0] --- R0
    N0G1[Node0 GPU1/NIC1] --- R1
    N1G1[Node1 GPU1/NIC1] --- R1
    N0G7[Node0 GPU7/NIC7] --- R7
    N1G7[Node1 GPU7/NIC7] --- R7
    R0 & R1 & R7 --- SP[Spine layer]
```

- Same-rail traffic (GPU 0 on node A ↔ GPU 0 on node B) takes **one switch hop**.
- NCCL builds rings and trees per rail, and moves data between rails over NVLink inside
  the node. That is why `NCCL_CROSS_NIC=0` suits these fabrics.
- Cross-rail traffic still works through the spines.

### Dragonfly

Groups of switches are fully connected inside a group, and groups are connected to each
other by global links. Fewer long cables and switches at very large scale (used in some
supercomputers, e.g. HPE Slingshot). Needs adaptive routing to avoid hot global links.

### Adaptive routing

Static routing picks one path per destination, so two big flows can collide on one link
while others idle. **Adaptive routing** lets switches choose among equal-cost paths per
packet based on queue depth. Packets may arrive out of order, so the HCA and transport
must tolerate it (ConnectX-7 and later do). Enable it in the SM/UFM and the NCCL/HCA
settings together.

### SHARP: reductions in the switch

**SHARP** (Scalable Hierarchical Aggregation and Reduction Protocol) does reductions in
IB switches. Each node sends its data once up the tree; the switches sum and send the
result back. For all-reduce this roughly halves the bytes each node sends compared with a
ring, and the latency becomes a few switch hops. NCCL uses it through the CollNet
algorithm and the SHARP plugin. Needs SHARP-capable switches (Quantum-2) and the
aggregation manager running.

## RDMA basics

**RDMA** lets one host read or write another host's memory without the remote CPU or OS
touching the data path.

- **Kernel bypass.** The app posts work requests to queues mapped into user space; the
  HCA processes them. No syscalls on the fast path.
- **Zero-copy.** The HCA DMAs straight from the source buffer to the destination buffer.
- **Memory registration.** Buffers are registered (`ibv_reg_mr`): pages are pinned and
  the HCA gets the address translation and a key (lkey/rkey). Registration is slow, so
  libraries cache registrations. GPUDirect RDMA registers GPU memory the same way.
- **Queue pairs (QPs).** A send queue plus a receive queue. Completions arrive on a
  completion queue (CQ).

| Transport | Reliable? | Connected? | Notes |
|---|---|---|---|
| **RC** (reliable connected) | yes | one QP per peer | supports RDMA read/write and atomics; most common; QP count grows with peers |
| **UD** (unreliable datagram) | no | one QP talks to many | MTU-sized messages only; used for discovery and some MPI paths |
| **DC** (dynamically connected, NVIDIA) | yes | shared | RC semantics with fewer QPs at scale |

| Verb | What |
|---|---|
| SEND / RECV | two-sided: receiver must post a buffer |
| RDMA WRITE | one-sided: write into remote memory |
| RDMA READ | one-sided: read remote memory |
| ATOMIC | fetch-add, compare-swap on remote memory |

## Ethernet for HPC and AI

### RoCEv2

RoCEv2 carries the IB transport inside **UDP/IP (destination port 4791)**, so it is
routable over ordinary Ethernet switches. The same verbs API and NCCL code run on it.

RoCE's transport assumes the network rarely drops packets, which Ethernet does not
guarantee. You build a near-lossless network with:

- **PFC** (priority flow control, 802.1Qbb): per-priority pause frames. When a queue fills,
  the switch tells the upstream port to pause that priority. Prevents drops; risks
  head-of-line blocking, PFC storms and deadlocks.
- **ECN** (explicit congestion notification): switches mark packets when queues grow
  instead of dropping them.
- **DCQCN**: the congestion control that reacts to ECN marks. The receiver sends
  congestion notification packets (CNPs) and the sender cuts its rate.
- **DSCP / traffic classes**: map RDMA traffic to its own priority with PFC on, CNPs to a
  high priority, everything else to lossy queues. Every switch and every NIC must agree.
- **GID index**: each RoCE port has several GIDs (RoCEv1, RoCEv2, IPv4, IPv6). Pick the
  RoCEv2 IPv4 one (`show_gids`, often index 3) and set `NCCL_IB_GID_INDEX`.

Newer approaches reduce PFC dependence: NVIDIA Spectrum-X (adaptive routing plus
congestion control co-designed between switch and SuperNIC), and the Ultra Ethernet
Consortium's transport.

### AWS EFA and SRD (contrast)

AWS's **Elastic Fabric Adapter** uses **SRD** (Scalable Reliable Datagram), not IB or RoCE.

- SRD sprays packets of one flow over many paths, retransmits lost packets quickly in
  the NIC, and delivers **out of order**; the library (libfabric) reorders where needed.
- No PFC, no lossless requirement; tolerates drops and congestion by design.
- Applications use **libfabric**, and NCCL uses it through the **aws-ofi-nccl** plugin.
- Per-message latency is higher than IB, bandwidth at large sizes is close. See
  [Inside AWS GPU instances](../notes/11-aws-gpu-instances.md).

### TCP tuning for 100G and above

Storage traffic, data movement and NCCL's socket fallback still use TCP.

```bash
# Larger socket buffers (bytes): min, default, max
sysctl -w net.core.rmem_max=268435456 net.core.wmem_max=268435456
sysctl -w net.ipv4.tcp_rmem="4096 87380 268435456"
sysctl -w net.ipv4.tcp_wmem="4096 65536 268435456"

# Jumbo frames: every hop must agree
ip link set dev ens1f0 mtu 9000

# Congestion control
sysctl -w net.ipv4.tcp_congestion_control=bbr   # or cubic (default)

# NIC queues and offloads
ethtool -l ens1f0                   # number of queues (RSS channels)
ethtool -L ens1f0 combined 32
ethtool -k ens1f0 | grep -E 'tso|gro|lro'
ethtool -G ens1f0 rx 8192 tx 8192   # ring sizes
```

- **Bandwidth-delay product** sets the buffer you need: 100 Gb/s × 1 ms RTT = 12.5 MB.
- **MTU 9000** cuts per-packet CPU cost. A single device with a smaller MTU on the path
  causes drops or fragmentation; test with `ping -M do -s 8972 <host>`.
- **BBR** models bandwidth and RTT instead of reacting to loss; it often does better on
  long or lossy paths (WAN replication). **CUBIC** is fine inside a data centre.
- **RSS** spreads flows over NIC queues and cores. One TCP flow is still limited to one
  core; use several parallel streams to fill 100G+ (`iperf3 -P 8`, parallel `rsync`/`fpsync`).
- Pin NIC interrupts to cores on the **NIC's NUMA node** (`irqbalance` off or tuned,
  `set_irq_affinity` scripts).

### Low-latency Ethernet (trading context)

Trading systems care about microseconds and jitter more than bandwidth.

| Technique | What it does |
|---|---|
| **Kernel bypass**: DPDK | user-space poll-mode driver; app owns the NIC queues |
| **OpenOnload / ef_vi** (AMD Solarflare) | Onload accelerates normal sockets transparently; ef_vi is a raw low-level API |
| **VMA / XLIO** (NVIDIA) | socket acceleration over ConnectX |
| Busy polling | spin on the queue instead of sleeping on interrupts |
| CPU isolation | `isolcpus`, `nohz_full`, `rcu_nocbs`; no other work on trading cores |
| BIOS/power | disable C-states and deep power saving; fixed frequency |
| **PTP** (IEEE 1588) | sub-microsecond clock sync with hardware timestamps (`ptp4l`, `phc2sys`); needed for timestamped market data and regulation |

The same ideas (polling, pinning, NUMA locality, avoiding the kernel) appear in RDMA
and GPU work.

## Tools

### InfiniBand state and topology

```bash
ibstat                         # per-port: State Active, Physical state LinkUp, Rate 400
ibstatus                       # shorter summary
ibv_devinfo -v                 # verbs view: ports, MTU, GID table, link layer (IB/Ethernet)
ibv_devices                    # list RDMA devices
iblinkinfo                     # every link in the fabric with width and speed
ibnetdiscover > fabric.topo    # full topology dump
sminfo                         # which SM is master
show_gids                      # RoCE GID table (Mellanox OFED script)
```

### Errors and counters

```bash
perfquery -x <lid> <port>      # extended port counters
ibqueryerrors                  # ports with non-zero error counters across the fabric
ibdiagnet                      # full fabric check: links, errors, routing, speeds
mlxlink -d mlx5_0 -m           # link details: speed, FEC, BER, eye, cable info
mlxlink -d mlx5_0 -c           # counters including symbol errors and effective BER
ethtool -S ens1f0 | grep -Ei 'discard|drop|pause|err'
mlnx_qos -i ens1f0             # PFC and trust (pcp/dscp) settings on a ConnectX port
```

Counters worth knowing: `SymbolErrorCounter`, `LinkErrorRecoveryCounter`,
`LinkDownedCounter`, `PortRcvErrors`, `PortXmitDiscards`, `PortXmitWait` (time spent
waiting for credits: a congestion signal).

### Bandwidth and latency (perftest)

```bash
# Server side
ib_write_bw -d mlx5_0 --report_gbits
# Client side
ib_write_bw -d mlx5_0 --report_gbits <server>

ib_read_lat  -d mlx5_0 <server>              # latency
ib_send_bw   -d mlx5_0 -a <server>            # all message sizes

# GPU memory as source/destination (GPUDirect RDMA), perftest built with CUDA
ib_write_bw -d mlx5_0 --use_cuda=0 --report_gbits <server>

# RoCE: add -x <gid_index>
ib_write_bw -d mlx5_0 -x 3 --report_gbits <server>
```

Expect close to line rate at large messages (~390 Gb/s on a healthy NDR port) and
latency of about 1–2 µs for small IB messages. With `--use_cuda`, a big drop versus host
memory means GDR is off or the NIC is far from the GPU on PCIe.

## Common faults

| Fault | Symptom | Check | Fix |
|---|---|---|---|
| Link down | port `Down`/`Polling`, NCCL fails to connect | `ibstat`, `iblinkinfo` | reseat or replace cable/transceiver, check switch port |
| Port stuck in INIT | link up, no traffic | `ibstat` State: Initializing; `sminfo` | SM not running or not reaching this port; restart/fail over SM |
| Degraded width or speed | node 2–4× slower in nccl-tests | `iblinkinfo` shows 1x or HDR on an NDR fabric; `mlxlink` | bad cable or transceiver; replace; check FEC settings |
| Symbol errors / high BER | slow, retransmits, intermittent errors | `perfquery`, `mlxlink -c` effective BER | dirty or damaged fibre, bad transceiver; clean or replace |
| Port flapping | job failures at random times | `LinkDownedCounter` rising; switch logs | replace cable; check power and thermals on the switch |
| Congestion / PFC storm | whole fabric slow, pause counters climb | `PortXmitWait`, `ethtool -S` pause counters, switch PFC stats | fix the stuck/slow receiver; tune ECN/DCQCN; enable PFC watchdog |
| Wrong GID index (RoCE) | NCCL hangs or fails at connect, perftest without `-x` fails | `show_gids`, `ibv_devinfo -v` | set `NCCL_IB_GID_INDEX` to the RoCEv2 IPv4 entry |
| MTU mismatch | drops of large packets, small tests pass, big ones fail | `ip link`, `ibv_devinfo` active_mtu, `ping -M do -s 8972` | set the same MTU on hosts and every switch port |
| PKey mismatch | two nodes cannot see each other | `cat /sys/class/infiniband/*/ports/1/pkeys/*` | add both to the same partition in the SM |
| GDR not used | inter-node bandwidth ~half of expected, high CPU | NCCL log lacks `GDRDMA`; `lsmod \| grep peermem` | load `nvidia-peermem`, check `NCCL_NET_GDR_LEVEL`, ACS settings |

Good practice: run `ibdiagnet` and `ibqueryerrors` on a schedule, export counters to
monitoring ([Automation and observability](09-automation-observability.md)), and gate
nodes into the scheduler only after a short perftest and nccl-tests pass.

## Check yourself

1. Why is InfiniBand lossless, and what is the downside?

    ??? note "Answer"
        It uses credit-based link-level flow control: a sender only transmits when the
        receiver has buffer space, so congestion never causes drops. The downside is that
        congestion backs up hop by hop and can spread to unrelated flows (congestion trees);
        adaptive routing and congestion control limit this.

2. What does the subnet manager do, and what happens if it dies?

    ??? note "Answer"
        It discovers the fabric, assigns LIDs, computes routing tables and programs the
        switches. If the master dies with no standby, existing routes keep working, but new or
        changed ports cannot become ACTIVE and topology changes are not handled.

3. What is a rail-optimized topology and why do GPU clusters use it?

    ??? note "Answer"
        NIC *i* of every node connects to the same leaf switch (rail *i*). Traffic between the
        same GPU index on different nodes is one switch hop. NCCL runs a ring per rail and
        moves data between rails over NVLink inside the node, so most inter-node traffic never
        reaches the spine.

4. What does RoCEv2 need from the network that InfiniBand provides natively?

    ??? note "Answer"
        Near-lossless delivery: PFC on the RDMA priority, ECN marking with DCQCN congestion
        control, consistent DSCP/priority mapping on every NIC and switch, and matching MTU.
        Hosts must also use the right GID index.

5. How is AWS EFA different from RoCE?

    ??? note "Answer"
        EFA uses SRD: multipath packet spraying, fast NIC-level retransmission, out-of-order
        delivery, and no need for PFC/lossless Ethernet. Applications use libfabric; NCCL uses
        the aws-ofi-nccl plugin.

6. One node out of 64 is 3× slower in nccl-tests. How do you find the cause?

    ??? note "Answer"
        Run perftest (ib_write_bw, with and without `--use_cuda`) from that node to a good
        node on each rail. Check `ibstat`/`iblinkinfo` for degraded width or speed, `mlxlink`
        and `perfquery` for symbol errors, the NCCL log for GDRDMA, and `nvidia-smi topo -m`
        for GPU-NIC affinity. Replace the bad cable/transceiver or fix the driver setting.

7. What is SHARP and when does it help?

    ??? note "Answer"
        In-network reduction in IB switches. Nodes send data once up the switch tree and
        receive the reduced result, roughly halving all-reduce traffic per node and cutting
        latency. It helps large all-reduces across many nodes; NCCL uses it via CollNet.

8. You need to move data at 100 Gb/s over TCP between two sites. What do you tune?

    ??? note "Answer"
        Socket buffers sized to the bandwidth-delay product, MTU 9000 end to end if possible,
        BBR congestion control for the WAN, several parallel streams (one flow is limited to
        one core), RSS queues and IRQ affinity on the NIC's NUMA node.

9. What is the difference between RC and UD queue pairs?

    ??? note "Answer"
        RC is reliable and connected: one QP per peer, supports RDMA read/write and atomics,
        and the HCA handles retransmission. UD is unreliable and connectionless: one QP can
        talk to many peers, messages limited to the MTU. RC's QP count grows with the number of
        peers, which is why DC and UD-based schemes exist for very large jobs.

10. Which kernel-bypass options exist for low-latency Ethernet, and why do they help?

    ??? note "Answer"
        DPDK (user-space poll-mode drivers), OpenOnload/ef_vi on Solarflare NICs, and VMA/XLIO
        on NVIDIA NICs. They avoid syscalls, interrupts and kernel copies, and with busy
        polling, isolated cores and PTP timestamps they cut latency and jitter to the low
        microseconds.
