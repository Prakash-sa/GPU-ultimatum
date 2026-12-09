# 9. Multi-GPU part 1: inside a DGX H100

Follows lesson 9 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/9.%20Multi%20GPU.pdf).

Up to now the course has been about one SM and one GPU. This page looks at the box those
GPUs live in, and at the lowest-level CUDA tools for moving data between them. It is
written from the Hopper angle and links to the general pages rather than repeating them:

- [Multi-GPU and NCCL](../notes/05-multi-gpu.md): P2P, collectives, CUDA-aware MPI basics;
- [How GPUs talk to each other](../notes/10-multi-gpu-communication.md): every link type and its bandwidth, NUMA, transports;
- [Inside AWS GPU instances](../notes/11-aws-gpu-instances.md): p5 (8× H100) wiring;
- [InfiniBand and Ethernet fabrics](../hpc/03-interconnects.md): the network between nodes.

## Why scale out at all

Two reasons, and they are different:

| Reason | What runs out on one GPU | Example |
|---|---|---|
| **More throughput** | FLOPs: the job would take months on one GPU | Pre-training on trillions of tokens |
| **More memory** | 80 GB of HBM3 is not enough for weights + optimizer state + activations | A 70B-parameter model in BF16 is 140 GB of weights alone |

Throughput scaling only pays if communication is hidden behind compute. Memory scaling
forces you to split the model itself (tensor, pipeline, expert, FSDP sharding), and then
communication sits on the critical path. Part 2 maps each split to the collective it
needs.

## A DGX H100 node is a small distributed system

The diagram is simplified: it shows which parts connect to which, not the exact number
and placement of PCIe switches on the board.

```mermaid
flowchart TB
    subgraph CPU["Host"]
        C0["Xeon 8480C<br/>socket 0"] <-->|UPI| C1["Xeon 8480C<br/>socket 1"]
    end
    subgraph PCIe["PCIe Gen5 switches"]
        P0["switch"]:::sw
        P1["switch"]:::sw
    end
    C0 --- P0
    C1 --- P1
    P0 --- G0["GPU 0-3<br/>H100 SXM"]
    P0 --- N0["CX-7 NICs 0-3<br/>400 Gb/s each"]
    P1 --- G1["GPU 4-7<br/>H100 SXM"]
    P1 --- N1["CX-7 NICs 4-7<br/>400 Gb/s each"]
    G0 <-->|"NVLink 4<br/>18 links/GPU"| NVS["4 × NVSwitch (3rd gen)"]
    G1 <--> NVS
    N0 --> F["compute fabric<br/>(InfiniBand rails)"]
    N1 --> F
    classDef sw fill:#eee,stroke:#999;
```

| Part | DGX H100 |
|---|---|
| GPUs | 8 × H100 SXM5, 80 GB HBM3 each (640 GB total) |
| GPU-to-GPU | 18 NVLink 4 links per GPU, 900 GB/s per GPU (both directions), through 4 third-generation NVSwitch chips |
| Compute network | 8 × single-port ConnectX-7, 400 Gb/s each (one NIC per GPU), exposed through OSFP ports |
| Storage / in-band network | 2 additional dual-port ConnectX-7 adapters |
| CPUs | 2 × Intel Xeon Platinum 8480C (56 cores each) |
| Host link | PCIe Gen5 switches connect each GPU and its NIC to a CPU socket |

Read it as three networks with very different speeds:

| Path | Rough bandwidth per GPU, each way | Used for |
|---|---|---|
| HBM3 inside the GPU | ~3.35 TB/s | Kernels |
| NVLink through NVSwitch | 450 GB/s | Tensor parallel, intra-node all-reduce |
| ConnectX-7 to the fabric | 50 GB/s (400 Gb/s) | Data parallel / pipeline across nodes |
| PCIe Gen5 x16 to the host | ~64 GB/s theoretical | Data loading, checkpoints, host staging |

The ~10× step from NVLink to the network is the single most important number for
deciding what runs inside a node and what crosses it.

## Inside the node: NVLink and NVSwitch

- **NVLink 4.** Each H100 has 18 links. On a DGX every link goes to an NVSwitch, so any GPU
  reaches any other GPU at full NVLink bandwidth in one hop. There is no "near" or "far"
  GPU inside the box, unlike PCIe-only servers where pairs under different switches or
  sockets are slower.
- **NVSwitch (third gen).** Besides switching, it can do arithmetic: **NVLink SHARP
  (NVLS)** performs the reduction inside the switch. For an all-reduce, each GPU sends its
  data once and receives the reduced result once, instead of the ring's ~2(n−1)/n round
  trips through other GPUs. NCCL uses it automatically (`NVLS` algorithm) when the
  fabric manager has set it up; it also frees SMs that a ring would spend on reductions.
- **Fabric manager.** On NVSwitch systems the `nvidia-fabricmanager` service must be
  running and match the driver version, or multi-GPU jobs fail to initialise. See
  [Linux for HPC nodes](../hpc/01-linux-for-hpc.md).

Check the topology NCCL will see:

```bash
nvidia-smi topo -m        # NV18 between every GPU pair = full NVSwitch connectivity
nvidia-smi nvlink -s      # per-link status and speed
```

## Outside the node: ConnectX-7 and rails

Each GPU has its own 400 Gb/s NIC on the same PCIe switch. That gives two things:

1. **GPUDirect RDMA** without crossing the CPU: the NIC reads and writes GPU memory
   directly through the PCIe switch.
2. **Rails.** In a DGX SuperPOD, NIC *i* of every node plugs into the same leaf
   switch group ("rail *i*"). GPU 3 on node A reaches GPU 3 on node B through one leaf
   hop. NCCL builds its rings and trees so that most inter-node traffic stays on a rail,
   and NVLink handles the cross-rail part inside each node.

Scaling holds only if the whole chain is healthy: every NIC at full speed, correct
NUMA/PCIe affinity, the fabric non-blocking (or oversubscribed in a known way). The
details are in [InfiniBand and Ethernet fabrics](../hpc/03-interconnects.md); the
diagnosis steps are in [Troubleshooting](../hpc/08-troubleshooting.md).

## CUDA P2P and UVA: the basic direct path

With **Unified Virtual Addressing** (UVA, always on for 64-bit), every device allocation and
pinned host allocation has a unique address in one virtual address space. The runtime
can tell from a pointer which device owns it, and a kernel on one GPU can dereference
a pointer to another GPU's memory once peer access is enabled.

### Enable peer access

```cpp
int n; cudaGetDeviceCount(&n);
for (int i = 0; i < n; ++i) {
    cudaSetDevice(i);
    for (int j = 0; j < n; ++j) {
        if (i == j) continue;
        int ok = 0;
        cudaDeviceCanAccessPeer(&ok, i, j);     // NVLink or a P2P-capable PCIe path?
        if (ok) cudaDeviceEnablePeerAccess(j, 0); // one direction: i may access j
    }
}
```

Peer access is one-directional and per context: enable `i → j` and `j → i` separately.
Calling it twice returns `cudaErrorPeerAccessAlreadyEnabled`, which is safe to clear.

### Copy between GPUs

```cpp
// DMA copy engines move the bytes over NVLink; no SM time is used.
cudaMemcpyPeerAsync(dst, dstDev, src, srcDev, bytes, stream);
```

Without peer access the same call still works, but it stages through host memory.

### Load directly from a peer in a kernel

```cpp
__global__ void add_from_peer(float* local, const float* __restrict__ peer, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) local[i] += peer[i];   // peer points into another GPU's HBM
}
// launched on device 0, with peer allocated on device 1 and 0 -> 1 access enabled
```

Each load crosses NVLink, so latency is much higher than local HBM. This works well for
streaming, coalesced access where enough loads are in flight; it is a poor fit for
random, latency-bound access. Stores to a peer are usually cheaper than loads because
the SM does not wait for them.

### Share memory between processes: IPC handles

Frameworks run one process per GPU, so P2P needs a way to hand a pointer across
processes:

```cpp
// process A (owns the buffer)
cudaIpcMemHandle_t h;
cudaIpcGetMemHandle(&h, d_buf);          // send h to process B (socket, file, shm)

// process B
void* peer_ptr;
cudaIpcOpenMemHandle(&peer_ptr, h, cudaIpcMemLazyEnablePeerAccess);
// ... use peer_ptr in kernels or copies ...
cudaIpcCloseMemHandle(peer_ptr);
```

For events, `cudaIpcGetEventHandle` / `cudaIpcOpenEventHandle` let one process wait on
work recorded in another. NCCL uses this mechanism (and the newer cuMem / fabric
handles) for its intra-node P2P transport.

### Why P2P is not the whole answer

P2P gives you a pipe between two GPUs. A training step needs all eight (or eight
thousand) GPUs to combine data in a pattern, overlapped with compute, routed over
NVLink inside the node and the right NIC outside it, with the switch doing reductions
where it can. That is what a collective library does, which is the subject of
[part 2](10-multi-gpu-part-2.md).

## Practical guidance

- Check `nvidia-smi topo -m` before trusting any multi-GPU number. `NV18` everywhere is
  a DGX/HGX; `PIX`/`PXB`/`SYS` means PCIe paths and much less bandwidth.
- Keep tensor parallelism inside the NVLink domain (8 GPUs on a DGX H100).
- Pin each rank's CPU threads and host buffers to the socket its GPU and NIC hang off.
- Prefer NCCL collectives over hand-written P2P for anything involving more than two
  GPUs; use raw P2P for custom kernels that fuse communication with compute.
- Measure: `p2pBandwidthLatencyTest` (CUDA samples) for pairs, `nccl-tests` for
  collectives. Compare against the table above.

## Check yourself

1. Why does a DGX H100 put eight NICs in the node instead of two faster ones?

    ??? note "Answer"
        One NIC per GPU, on the same PCIe switch, gives every GPU its own path to the
        fabric with GPUDirect RDMA and no traffic crossing the CPU or another GPU's
        PCIe link. It also enables rail-optimized topologies, where GPU *i* of each node
        talks to GPU *i* of other nodes through one leaf switch.

2. What does NVLink SHARP change for an all-reduce?

    ??? note "Answer"
        The NVSwitch performs the reduction. Each GPU sends its buffer once and gets
        the result back once, instead of forwarding partial sums around a ring. That
        cuts the data each GPU moves roughly in half and frees the SMs a ring would use
        for reduction kernels.

3. What does UVA give you, and what does peer access add?

    ??? note "Answer"
        UVA puts all device and pinned host allocations in one virtual address space,
        so a pointer identifies its owner and `cudaMemcpyDefault` works. Peer access
        (`cudaDeviceEnablePeerAccess`) maps another GPU's memory into this GPU's page
        tables so kernels can load and store to it directly, and copies go GPU-to-GPU
        instead of through host memory.

4. A kernel on GPU 0 reads a peer buffer on GPU 1 with random indices and is slow. Why?

    ??? note "Answer"
        Each remote load has NVLink latency, much higher than local HBM, and random
        access issues small transactions with little parallelism to hide it. Copy the
        data to local memory first (bulk DMA), or restructure so remote access is
        coalesced and streaming.

5. How do two processes on the same node share a GPU buffer?

    ??? note "Answer"
        The owner calls `cudaIpcGetMemHandle` and sends the handle (plain bytes) to the
        other process, which calls `cudaIpcOpenMemHandle` to get a usable device
        pointer. Event handles work the same way for synchronisation.

6. A multi-GPU job fails at startup on a new DGX but single-GPU jobs work. What do you check first?

    ??? note "Answer"
        That `nvidia-fabricmanager` is running and its version matches the driver, and
        that `nvidia-smi topo -m` shows NVLink (`NV18`) between GPUs. Without the fabric
        manager the NVSwitch fabric is not configured and NCCL/P2P initialisation fails.
