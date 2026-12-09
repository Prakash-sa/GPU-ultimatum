# 10. Multi-GPU part 2: from Slurm to NCCL

Follows lesson 10 of Prateek Shukla's [CUDA Programming for NVIDIA H100s](https://cudacourseh100.github.io/) — [slides (PDF)](https://cudacourseh100.github.io/H100-Course/slides/10.%20Multi%20GPU%20%20Part%202.pdf).

[Part 1](09-multi-gpu-part-1.md) covered the hardware and raw P2P. This page follows a
multi-node job from the moment it is submitted to the moment its first collective runs:
who allocates the GPUs, how the processes find each other, and how NCCL turns that into
a communicator. For the deeper operational side see:

- [Slurm and meta-schedulers](../hpc/07-slurm-and-meta-schedulers.md): allocation, GRES, `srun`;
- [Supporting distributed training](../hpc/02-distributed-training.md): torchrun under Slurm, NCCL env vars, nccl-tests, hangs;
- [How GPUs talk to each other](../notes/10-multi-gpu-communication.md): NCCL algorithms and transports.

## How the stack fits together

```mermaid
sequenceDiagram
    participant U as User
    participant S as Slurm (slurmctld / slurmd)
    participant P as PMIx
    participant R as Ranks (1 per GPU)
    participant N as NCCL
    U->>S: sbatch / srun --gpus-per-node=8
    S->>R: start N processes on allocated nodes,<br/>set SLURM_PROCID, CUDA_VISIBLE_DEVICES
    S->>P: PMIx server in each slurmd
    R->>P: put/get/fence (exchange small metadata)
    R->>N: rank 0: ncclGetUniqueId()
    Note over R,N: ID broadcast to all ranks (PMIx, MPI, TCP store, file)
    R->>N: every rank: ncclCommInitRank(comm, nranks, id, rank)
    N->>N: bootstrap ring over TCP, topology detection,<br/>build rings/trees/NVLS, connect transports
    R->>N: ncclAllReduce(..., stream)
```

Three layers, three jobs:

| Layer | Job | Does it move tensors? |
|---|---|---|
| **Slurm** | Allocate nodes and GPUs, start the processes, bind CPUs and GPUs, clean up | No |
| **PMIx** (or MPI, or a TCP store) | Let the freshly started processes exchange a few bytes of metadata | No (bytes, not tensors) |
| **NCCL** | Build the communication plan and move the actual data over NVLink and RDMA | Yes |

## Slurm is the control plane

Slurm decides *where* ranks run. It does not know what a tensor is. For a GPU job it:

- picks nodes and GPUs (`--nodes`, `--gpus-per-node`, `--ntasks-per-node`);
- starts one task per GPU with `srun`, and sets `SLURM_PROCID` (global rank),
  `SLURM_LOCALID` (local rank), `SLURM_NTASKS` (world size);
- confines each task with cgroups and sets `CUDA_VISIBLE_DEVICES`;
- can bind each task's CPUs near its GPU (`--cpu-bind`, `--gpu-bind=closest`).

The mapping from these variables to `RANK`, `LOCAL_RANK`, `WORLD_SIZE` and a working
sbatch script are in [Supporting distributed training](../hpc/02-distributed-training.md).

## PMIx solves the moment after launch

Right after `srun` starts the processes, each one knows its own rank but nothing about
the others: not their hostnames, not their ports. Something must let them swap that
information once. **PMIx** is the standard interface for this. `slurmd` runs a PMIx
server; each process is a client.

The pattern is always the same:

1. **put**: each rank publishes a key, such as its address or a unique ID;
2. **fence**: a collective barrier; when it returns, every rank's keys are visible;
3. **get**: each rank reads the keys it needs.

The fence is the important part. Without it, a rank may try to read a key its peer has
not published yet. The same need appears with any exchange medium: MPI uses a broadcast
(which is itself a synchronisation), torchrun uses a key-value TCP store that blocks on
`get` until the key exists, and a shared file needs the reader to wait until the writer
has finished and renamed it into place.

Use `srun --mpi=pmix` (or `pmix_v4` / `pmix_v5`, as `srun --mpi=list` shows) to get it.

## NCCL turns metadata into a communicator

### Why the unique ID matters

`ncclUniqueId` is 128 bytes created by one rank with `ncclGetUniqueId`. It contains the
address of a bootstrap listener on that rank. Every rank that calls
`ncclCommInitRank` with the same ID joins the same communicator. NCCL does not
distribute it; that is your job (PMIx, MPI, a TCP store, a file).

### What init does

`ncclCommInitRank(&comm, nranks, id, rank)` is a collective: it blocks until all
`nranks` ranks have called it. Inside it NCCL:

1. connects every rank to rank 0's bootstrap listener and forms a TCP bootstrap ring;
2. detects each node's topology (GPUs, NVLink/NVSwitch, PCIe, NICs, NUMA);
3. exchanges topology, then computes rings, trees and NVLS/CollNet plans;
4. opens the transports per peer: P2P/NVLink or SHM inside a node, IB/RoCE verbs (or a
   net plugin) between nodes, with GPUDirect RDMA where possible.

`NCCL_DEBUG=INFO` prints each of these steps; the last line a hung rank printed tells you
which step it is stuck in.

### A minimal MPI-free example

Rank 0 writes the ID to a shared file; the others wait for it. The write uses a temporary
name and an atomic rename, so a reader never sees half a file.

```cpp
#include <nccl.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

int main() {
    int rank  = atoi(getenv("SLURM_PROCID"));
    int world = atoi(getenv("SLURM_NTASKS"));
    int local = atoi(getenv("SLURM_LOCALID"));
    const char* path = getenv("NCCL_ID_FILE");          // on a shared filesystem, per job

    cudaSetDevice(local);                                // or 0 if Slurm set CUDA_VISIBLE_DEVICES per task

    ncclUniqueId id;
    if (rank == 0) {
        ncclGetUniqueId(&id);
        char tmp[512]; snprintf(tmp, sizeof tmp, "%s.tmp", path);
        FILE* f = fopen(tmp, "wb"); fwrite(&id, sizeof id, 1, f); fclose(f);
        rename(tmp, path);                               // publish atomically
    } else {
        FILE* f;
        while (!(f = fopen(path, "rb"))) usleep(100000); // the "fence": wait for rank 0
        fread(&id, sizeof id, 1, f); fclose(f);
    }

    ncclComm_t comm;
    ncclCommInitRank(&comm, world, id, rank);            // blocks until all ranks join

    float* buf; size_t n = 1 << 26;
    cudaMalloc(&buf, n * sizeof(float));
    cudaStream_t s; cudaStreamCreate(&s);
    ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, comm, s);   // in place
    cudaStreamSynchronize(s);

    ncclCommDestroy(comm);
    if (rank == 0) unlink(path);
}
```

```bash
srun --nodes=2 --ntasks-per-node=8 --gpus-per-node=8 \
     env NCCL_ID_FILE=$HOME/.nccl_id.$SLURM_JOB_ID ./allreduce
```

Error checks are left out for brevity; real code checks every `cuda*` and `nccl*` return.
Clean up a stale ID file before a rerun, or rank 1 may read the previous job's ID.

### Why a barrier is needed after init too

A collective call only *enqueues* work on a stream. If one rank enqueues an all-reduce
on a buffer another stream is still writing, or exits before the others have finished,
the job corrupts data or hangs. Typical rules:

- order the producer kernel and the collective on the same stream, or join streams with
  events;
- synchronise the stream before reading results on the host;
- before destroying the communicator, make sure every rank's outstanding operations
  have completed (`cudaStreamSynchronize`, then `ncclCommDestroy`); use
  `ncclCommAbort` on error paths so a dead peer does not leave you hanging forever.

## Collectives are the language of parallelism

Every way of splitting a model is a choice of collective, and of which link it runs on:

| Parallelism | What is split | Collective | Link on a DGX H100 cluster |
|---|---|---|---|
| Data (DDP) | The batch | all-reduce of gradients, once per step | Inter-node (NIC rails), overlapped with backward |
| Fully sharded (FSDP / ZeRO-3) | Parameters, grads, optimizer state | all-gather before compute, reduce-scatter after | Inter-node |
| Tensor | Each weight matrix | all-reduce or all-gather + reduce-scatter in every layer | NVLink only (inside the 8-GPU node) |
| Pipeline | Layers into stages | send / recv of activations | Inter-node, latency-sensitive |
| Expert (MoE) | Experts across GPUs | all-to-all to route tokens and back | Both; the hardest pattern for any fabric |

The traffic volumes and the reasoning behind each row are in
[Supporting distributed training](../hpc/02-distributed-training.md). The rule that falls
out of the hardware: put the chattiest split (tensor) on NVLink, the most
latency-tolerant one (data) across nodes.

## NVSHMEM, briefly

NCCL is host-initiated: the CPU enqueues a collective on a stream. **NVSHMEM** gives a
partitioned global address space where a **kernel** can `put`, `get` and signal to other
GPUs directly (`nvshmem_float_put`, `nvshmem_quiet`, `nvshmem_barrier_all`), inside the
node over NVLink and across nodes over RDMA. It suits fine-grained or irregular
communication fused into compute kernels, such as MoE token dispatch, where
launching a separate collective per step costs too much. NCCL also now offers
device-initiated APIs for similar uses.

## Practical guidance

- Separate the three layers when debugging: did Slurm start every rank on the right
  GPU? Did the ID exchange complete? Did `ncclCommInitRank` return on every rank?
- Always log `NCCL_DEBUG=INFO` for the first run on a new cluster; confirm `NET/IB` with
  GPUDirect RDMA, not `NET/Socket`.
- Run `nccl-tests` across the same nodes before blaming the model. See
  [busbw.py](../hpc/src/busbw.py) for what the numbers should be.
- Set timeouts and async error handling so a dead rank becomes an error, not a hang.
- Create communicators once; init is expensive (seconds at scale). Split them with
  `ncclCommSplit` for tensor/data-parallel groups instead of creating new ones from scratch.

## Check yourself

1. What does Slurm do for a multi-node NCCL job, and what does it not do?

    ??? note "Answer"
        It allocates nodes and GPUs, starts one process per GPU, sets rank and device
        variables, and binds CPUs and GPUs. It does not move any tensor data or know
        about the communicator; that is NCCL's job.

2. What problem does PMIx solve?

    ??? note "Answer"
        Freshly launched processes know only their own rank. PMIx lets them publish and
        read small pieces of metadata (addresses, a unique ID) through the resource
        manager, with a fence so that every published value is visible before anyone reads.

3. Why must every rank use the same `ncclUniqueId`, and who distributes it?

    ??? note "Answer"
        The ID holds the address of rank 0's bootstrap listener; ranks with the same ID
        join the same communicator. NCCL does not distribute it: the application does,
        through MPI, PMIx, a TCP store or a file.

4. In the file-based example, why write to a temporary name and rename?

    ??? note "Answer"
        Rename is atomic on a POSIX filesystem, so a reader either finds no file or the
        complete ID. Writing in place lets a reader open the file while it is still
        empty or partly written and join with a garbage ID.

5. Which parallelism should stay on NVLink, and why?

    ??? note "Answer"
        Tensor parallelism. It needs collectives inside every layer, on the critical
        path, with large volume. NVLink gives ~450 GB/s each way per GPU against ~50 GB/s
        to the network, so splitting a tensor-parallel group across nodes stalls every layer.

6. When would you use NVSHMEM instead of NCCL?

    ??? note "Answer"
        When communication is fine-grained, irregular or needs to be issued from inside a
        kernel and fused with compute (for example MoE token dispatch), so launching a
        host-side collective per exchange costs too much.
