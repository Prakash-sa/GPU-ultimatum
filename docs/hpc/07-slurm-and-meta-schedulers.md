# 7. Slurm and meta-schedulers

How Slurm is built, how it decides who runs next, how GPUs are described to it, and what
breaks on a shared cluster. Then the meta-schedulers (HyperQueue, Ray, Dask, workflow
engines, Kubernetes queues) that run on top of it.

Maps to the posting: *"Administer and improve job scheduling and workload management using
Slurm and meta-schedulers (e.g., HyperQueue, Ray) to drive fair, efficient utilization of
shared resources."*

## Architecture

```mermaid
flowchart LR
    U[User: sbatch / srun / salloc] --> C[slurmctld<br/>controller]
    C <--> B[slurmctld backup]
    C <--> D[(slurmdbd<br/>accounting)]
    D --> DB[(MariaDB / MySQL)]
    C <--> N1[slurmd node 1]
    C <--> N2[slurmd node 2]
    C <--> N3[slurmd node N]
    R[slurmrestd<br/>REST API] --> C
    M{{munge<br/>auth on every host}}
```

| Daemon | Runs on | Job |
|---|---|---|
| `slurmctld` | controller (one active, optional backup) | Holds the queue and node state, schedules, allocates |
| `slurmd` | every compute node | Launches job steps, reports node health, enforces limits via cgroups |
| `slurmstepd` | compute node, one per step | Parent of the user's processes; collects accounting |
| `slurmdbd` | usually a separate host | Writes job records and association (account/user) limits to a SQL database |
| `slurmrestd` | any host | REST API for portals, CI and automation |
| `munged` | every host | Signs messages with a shared key; clocks must be in sync |

Things to know:

- **State is in `StateSaveLocation`.** A backup controller only works if this directory is
  shared (NFS or similar) and fast. A slow state directory makes the whole scheduler slow.
- **The controller is a single process.** Huge queues, many RPCs (users polling `squeue` in a
  loop) and slow DNS or LDAP lookups all show up as `slurmctld` latency. `sdiag` shows RPC
  counts per user and scheduler cycle times.
- **munge failures look like random auth errors.** Check clock skew (chrony) and that
  `/etc/munge/munge.key` is identical everywhere.

## slurm.conf essentials

```ini
ClusterName=research
SlurmctldHost=ctl1
SlurmctldHost=ctl2                      # backup
StateSaveLocation=/var/spool/slurmctld  # shared between ctl1 and ctl2

SelectType=select/cons_tres             # allocate cores, memory and GPUs individually
SelectTypeParameters=CR_Core_Memory
GresTypes=gpu
ProctrackType=proctrack/cgroup
TaskPlugin=task/cgroup,task/affinity
PrologFlags=Alloc,Contain               # run prolog at allocation; put ssh sessions in the job cgroup
TopologyPlugin=topology/tree            # or topology/block for NVL72-style domains

AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageTRES=gres/gpu
JobAcctGatherType=jobacct_gather/cgroup

PriorityType=priority/multifactor
PriorityDecayHalfLife=7-0
PriorityWeightAge=1000
PriorityWeightFairshare=10000
PriorityWeightJobSize=0
PriorityWeightPartition=1000
PriorityWeightQOS=2000
PriorityWeightTRES=CPU=1000,Mem=500,GRES/gpu=5000

SchedulerType=sched/backfill
SchedulerParameters=bf_window=4320,bf_resolution=300,bf_max_job_test=1000,bf_continue

NodeName=gpu[001-064] CPUs=192 Sockets=2 CoresPerSocket=48 ThreadsPerCore=2 \
    RealMemory=2000000 Gres=gpu:h100:8 Features=h100,ib_ndr State=UNKNOWN
PartitionName=gpu   Nodes=gpu[001-064] MaxTime=3-00:00:00 Default=NO  State=UP
PartitionName=debug Nodes=gpu[001-004] MaxTime=01:00:00   PriorityTier=10 State=UP
```

### GPUs: gres.conf

```ini
# gres.conf on each GPU node
AutoDetect=nvml          # Slurm reads GPU type, device files and CPU affinity from NVML
# or explicitly:
# Name=gpu Type=h100 File=/dev/nvidia[0-3] Cores=0-47
# Name=gpu Type=h100 File=/dev/nvidia[4-7] Cores=48-95
```

- **Core binding matters.** With `Cores=` (or NVML autodetect), Slurm can give a job the
  CPU cores on the same socket as its GPUs. See [Linux for HPC](01-linux-for-hpc.md) for NUMA.
- **cgroups enforce GPU isolation.** With `ConstrainDevices=yes` in `cgroup.conf`, a job only
  sees its own `/dev/nvidia*` files. `CUDA_VISIBLE_DEVICES` alone is not isolation.
- **cgroup.conf** also sets `ConstrainCores=yes`, `ConstrainRAMSpace=yes`. Without these a
  job can use cores and memory it did not ask for.

### Topology

- **`topology/tree`**: `topology.conf` lists switches and the nodes or switches under them.
  The scheduler tries to place a job under as few switches as possible. `--switches=1@1:00:00`
  asks for one leaf switch and waits up to an hour for it.
- **`topology/block`**: for systems built from fixed blocks with a fast internal fabric
  (e.g. an NVLink domain across a rack). Jobs are packed into blocks.
- Good placement matters most for all-reduce-heavy training. See
  [Interconnects](03-interconnects.md).

## Job lifecycle

```mermaid
stateDiagram-v2
    [*] --> PENDING: submit
    PENDING --> RUNNING: resources + priority
    PENDING --> CANCELLED: scancel
    RUNNING --> COMPLETING: processes exit
    COMPLETING --> COMPLETED: exit 0
    COMPLETING --> FAILED: exit != 0
    RUNNING --> TIMEOUT: time limit
    RUNNING --> OUT_OF_MEMORY: cgroup OOM
    RUNNING --> NODE_FAIL: node died
    RUNNING --> PREEMPTED: higher priority job
    PREEMPTED --> PENDING: requeue
```

- **COMPLETING stuck** usually means a process the node cannot kill (D state on a hung NFS or
  Lustre mount). The node drains with reason `Kill task failed`.
- A **job step** is each `srun` inside a job. `sacct` shows one line per step.

## Submitting jobs

```bash
#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=gpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=8          # one task per GPU
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=0                      # all memory on the node
#SBATCH --exclusive
#SBATCH --time=2-00:00:00
#SBATCH --constraint=h100
#SBATCH --output=%x-%j.out

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29500
srun --cpu-bind=cores python train.py
```

| Option | Meaning |
|---|---|
| `--gpus=N` | N GPUs for the whole job, anywhere |
| `--gpus-per-node=N` / `--gres=gpu:h100:N` | N GPUs on each node (`--gres` is the older form) |
| `--gpus-per-task=1` | one GPU bound to each task |
| `--ntasks-per-node`, `--cpus-per-task` | MPI/torchrun ranks and threads per rank |
| `--mem`, `--mem-per-cpu`, `--mem-per-gpu` | memory request; `--mem=0` means all of it |
| `--exclusive` | no other jobs on the node |
| `--constraint=a&b` | node `Features` must match |
| `--array=0-999%50` | 1000 tasks, at most 50 at once |
| `--dependency=afterok:123` | start after job 123 succeeds (`afterany`, `afternotok`, `singleton`) |
| `--signal=B:USR1@300` | send SIGUSR1 to the batch shell 5 minutes before the limit, to checkpoint |
| `--requeue` | allow the job to be requeued after preemption or node failure |

Other forms:

- **`salloc`** gets an interactive allocation; `srun` inside it starts steps.
- **`srun` alone** creates an allocation and runs one step.
- **Heterogeneous jobs** join components with `#SBATCH hetjob` (e.g. one CPU-heavy
  data-loading component and one GPU component) and start them together.
- **Job arrays** are one record in the queue for many tasks. They are much lighter on
  `slurmctld` than thousands of separate `sbatch` calls. Use `MaxArraySize` and
  `MaxJobCount` to bound them.

## How Slurm picks the next job

Two loops run in `slurmctld`:

1. **Main scheduler**: on events (submit, job end), walks the queue in priority order and starts
   what fits. It stops at the first job that cannot start in a partition.
2. **Backfill**: periodically builds a time-based plan. A lower-priority job may start now if it
   **does not delay the expected start of any higher-priority job**. That depends on time
   limits, so accurate `--time` values make backfill work.

| Backfill parameter | Effect |
|---|---|
| `bf_window` | how far ahead (minutes) to plan; should cover the longest time limit |
| `bf_resolution` | time granularity (seconds); larger is faster but coarser |
| `bf_max_job_test` | how many jobs to consider per cycle |
| `bf_max_job_user` | cap per user, so one user's 50,000 jobs do not hog the cycle |
| `bf_continue` | keep going after releasing locks, instead of restarting |

`sdiag` shows backfill cycle time and depth. If the cycle never reaches the end of the queue,
small jobs stop being backfilled.

### Multifactor priority

$$
P = W_{age}\,F_{age} + W_{fs}\,F_{fs} + W_{size}\,F_{size} + W_{part}\,F_{part} + W_{qos}\,F_{qos} + \sum_t W_t\,F_t + \text{nice}
$$

Each factor is between 0 and 1; the weights set how much each one counts.

| Factor | Grows when |
|---|---|
| Age | the job waits longer (capped at `PriorityMaxAge`) |
| Fair-share | the account has used less than its share |
| Job size | the job is larger (or smaller, with `PriorityFavorSmall`) |
| Partition | the partition's `PriorityJobFactor` is higher |
| QOS | the QOS has a higher `Priority` |
| TRES | the job asks for more of a weighted resource |

`sprio -l` shows each component for pending jobs. That is the first thing to check when
someone asks "why is my job not running?"

### Fair-share

Accounts form a tree with **shares** at each level:

```
root
├── research   (shares 60)
│   ├── nlp    (shares 50)
│   └── vision (shares 50)
└── prod       (shares 40)
```

- **Normalized share S**: the fraction of the cluster an association is entitled to
  (siblings' shares divided down the tree).
- **Effective usage U**: past usage with exponential decay (`PriorityDecayHalfLife`, often 7
  to 14 days), normalized to the whole cluster. Usage can be weighted by TRES with
  `TRESBillingWeights`, so a GPU-hour costs more than a CPU-hour.
- **Classic factor**: $F = 2^{-U/S}$. At $U = S$ the factor is 0.5; unused accounts approach
  1; heavy users approach 0.
- **Fair Tree** (the default since 19.05): ranks associations level by level, siblings
  compared by their usage relative to shares. The point is that a heavy user in a light account
  does not jump ahead of a light user in a heavy account.
- `FairShare=parent` on a user makes them share the parent account's usage, so all users in a
  team are treated as one.

`sshare -l` shows raw usage, effective usage, and fair-share factor per association.

!!! example "Try it"
    [src/fairshare.py](src/fairshare.py) computes the classic factor $2^{-U/S}$ for an account
    tree and the multifactor priority for a few pending jobs:

    ```bash
    python docs/hpc/src/fairshare.py
    ```

    Change the weights and decayed usage and see how the order of the queue changes.

## QOS and limits

A **QOS** (quality of service) carries a priority and a set of limits. Associations
(cluster/account/user/partition) also carry limits. Set them in the database with `sacctmgr`.

```bash
sacctmgr add qos gpu-normal set Priority=100 MaxTRESPerUser=gres/gpu=32 MaxWall=3-00:00:00
sacctmgr add qos gpu-high   set Priority=1000 GrpTRES=gres/gpu=64 Preempt=gpu-scavenge
sacctmgr add qos gpu-scavenge set Priority=0 PreemptMode=requeue
sacctmgr modify account nlp set GrpTRES=gres/gpu=128
sacctmgr modify user alice set qos+=gpu-high
```

| Limit | Scope |
|---|---|
| `GrpTRES` | total running resources for everyone in the association or QOS |
| `MaxTRESPerUser`, `MaxTRESPerJob` | per user / per job cap |
| `MaxJobsPerUser`, `MaxSubmitJobsPerUser` | running / queued job counts |
| `GrpTRESMins` | budget of resource-minutes (hard quota) |
| `MaxWall` | wall-clock limit |

**Preemption** lets high-priority work take nodes from low-priority work:

- `PreemptType=preempt/qos` (by QOS) or `preempt/partition_prio` (by partition tier).
- `PreemptMode=requeue` (job goes back to the queue; needs checkpointing to be useful),
  `cancel`, or `suspend` (stops processes in place; GPU memory stays held, so rarely used for
  GPU jobs).
- A **scavenger** QOS with requeue is a common way to fill idle GPUs without hurting owners.

## Accounting and reports

```bash
sacct -j 123 --format=JobID,JobName,State,Elapsed,AllocTRES,MaxRSS,ExitCode
sacct -S 2026-11-01 -u alice -X --format=JobID,Partition,State,Elapsed,AllocTRES
seff 123                       # CPU and memory efficiency of a finished job
sreport cluster utilization start=2026-11-01 end=2026-12-01 -t percent
sreport -T gres/gpu cluster AccountUtilizationByUser start=2026-11-01
sshare -l -A nlp               # fair-share state
sprio -l                       # priority components of pending jobs
squeue --start                 # backfill's estimated start times
sdiag                          # scheduler and RPC statistics
```

Slurm does not know how busy the GPU was, only that it was allocated. Join `sacct` with
DCGM metrics per job to find GPUs that were allocated but idle. See
[Automation and observability](09-automation-observability.md).

## Node management

```bash
sinfo -R                                           # down/drained nodes and reasons
scontrol update nodename=gpu012 state=drain reason="xid 79 2026-12-01"
scontrol update nodename=gpu012 state=resume
scontrol reboot ASAP nextstate=resume reason="driver update" gpu[001-064]
scontrol show node gpu012                          # Gres, AllocTRES, State, Reason
```

- **DRAIN**: running jobs finish, no new jobs start. Use it for anything that needs a human.
- **`reboot ASAP`**: drains, reboots when idle, then returns to service. This is how rolling
  driver and firmware updates are done without killing jobs.
- Always put a **reason with a date or ticket**. Old drained nodes with no reason are lost
  capacity.

### Health checks, prolog and epilog

- **`HealthCheckProgram`** (often LBNL NHC) runs on every node at an interval. It drains the node
  if a mount is missing, a GPU is gone, IB ports are down, or memory is wrong.
- **Prolog** runs before the job on each node: clear page cache, check GPUs (`nvidia-smi`,
  quick `dcgmi diag -r 1`), set GPU clocks, create per-job scratch.
- **Epilog** runs after: kill leftover processes, remove scratch, reset GPUs, check for new
  XIDs, drain the node if anything looks wrong.
- A prolog that fails drains the node and requeues the job. Keep it fast; it runs for every
  job.

## GPU sharing

| Method | Isolation | Use for |
|---|---|---|
| Whole GPU | full | training, anything large |
| **MIG** (A100, H100, B200) | hardware: own SMs, memory, L2 slice | inference, notebooks, small jobs; Slurm sees each slice as a GRES type (e.g. `gpu:1g.10gb`) |
| **MPS** | shared memory space, limited fault isolation | many small processes from one user on one GPU |
| **Shards** (`gres/shard`) | none; just counts | letting several jobs land on one GPU, users trust each other |

MIG layouts are set by the admin and are static between reconfigurations. Mixing MIG and
full-GPU nodes in different partitions is common.

## Common admin problems

### Pending reasons

| Reason (`squeue -o "%R"`) | Meaning | What to do |
|---|---|---|
| `Priority` | higher-priority jobs are ahead | normal; check `sprio` |
| `Resources` | top of queue, waiting for nodes | normal; check `squeue --start` |
| `QOSMaxGRESPerUser` | user is at their QOS GPU cap | wait or use a different QOS |
| `AssocGrpGRES` | account is at its `GrpTRES` GPU cap | team is over budget; rebalance |
| `ReqNodeNotAvail` | requested nodes are down, drained or reserved | check `sinfo -R` and reservations |
| `Dependency` | waiting on another job | normal |
| `DependencyNeverSatisfied` | the dependency failed | cancel; it will never run |
| `PartitionTimeLimit` | `--time` above the partition max | resubmit with less time |
| `BadConstraints` | no node can ever satisfy the request | fix the request |
| `JobHeldUser` / `JobHeldAdmin` | held | `scontrol release` |

### Other problems

- **Fragmentation.** Single-GPU jobs scatter across nodes, so an 8-GPU job never finds a full
  node. Fixes: a separate partition for small jobs, `pack_serial_at_end`, MIG for small work,
  or reservations for large jobs.
- **CPU-heavy jobs blocking GPUs.** A CPU-only job takes all cores on a GPU node, so its 8
  GPUs sit idle. Fix: `MaxCPUsPerNode` on CPU partitions that overlap GPU nodes, or reserve
  cores per GPU.
- **Idle allocated GPUs.** Users hold GPUs in an interactive session and go home. Fix: time
  limits on interactive partitions, idle-GPU reports from DCGM, a policy that is enforced.
- **Zombie processes.** Processes outside the job cgroup survive the job. Fix:
  `ProctrackType=proctrack/cgroup`, `PrologFlags=Contain`, `pam_slurm_adopt` for ssh.
- **Slow `slurmctld`.** Caused by RPC storms (`watch squeue`), huge queues, slow state
  directory, slow name lookups. Use `sdiag`, rate-limit RPCs (`SlurmctldParameters=rl_enable`),
  encourage job arrays.
- **Bad time estimates.** Everyone asks for the max time, so backfill cannot plan. Show users
  their actual vs requested time; consider a smaller default `--time`.

### Utilization metrics worth tracking

| Metric | Source |
|---|---|
| Allocated GPU-hours / available GPU-hours | `sreport`, `sacct` |
| Actually busy GPU-hours (SM activity > threshold) | DCGM joined with job IDs |
| Median and p95 queue wait per partition and job size | `sacct` (Submit vs Start) |
| Fraction of jobs that fail in the first 5 minutes | `sacct` |
| Drained node-hours by reason | `sinfo` history, NHC logs |
| Fair-share deviation: delivered share vs target share per account | `sshare`, `sreport` |

## Meta-schedulers

Slurm is good at a moderate number of large or medium jobs. It is bad at a million
10-second tasks: each one costs a database record and scheduler cycles. Meta-schedulers take
one large Slurm allocation and run many tasks inside it.

### HyperQueue

A Rust task runtime built for HPC.

- **Server** keeps the task graph; **workers** run on compute nodes and pull tasks.
- Workers are started inside Slurm jobs, by hand or by **automatic allocation**: the server
  submits Slurm jobs that start workers when there is queued work.
- Tasks ask for resources (`--cpus`, `--resource gpus=1`); the worker splits its node
  between tasks and sets `CUDA_VISIBLE_DEVICES`.
- Task arrays, dependencies, and resubmission of failed tasks.

```bash
#!/bin/bash
#SBATCH --nodes=4 --gpus-per-node=8 --cpus-per-task=96 --time=12:00:00
hq server start &                         # usually started once on a login node instead
sleep 5
srun --overlap --ntasks-per-node=1 hq worker start --manager slurm &   # one worker per node
hq submit --array=0-99999 --cpus=4 --resource gpus=1 \
    bash -c 'python featurize.py --shard $HQ_TASK_ID'                  # HQ sets HQ_TASK_ID per task
hq job wait all
```

Automatic allocation from a login node:

```bash
hq server start &
hq alloc add slurm --time-limit 4h --workers-per-alloc 1 --max-worker-count 16 \
    -- --partition=gpu --gpus-per-node=8
hq submit --array=0-99999 --resource gpus=1 python featurize.py
```

### Ray

A general distributed Python runtime.

- **Head node** runs the GCS (cluster metadata) and the dashboard; **workers** join it.
- Each node has a shared-memory **object store** (Plasma). Large objects pass between tasks by
  reference, and spill to disk when the store is full.
- Libraries: **Ray Data** (streaming data loading and preprocessing), **Ray Train** (wraps
  PyTorch DDP/FSDP), **Ray Tune** (hyperparameter search), **Ray Serve** (inference).
- **KubeRay** runs Ray on Kubernetes with autoscaling.

```bash
#!/bin/bash
#SBATCH --nodes=4 --ntasks-per-node=1 --gpus-per-node=8 --cpus-per-task=96 --exclusive
nodes=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
head=${nodes[0]}
head_ip=$(srun -N1 -n1 -w "$head" hostname -I | awk '{print $1}')
port=6379

srun -N1 -n1 -w "$head" ray start --head --node-ip-address="$head_ip" --port=$port \
    --num-cpus=$SLURM_CPUS_PER_TASK --num-gpus=8 --block &
sleep 10
for n in "${nodes[@]:1}"; do
  srun -N1 -n1 -w "$n" ray start --address="$head_ip:$port" \
      --num-cpus=$SLURM_CPUS_PER_TASK --num-gpus=8 --block &
done
sleep 10
python tune_sweep.py --address "$head_ip:$port"
```

Gotchas: Ray's view of resources must match what Slurm gave the job; the object store uses
`/dev/shm` by default, so size it; the head node is a single point of failure.

### Choosing a tool

| Tool | Best for | Avoid when |
|---|---|---|
| Slurm job array | thousands of independent tasks of minutes or more | tasks are seconds long, or have dependencies |
| HyperQueue | millions of short tasks, mixed CPU/GPU, HPC-style | you need Python-native data passing |
| Ray | Python pipelines, hyperparameter search, data preprocessing feeding training, actors | simple bash tasks |
| Dask | pandas/NumPy-style analytics at scale (`dask-jobqueue` starts workers via Slurm) | GPU training |
| Nextflow / Snakemake | reproducible file-based pipelines with many steps | very fine-grained tasks |
| Kubernetes + Kueue / Volcano | container-native teams, gang scheduling and queues on K8s | strict HPC fabric and topology needs, unless tuned |
| Run:ai | GPU quotas and fractional GPUs on Kubernetes (commercial) | you already run Slurm well |

On Kubernetes, **gang scheduling** (start all pods of a distributed job or none) is not the
default. Kueue and Volcano add it, plus quotas and fair-sharing between teams.

## Check yourself

1. A user says their 8-GPU job has been pending for two days but the cluster has idle GPUs. What do you check, in order?

    ??? note "Answer"
        `squeue -j <id> -o "%R"` for the reason. Then `sprio -l` for its priority components,
        `squeue --start` for the backfill estimate, and `sinfo` / `scontrol show node` to see
        whether the idle GPUs are on nodes where all 8 are free. Often the GPUs are scattered
        across partially used nodes (fragmentation), or the job hits a QOS/association limit
        like `QOSMaxGRESPerUser` or `AssocGrpGRES`.

2. What does backfill need from users to work well?

    ??? note "Answer"
        Accurate time limits. Backfill starts a lower-priority job only if it will finish
        before the reserved start time of higher-priority jobs. If everyone asks for the
        maximum time, nothing fits in the gaps.

3. Explain the classic fair-share factor.

    ??? note "Answer"
        $F = 2^{-U/S}$, where S is the normalized share and U is the decayed, normalized usage.
        At U = S, F = 0.5. Unused accounts tend to 1, over-users tend to 0. The decay
        half-life sets how long past usage counts.

4. Why use `select/cons_tres` and cgroup device constraints for GPU nodes?

    ??? note "Answer"
        `cons_tres` lets Slurm allocate individual GPUs, cores and memory, so several jobs can
        share a node. `ConstrainDevices=yes` makes a job see only its own `/dev/nvidia*`
        files; without it a job can use another job's GPU.

5. How do you roll out a new NVIDIA driver across 500 GPU nodes without killing jobs?

    ??? note "Answer"
        Stage the driver in the image, then `scontrol reboot ASAP nextstate=resume` in batches
        (or all at once: each node reboots when idle). Health checks after boot verify the
        driver version and GPUs before the node returns. Canary a few nodes first and run
        nccl-tests on them.

6. When would you use HyperQueue or Ray instead of a Slurm job array?

    ??? note "Answer"
        When tasks are very short or very many (millions of seconds-long tasks overload
        `slurmctld`), when tasks need different resources inside one allocation, or when
        tasks pass data between them (Ray's object store). For a few thousand independent
        tasks of minutes each, a job array is simpler.

7. What is the difference between MIG, MPS and shards?

    ??? note "Answer"
        MIG partitions the GPU in hardware: each slice has its own SMs, memory and L2, so
        jobs are isolated. MPS lets processes share the GPU concurrently with one shared
        server, weak fault isolation. Shards are a Slurm counting mechanism only, no isolation.

8. How would you let idle GPUs be used without hurting the teams that own them?

    ??? note "Answer"
        A scavenger QOS or partition with priority 0 and `PreemptMode=requeue`, preemptable
        by owner QOSes. Users of scavenger must checkpoint. Use `--signal` to warn jobs before
        preemption.

9. A job's GPUs show 0% utilization for hours. How do you find these jobs cluster-wide?

    ??? note "Answer"
        Collect DCGM metrics (SM activity, memory used) with the job ID label from the
        prolog or `dcgm-exporter` with Slurm job mapping, then join with `sacct`. Report or
        alert on allocated-but-idle GPU-hours per user.
