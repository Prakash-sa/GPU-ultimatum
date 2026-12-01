# 9. Automation, monitoring and lifecycle

A cluster of hundreds of nodes cannot be run by hand. This page covers how nodes are
provisioned, how changes roll out safely, what to monitor and alert on, how health checks
keep bad nodes out of jobs, and the life of a node from burn-in to RMA.

Maps to the posting's "develop and maintain automation for provisioning, monitoring, and
lifecycle management" and "proficiency in Python, Bash, and C or C++".

## The loop

```mermaid
flowchart LR
    P[Provision<br/>image + config] --> B[Burn-in<br/>acceptance]
    B --> S[In service<br/>Slurm IDLE/ALLOC]
    S --> M[Monitor<br/>metrics, logs, health checks]
    M -- healthy --> S
    M -- fault --> D[Drain]
    D --> R[Diagnose / repair<br/>reset, reseat, firmware]
    R -- fixed --> B
    R -- hardware --> X[RMA]
    X --> B
```

Every arrow should be automated or at least scripted. The goal is that a bad GPU is
drained before a user notices, and a repaired node goes through the same checks as a new
one.

## Provisioning

| Tool | Model | Typical use |
|---|---|---|
| **Warewulf** (v4) | Stateless; container images become node images; overlays for per-node files | Many academic and on-prem HPC sites |
| **xCAT** | Stateful or stateless; strong hardware discovery and BMC control | Large IBM-heritage and on-prem clusters |
| **NVIDIA Base Command Manager** (formerly Bright) | Commercial; images, Slurm/K8s setup, monitoring | DGX SuperPOD and enterprise GPU clusters |
| **MAAS** (Canonical) | Bare metal as a cloud; images to disk | Ubuntu shops, mixed workloads |
| **OpenStack Ironic** | Bare-metal service with an API | Sites that already run OpenStack |
| **AWS ParallelCluster** | Cloud: AMIs + Slurm + auto scaling | Cloud bursting, short-lived clusters |

Two models:

- **Image-based**: build one golden image (driver, OFED, Slurm, libraries), version it,
  boot everything from it. Changes = new image + rolling reboot. Predictable.
- **Config-managed**: base OS plus Ansible/Salt/Puppet that converges each node to a
  desired state. Flexible, but drift creeps in when someone hand-edits a node.

Most mature sites combine them: image for the heavy, version-locked stack (kernel, GPU
driver, OFED, fabric manager), config management for small per-node or per-role items.

Pin versions together. The kernel, NVIDIA driver, fabric manager, CUDA compat packages,
OFED, `nvidia-peermem`, NCCL and firmware form one tested set. Upgrading one alone is the
most common cause of "the whole partition broke after maintenance".

## Ansible patterns for clusters

- **Idempotent tasks.** Running a playbook twice changes nothing the second time. Use
  modules (`lineinfile`, `template`, `systemd`) instead of `shell` with `echo >>`.
- **Inventory from the source of truth.** Generate it from Slurm (`sinfo -N`), the CMDB
  or the provisioning tool, not a hand-kept file.
- **Roles per node type**: `login`, `gpu_compute`, `cpu_compute`, `storage_client`.
- **Rolling changes with `serial`.** Change a few nodes at a time, stop on failure.
- **Drain before change, resume after check.**

```yaml
- hosts: gpu_compute
  serial: "5%"
  max_fail_percentage: 0
  pre_tasks:
    - name: Drain node in Slurm (lets running jobs finish)
      command: scontrol update nodename={{ inventory_hostname_short }} state=drain reason="ansible: driver update"
      delegate_to: "{{ slurm_controller }}"
    - name: Wait until no jobs remain
      command: squeue -h -w {{ inventory_hostname_short }}
      register: jobs
      until: jobs.stdout == ""
      retries: 360
      delay: 60
      delegate_to: "{{ slurm_controller }}"
  roles:
    - nvidia_driver
  post_tasks:
    - name: Health check must pass
      command: /usr/local/sbin/node-health.sh
    - name: Return to service
      command: scontrol update nodename={{ inventory_hostname_short }} state=resume
      delegate_to: "{{ slurm_controller }}"
```

- `--check --diff` before every real run.
- Keep playbooks in git; changes go through review like code.

## Infrastructure as code for cloud bursting

When on-prem capacity runs out, some sites burst to cloud.

- **Terraform** for VPCs, subnets, placement groups, EFA-enabled security groups, FSx for
  Lustre, IAM. State in a remote backend with locking.
- **AWS ParallelCluster** builds a Slurm cluster from a YAML config: head node, queues,
  instance types, min/max counts, shared storage. Compute nodes start on demand and stop
  when idle. It uses Slurm's power-saving hooks (`ResumeProgram`, `SuspendProgram`).
- Hard parts are not the compute: **data gravity** (moving datasets to the cloud; see
  [Data movement](06-data-movement.md)), identity (same UIDs), license servers, and cost
  controls.
- Instance wiring (NVLink, EFA, NUMA) for p4d/p5 is in
  [Inside AWS GPU instances](../notes/11-aws-gpu-instances.md).

## The monitoring stack

```mermaid
flowchart LR
    NE[node_exporter] --> P[(Prometheus<br/>or VictoriaMetrics)]
    DE[dcgm-exporter] --> P
    SE[Slurm exporter] --> P
    IB[IB / RoCE counter exporter] --> P
    LE[Lustre / GPFS exporter<br/>jobstats] --> P
    P --> G[Grafana dashboards]
    P --> AM[Alertmanager] --> O[Pager / chat / ticket]
    J[journald, syslog, dmesg] --> LK[(Loki or ELK)]
    LK --> G
```

| Source | Exporter | What you get |
|---|---|---|
| OS | `node_exporter` | CPU, memory, disk, network, load, filesystem, hwmon temperatures |
| GPU | `dcgm-exporter` (DCGM) | Utilization, SM activity, tensor activity, memory, power, temperature, clocks, ECC, XID, NVLink and PCIe throughput |
| Scheduler | Slurm exporter (several open-source ones) | Nodes per state, pending/running jobs, per-partition and per-account usage |
| Fabric | IB counters via `perfquery` or an InfiniBand exporter; UFM for managed fabrics | Port rate, errors, `PortXmitWait` (congestion), link downs |
| Storage | Lustre exporter, `lctl get_param *.*.job_stats`; GPFS `mmpmon` | Per-job and per-OST/NSD read/write, metadata ops |
| Logs | promtail/Fluent Bit → Loki or Elasticsearch | XIDs, OOM kills, link flaps, Slurm daemon errors |

**Join metrics to jobs.** A GPU at 10% utilization is just a number. "Job 812345 by
user X uses 10% of 64 GPUs for 6 hours" is something you can act on. Ways to do it:
DCGM job statistics, Slurm prolog/epilog writing a job-ID label to a file the exporter
reads, or Lustre jobstats keyed by `SLURM_JOB_ID`.

Note that `utilization.gpu` in `nvidia-smi` only means "a kernel was running", not how
busy the SMs were. Use DCGM's `DCGM_FI_PROF_SM_ACTIVE` and
`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` for real efficiency.

## Metrics and alert thresholds

Starting points. Tune them to your hardware and noise level.

| Metric | Warn | Page / drain | Why |
|---|---|---|---|
| GPU XID (hardware class: 48, 63/64, 74, 79, 92, 94/95) | any | repeats or 64/79/95 | Hardware fault, see [Linux for HPC](01-linux-for-hpc.md#ecc-and-xid-errors) |
| GPU uncorrectable ECC | any | any | Data may be wrong |
| Row remap pending | any | remap failure | Reset to apply; failure means RMA |
| GPU temperature | near vendor slowdown temp | at slowdown temp | Thermal throttling slows the whole synchronous job |
| GPU clocks throttled (power/thermal) | sustained | — | One slow GPU sets the pace of an all-reduce |
| NVLink errors / inactive links | rising | link down | Collectives fall back or slow down |
| IB port state | — | not Active | Node cannot run multi-node jobs |
| IB symbol / link-error counters | rising | rapidly rising | Bad cable or transceiver |
| IB `PortXmitWait` | high | — | Congestion; check routing and job placement |
| Node memory | >90% | OOM killer active | Job death |
| Local disk / `/tmp` | >80% | >95% | Jobs fail writing checkpoints or caches |
| Parallel FS fill | >80% | >90% | Lustre/GPFS performance drops near full |
| Slurm nodes DOWN/DRAIN | >2% of partition | >5% | Capacity loss |
| Pending jobs with resources free | sustained | — | Scheduler or config problem |
| Clock offset | >10 ms | >1 s | munge and logs break |

Alert on symptoms users feel (nodes down, jobs failing, filesystem slow) and on leading
indicators (rising error counters). Avoid paging on things that self-heal.

## Health checks

Run checks at three points: periodically, before a job, and after a job.

| Mechanism | When | What it does |
|---|---|---|
| **NHC** (LBNL Node Health Check) | `HealthCheckProgram` in `slurm.conf`, every `HealthCheckInterval` seconds | Rules file checks mounts, processes, hardware counts, free memory; drains the node with a reason on failure |
| **Slurm `Prolog`** | Before each job on each node | Quick checks (GPU count, no stray processes, filesystem reachable); a non-zero exit drains the node and requeues the job |
| **Slurm `Epilog`** | After each job | Kill leftovers, clear `/tmp`, reset GPU state, check for new XIDs during the job |
| **DCGM diagnostics** | `dcgmi diag -r 1` (seconds), `-r 2` (minutes), `-r 3`/`-r 4` (long stress, burn-in) | Software, PCIe, memory, NVLink, stress tests |
| **NCCL tests** | Burn-in, after fabric changes, nightly on idle nodes | `all_reduce_perf` across nodes; compare bus bandwidth to the known baseline |

Keep prolog fast (a few seconds). Long tests belong in burn-in or idle-time sweeps.

A minimal NHC rule set:

```text
* || check_fs_mount_rw -f /scratch
* || check_fs_mount_rw -f /home
* || check_ps_service -u root -S munge
* || check_hw_physmem_free 1GB
gpu* || check_nv_healthmon
gpu* || check_cmd_output -m '/^8$/' -e 'nvidia-smi --query-gpu=name --format=csv,noheader | wc -l'
gpu* || check_hw_ib 400
```

## Node lifecycle

1. **Racking and discovery.** BMC gets an address; provisioning learns the MAC; asset
   record created.
2. **Firmware baseline.** BIOS, BMC, GPU VBIOS, NVSwitch, NIC, SSD firmware to the
   approved versions. Same BIOS settings everywhere (SMT, NUMA, power profile, PCIe ACS).
3. **Burn-in.** Long DCGM diag (`-r 3` or `-r 4`), memory test, CPU stress (HPL or
   `stress-ng`), disk test (`fio`), and NCCL tests within the node and with neighbours.
   Many failures show up in the first days ("infant mortality").
4. **Acceptance.** Results within a few percent of the fleet baseline: HPL, NCCL bus
   bandwidth, storage throughput. Record them; they become the reference for later.
5. **In service.** Health checks and monitoring as above.
6. **Drain on fault** with a reason that encodes the problem (`xid79 gpu3`, `ib down`).
   Jobs finish or are requeued.
7. **Repair.** Reset, reseat, replace cable, reflash. Then **back to burn-in**, not
   straight back to users.
8. **RMA** if the vendor diagnostic confirms a hardware fault. Keep spares on site for
   GPUs, NICs, cables, PSUs.
9. **Decommission.** Wipe disks, remove from inventory, monitoring and DNS.

Track every node's history (tickets, reasons, parts swapped). A node that fails three
times is a node to replace, even if each test passes.

### Firmware and driver rollouts

- Test on a **canary** set (a few nodes, ideally one of each hardware type) running real
  user workloads for a day or more.
- Then roll out in waves (e.g. 5%, 25%, 100%), with drain-before-change.
- Keep the previous image bootable so rollback is a reboot.
- **Change management**: a ticket with what, why, risk, test plan, rollback plan and
  maintenance window. Announce to researchers. Large changes go in scheduled maintenance
  with a Slurm reservation (`scontrol create reservation ... flags=maint`) so no new jobs
  land on the nodes.

## Writing tooling

The posting asks for Python, Bash and C or C++. A rough split:

- **Bash**: glue, health checks, prolog/epilog. Short, `set -euo pipefail`, exit codes
  that mean something.
- **Python**: parsing, APIs (Slurm REST, Prometheus, Redfish), reports, anything over
  ~100 lines.
- **C/C++**: fast data tools, custom exporters for high-rate counters, benchmarks, and
  reading things like `/dev/infiniband` or GPU APIs (NVML) with low overhead.

### Python: flag bad GPUs from nvidia-smi

```python
#!/usr/bin/env python3
"""Flag GPUs that look unhealthy. Exit 1 if any are found (usable from NHC or prolog)."""
import csv
import io
import subprocess
import sys

FIELDS = [
    "index", "name", "temperature.gpu", "power.draw", "clocks.sm",
    "ecc.errors.uncorrected.volatile.total", "retired_pages.pending",
    "clocks_throttle_reasons.hw_slowdown",
]
EXPECTED_GPUS = 8
MAX_TEMP_C = 85


def query():
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(FIELDS)}", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=30,
    ).stdout
    return [dict(zip(FIELDS, (v.strip() for v in row))) for row in csv.reader(io.StringIO(out))]


def problems(gpu):
    p = []
    if gpu["temperature.gpu"].isdigit() and int(gpu["temperature.gpu"]) > MAX_TEMP_C:
        p.append(f"temp {gpu['temperature.gpu']}C")
    ecc = gpu["ecc.errors.uncorrected.volatile.total"]
    if ecc not in ("0", "[N/A]", "N/A"):
        p.append(f"uncorrected ECC {ecc}")
    if gpu["retired_pages.pending"] == "Yes":
        p.append("retired pages pending (reset needed)")
    if gpu["clocks_throttle_reasons.hw_slowdown"] == "Active":
        p.append("HW slowdown active")
    return p


def main():
    try:
        gpus = query()
    except (subprocess.SubprocessError, OSError) as e:
        print(f"nvidia-smi failed: {e}")
        return 1
    bad = 0
    if len(gpus) != EXPECTED_GPUS:
        print(f"expected {EXPECTED_GPUS} GPUs, found {len(gpus)}")
        bad += 1
    for g in gpus:
        for msg in problems(g):
            print(f"GPU {g['index']} ({g['name']}): {msg}")
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
```

Notes: some fields report `[N/A]` on GPUs that do not support them (for example
`retired_pages` on GPUs that use row remapping), so treat N/A as "unknown", not "bad".
Run `nvidia-smi --help-query-gpu` to see field names for your driver.

### Bash: node health check for prolog or NHC

```bash
#!/usr/bin/env bash
# node-health.sh: quick checks; non-zero exit means "do not run jobs here".
set -uo pipefail
fail() { echo "HEALTH FAIL: $*" >&2; status=1; }
status=0

EXPECTED_GPUS=${EXPECTED_GPUS:-8}
IB_RATE=${IB_RATE:-400}

n=$(nvidia-smi -L 2>/dev/null | wc -l)
[[ $n -eq $EXPECTED_GPUS ]] || fail "gpu count $n != $EXPECTED_GPUS"

systemctl is-active --quiet nvidia-fabricmanager || fail "fabricmanager not active"
systemctl is-active --quiet munge || fail "munge not active"

for port in /sys/class/infiniband/*/ports/1; do
    state=$(cut -d' ' -f2 "$port/state")
    rate=$(cut -d' ' -f1 "$port/rate")
    [[ $state == ACTIVE ]] || fail "$(basename "$(dirname "$(dirname "$port")")") state $state"
    [[ $rate -ge $IB_RATE ]] || fail "$(basename "$(dirname "$(dirname "$port")")") rate $rate"
done

for m in /scratch /home; do
    timeout 10 stat -t "$m" >/dev/null 2>&1 || fail "$m not responding"
done

[[ $(ulimit -l) == unlimited ]] || fail "memlock $(ulimit -l)"

if dmesg -T 2>/dev/null | grep -qE 'NVRM: Xid.*: (48|64|74|79|95),'; then
    fail "hardware XID in dmesg"
fi

exit $status
```

`timeout` on filesystem checks matters: a hung Lustre or NFS mount makes `stat` block
forever, and a health check that hangs is worse than one that fails.

### C: when you need it

A C or C++ tool makes sense when a script is too slow or too heavy: sampling NVML at
high rate for power or clock traces, reading IB counters on every port every second
across a large fabric, or a custom I/O benchmark that controls exactly how reads are
issued. Link against `libnvidia-ml` (NVML) for GPU state or `libibverbs`/`libibumad` for
the fabric, and expose results the same way the other exporters do (Prometheus text
format on an HTTP port, or a textfile collector for `node_exporter`).

## Check yourself

1. How would you roll out a new NVIDIA driver to a 400-node GPU partition without
   killing running jobs?

    ??? note "Answer"
        Build a new image or role with the driver, fabric manager and matching
        `nvidia-peermem` pinned together. Test on canary nodes with real workloads.
        Then roll in waves: drain a batch (jobs finish), wait until empty, update,
        reboot, run health checks and a short NCCL test, resume. Keep the old image for
        rollback. Announce it and use a maintenance reservation if it must all happen at
        once.

2. A user says their job is slow, but the GPU utilization dashboard shows 100%. What
   else do you look at?

    ??? note "Answer"
        `utilization.gpu` only says a kernel was resident. Look at DCGM SM active and
        tensor active, clocks and throttle reasons (one throttled GPU slows a
        synchronous job), NVLink and IB throughput, and whether the job is
        waiting in NCCL collectives. Then compare against the user's expected
        throughput, not the utilization number.

3. What is the difference between `HealthCheckProgram`, `Prolog` and `Epilog` in Slurm?

    ??? note "Answer"
        `HealthCheckProgram` runs periodically on every node regardless of jobs (often
        NHC) and drains nodes that fail. `Prolog` runs on each allocated node before a
        job; failure drains the node and requeues the job. `Epilog` runs after the job
        to clean up and catch problems the job caused or uncovered.

4. Why should a repaired node go back through burn-in instead of straight to users?

    ??? note "Answer"
        The repair may not have fixed the root cause, or may have introduced a new
        problem (a bad replacement part, a loose cable, wrong firmware). A node that
        fails during a large job wastes every other node's time in that job too.
        Burn-in catches it cheaply.

5. Image-based vs configuration-managed provisioning: what are the tradeoffs?

    ??? note "Answer"
        Images give identical, versioned nodes and easy rollback but need a rebuild and
        reboot for every change. Config management is flexible and fast for small
        changes but lets drift build up. Most sites put the tightly coupled stack
        (kernel, GPU driver, OFED) in the image and use config management for the rest.

6. What would you alert on for an InfiniBand fabric?

    ??? note "Answer"
        Ports not Active or at the wrong rate (page or drain), rising symbol and
        link-error counters (bad cable or transceiver), link-down counts (flapping), and
        high `PortXmitWait` (congestion). Correlate with job placement before blaming
        hardware for congestion.

7. How do you attribute GPU and storage usage to a specific job?

    ??? note "Answer"
        DCGM job stats or a prolog that labels the GPUs with the job ID for the
        exporter; Lustre jobstats keyed by `SLURM_JOB_ID`; Slurm accounting
        (`sacct`) with TRES usage. Join them in Grafana by job ID and time range.

8. Why must filesystem checks in a health script use a timeout?

    ??? note "Answer"
        A hung NFS or Lustre mount makes `stat` or `ls` block in an uninterruptible
        state. Without a timeout the health check itself hangs, the node never gets
        drained, and Slurm keeps sending jobs to it.

9. When would you write a monitoring tool in C instead of Python?

    ??? note "Answer"
        When sampling rate or overhead matters: high-frequency NVML power or clock
        traces, counters on thousands of fabric ports every second, or a benchmark where
        the tool's own overhead would distort the measurement. For parsing, glue and
        API calls, Python is faster to write and maintain.
