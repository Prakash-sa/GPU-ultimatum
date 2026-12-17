# GPU spec sheets

!!! info "Interactive version"
    An interactive version with bar charts is
    **[on Claude](https://claude.ai/artifact/TMvw41QWkQS1HHFvvfZArN)**.

Data-center GPUs compared on the numbers that decide kernel speed. Specs are vendor
datasheet peaks (dense, no sparsity).

## Datasheets

Each GPU has its own page: chip and unit counts, clocks, every memory level, throughput per
number format, CUDA limits per SM, links and power, MIG profiles, variants, programming notes
and sources.

| Datasheet | Architecture | Memory | Bandwidth | FP64 | FP32 | FP16 tensor, dense | Power |
|---|---|---|---:|---:|---:|---:|---:|
| [T4](gpus/t4.md) | Turing, sm_75 | 16 GB GDDR6 | 320 GB/s | 0.25 | 8.1 | 65 | 70 W |
| [L40S](gpus/l40s.md) | Ada Lovelace, sm_89 | 48 GB GDDR6 | 864 GB/s | ~1.4 | 91.6 | 362 | 350 W |
| [RTX PRO 6000](gpus/rtx-pro-6000.md) | Blackwell, sm_120 | 96 GB GDDR7 | 1,597 GB/s | ~1.9 | 120 | ~500 | 600 W |
| [A100](gpus/a100.md) | Ampere, sm_80 | 40 GB HBM2 / 80 GB HBM2e | 1,555 / 2,039 GB/s | 9.7 | 19.5 | 312 | 400 W |
| [H100](gpus/h100.md) | Hopper, sm_90 | 80 GB HBM3 | 3,350 GB/s | 34 | 67 | 989 | 700 W |
| [H200](gpus/h200.md) | Hopper, sm_90 | 141 GB HBM3e | 4,800 GB/s | 34 | 67 | 990 | 700 W |
| [B200](gpus/b200.md) | Blackwell, sm_100 | 180 GB HBM3e | 7,700 GB/s | 37 | 75 | 2,250 | 1,000 W |
| [MI300X](gpus/mi300x.md) | AMD CDNA 3, gfx942 | 192 GB HBM3 | 5,300 GB/s | 81.7 | 163.4 | 1,307 | 750 W |

Throughput is in TFLOPS. A100, H100 and H200 rows are the SXM parts.

![Bar charts of memory bandwidth, memory capacity, FP64 and FP32 throughput for eight GPUs](assets/img/gpu-datasheets.png)

*The same eight GPUs. FP64 and FP32 are non-tensor rates.*

## Side by side

Five of them in more detail.

| | Tesla T4 | L40S | RTX PRO 6000 Blackwell | A100 SXM4 40 GB | H100 SXM5 80 GB |
|---|---|---|---|---|---|
| **Silicon** | | | | | |
| Architecture | Turing (TU104) | Ada Lovelace (AD102) | Blackwell (GB202) | Ampere (GA100) | Hopper (GH100) |
| Compute capability | sm_75 | sm_89 | sm_120 | sm_80 | sm_90 |
| CUDA cores | 2,560 | 18,176 | 24,064 | 6,912 | 16,896 |
| Tensor cores | 320 (gen 2) | 568 (gen 4) | 752 (gen 5) | 432 (gen 3) | 528 (gen 4) |
| L2 cache | 4 MB | 96 MB | 128 MB | 40 MB | 50 MB |
| **Memory** | | | | | |
| Capacity | 16 GB GDDR6 | 48 GB GDDR6 ECC | **96 GB GDDR7 ECC** | 40 GB HBM2 | 80 GB HBM3 |
| Bandwidth | 320 GB/s | 864 GB/s | 1,597 GB/s | 1,555 GB/s | **3,350 GB/s** |
| **Compute (TFLOPS)** | | | | | |
| FP64 | 0.25 | ~1.4 | ~1.9 | 9.7 | **34** |
| FP64 tensor | — | — | — | 19.5 | **67** |
| FP32 | 8.1 | 91.6 | **~120** | 19.5 | 67 |
| TF32 tensor | — | 183 | 234 | 156 | **495** |
| FP16/BF16 tensor | 65 | 362 | ~500 | 312 | **989** |
| **System** | | | | | |
| Board power | 70 W | 350 W | up to 600 W | 400 W | 700 W |
| Host bus | PCIe 3.0 x16 | PCIe 4.0 x16 | PCIe 5.0 x16 | PCIe 4.0 | PCIe 5.0 |
| GPU–GPU link | none (PCIe) | none (PCIe) | none (PCIe) | NVLink 3 · 600 GB/s | **NVLink 4 · 900 GB/s** |
| MIG partitions | no | no | up to 4 | up to 7 | up to 7 |
| **Cloud and quantum simulation** | | | | | |
| AWS instance | g4dn.xlarge, g4dn.12xlarge (4×) | g6e.2xlarge, g6e.12xlarge (4×) | g7e.2xlarge | p4d.24xlarge (8×) | p5.4xlarge (1×), p5.48xlarge (8×) |
| Statevector ceiling, double/single | 29 / 30 qubits | 31 / 32 qubits | **32 / 33 qubits** | 31 / 32 qubits | **32 / 33 qubits** |
| Supported by cuStateVec | yes | yes | yes (CUDA ≥ 12.8) | yes | yes |

How these GPUs are wired inside each AWS instance (NVLink, NVSwitch, PCIe, CPUs, EFA) is
drawn on [Inside AWS GPU instances](notes/11-aws-gpu-instances.md).

## Memory bandwidth

![Bar charts of memory bandwidth and FP64 throughput](assets/img/spec-bars.png)

*Memory bandwidth (left) and FP64 throughput (right) from the datasheets.*

Stencils, LBM steps and statevector updates are all bandwidth-bound, so bandwidth is
the spec that best predicts their speed.

| GPU | GB/s | Relative to H100 |
|---|---:|---|
| T4 | 320 | `█` 9.6% |
| L40S | 864 | `███` 25.8% |
| RTX PRO 6000 | 1,597 | `█████` 47.7% |
| A100 40 GB | 1,555 | `█████` 46.4% |
| H100 SXM | 3,350 | `██████████` 100% |

## FP64 throughput

The T4, L40S and RTX PRO 6000 run FP64 at 1/32 to 1/64 of FP32. A100 and H100 run
FP64 at half of FP32, the usual ratio for HPC parts. Keep this in mind for any double-precision scientific code. The
figures below are non-tensor.

| GPU | TFLOPS | Relative to H100 |
|---|---:|---|
| T4 | 0.25 | 0.7% |
| L40S | ~1.4 | 4.2% |
| RTX PRO 6000 | ~1.9 | 5.6% |
| A100 40 GB | 9.7 | `███` 28.5% |
| H100 SXM | 34 | `██████████` 100% |

## Per GPU

### NVIDIA Tesla T4

[Full datasheet](gpus/t4.md)

- **Instance:** g4dn.xlarge · g4dn.12xlarge (4× T4)
- **Memory:** 16 GB GDDR6 · 320 GB/s
- **Arch:** Turing, sm_75

The cheapest card to get, especially on spot, and good for development and for
validating kernels. It has the least memory, so it is the first to run out of room
for a statevector or a large grid. FP64 is very slow.

### NVIDIA L40S

[Full datasheet](gpus/l40s.md)

- **Instance:** g6e.2xlarge · g6e.12xlarge (4× L40S)
- **Memory:** 48 GB GDDR6 · 864 GB/s (~46 GB usable)
- **Arch:** Ada Lovelace, sm_89

Strong FP32 and tensor throughput at moderate bandwidth. A good fit for FP32 and
mixed-precision work; weak for FP64. Multi-GPU instances can be hard to get in some
regions.

### RTX PRO 6000 Blackwell Server Edition

[Full datasheet](gpus/rtx-pro-6000.md)

- **Instance:** g7e.2xlarge
- **Memory:** 96 GB GDDR7 ECC · 1,597 GB/s
- **Arch:** Blackwell, sm_120 (needs CUDA ≥ 12.8)

It has more memory than any other card here, so it fits the largest statevector on
a single card. Its bandwidth is close to the A100's, but its FP64 is much lower.

### NVIDIA A100

[Full datasheet](gpus/a100.md)

- **Instance:** p4d.24xlarge (8× A100 40 GB, EFA 4×100 Gb); p4de.24xlarge for the
  80 GB part
- **Memory:** 40 GB HBM2 · 1,555 GB/s (80 GB variant: HBM2e · 2,039 GB/s)
- **Arch:** Ampere, sm_80

- FP64 at half the FP32 rate (9.7 TFLOPS, 19.5 on tensor cores), about 5× the RTX PRO 6000.
- NVLink 3 between GPUs on p4d.
- Its bandwidth is close to the RTX PRO 6000's, so expect similar times for
  bandwidth-bound kernels.

### NVIDIA H100

[Full datasheet](gpus/h100.md)

- **Instance:** p5.4xlarge (1×) · p5.48xlarge (8×)
- **Memory:** 80 GB HBM3 · 3,350 GB/s
- **Arch:** Hopper, sm_90

- About 2.1× the RTX PRO 6000's bandwidth, the biggest lever for a bandwidth-bound
  kernel.
- FP64 at half the FP32 rate (34 TFLOPS, 67 on tensor cores).
- NVLink 4 at 900 GB/s between GPUs. The PCIe-only cards above use PCIe for halo
  exchange and collectives instead.
- The PCIe H100 is a different part: 2.0 TB/s HBM2e, 26 TFLOPS FP64, 350 W.

## Notes on the numbers

- All compute figures are vendor peaks without sparsity. "~" marks a figure derived
  from the FP64:FP32 ratio or rounded from the datasheet. "—" means the datasheet
  gives no figure, or the format isn't a headline spec for that part.
- Statevector ceiling = the largest $W$ such that the statevector fits in 85% of
  device memory. A double statevector takes $2^W \times 16$ bytes and a single one
  $2^W \times 8$ bytes.
- Prices are left out because they vary by region and spot market.
