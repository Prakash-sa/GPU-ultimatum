# NVIDIA RTX PRO 6000 Blackwell Server Edition datasheet

The largest memory of the PCIe cards here: 96 GB of GDDR7. It is Blackwell, but the
graphics branch (`sm_120`), which differs from the B200 (`sm_100`).

[All GPUs side by side](../gpu-spec-sheets.md)

## At a glance

|  |  |
|---|---|
| **Architecture** | Blackwell, GB202, `sm_120` |
| **Memory** | 96 GB GDDR7 ECC, 1,597 GB/s |
| **FP32 / FP64** | 120 / 1.9 † TFLOPS |
| **FP16 tensor** | about 0.5 † PFLOPS dense |
| **GPU-to-GPU** | PCIe only |
| **Power** | up to 600 W |

## Chip and compute units

| Parameter | Value |
|---|---|
| GPU | GB202 |
| Process | TSMC 4N |
| Transistors | 92.2 billion |
| Die size | 750 mm² |
| SMs | 188 † (the full chip has 192) |
| CUDA cores | 24,064 (128 per SM) |
| Tensor cores | 752, 5th gen (4 per SM) |
| RT cores | 188, 4th gen |
| Boost clock | about 2,490 MHz † (from 120 TFLOPS) |

## Memory hierarchy

| Level | Per unit | Whole GPU | Notes |
|---|---|---|---|
| Registers | 256 KB per SM | 48,128 KB | 65,536 32-bit registers per SM, at most 255 per thread |
| L1 / shared memory | 128 KB per SM | 24,064 KB | one pool; up to 100 KB of it as shared memory (99 KB per block) |
| L2 cache | shared by all SMs | 128 MB | the full GB202 amount |
| Device memory | whole GPU | 96 GB | 1,597 GB/s |

### Device memory

| Parameter | Value |
|---|---|
| Type | GDDR7 |
| Capacity | 96 GB |
| Bus width | 512-bit |
| Data rate | 25 Gbps per pin † |
| Bandwidth | 1,597 GB/s |
| ECC | yes |

## Peak throughput

NVIDIA publishes rounded peaks for this card: 1 PFLOPS for FP16, 2 for FP8 and 4 for FP4.
They match the **sparse** column of the Workstation Edition in the whitepaper, so the dense
values here are half of them.

| Format | Dense | With sparsity |
|---|---|---|
| FP64 | 1.9 TFLOPS † | — |
| FP32 | 120 TFLOPS | — |
| TF32 tensor | 234 TFLOPS | not published |
| FP16 / BF16 tensor | about 0.5 PFLOPS † | 1 PFLOPS |
| FP8 tensor | about 1 PFLOPS † | 2 PFLOPS |
| FP4 tensor | about 2 PFLOPS † | 4 PFLOPS |

## CUDA limits per SM

| Limit | Value |
|---|---|
| Resident blocks | 24 |
| Resident warps | 48 |
| Resident threads | 1,536 |
| Registers per thread with every thread slot full † | 42 |
| Max shared memory per block | 99 KB (more than 48 KB needs `cudaFuncSetAttribute`) |
| Max threads per block | 1,024 |
| Constant memory | 64 KB |
| FP32 : FP64 rate | 64 : 1 |

## Links, power and form factor

| Parameter | Value |
|---|---|
| Host link | PCIe 5.0 x16, 128 GB/s both ways |
| NVLink | none |
| MIG | up to 4 instances |
| Board power | up to 600 W, can be capped to 450 W |
| Cooling | passive, needs server airflow |
| Form factor | dual-slot, 4.4 × 10.5 inch |
| Video engines | 4 NVENC, 4 NVDEC, 4 JPEG |
| Display outputs | 4 × DisplayPort 2.1b, off by default |

## MIG profiles

| Profile | Memory | SMs | L2 | Max instances |
|---|---|---|---|---|
| `1g.24gb` | 1/4 | 1/4 | 1/4 | 4 |
| `2g.48gb` | 1/2 | 1/2 | 1/2 | 2 |
| `4g.96gb` | Full | Full | Full | 1 |

Each size also comes in `+gfx` (graphics APIs) and, for the two smaller ones, `+me.all` and
`-me` (all or no media engines) forms.

## Variants

|  | Server Edition | Workstation Edition | Max-Q Workstation |
|---|---|---|---|
| Bandwidth | 1,597 GB/s | 1,792 GB/s | 1,792 GB/s |
| FP32 | 120 TFLOPS | 126 TFLOPS | 109.7 TFLOPS |
| FP16 tensor, dense | about 500 TFLOPS † | 503.8 TFLOPS | 438.9 TFLOPS |
| Boost clock | about 2,490 MHz † | 2,617 MHz | 2,280 MHz |
| Power | up to 600 W | 600 W | 300 W |

## Derived numbers †

Computed from the tables above. They are ceilings, not measurements.

| Quantity | Value | Meaning |
|---|---|---|
| FP32 balance | 75 FLOP per byte | below this intensity an FP32 kernel is memory-bound |
| FP64 balance | 1.2 FLOP per byte | same, for double precision |
| FP16 tensor balance | 313 FLOP per byte | what matrix multiply has to reach through tiling |
| Read all of device memory once | 60 ms | lower bound for one pass over a full card |
| Cached bytes per SM | 697 KB of L2 | 128 MB over 188 SMs |
| Largest statevector, double / single | 32 / 33 qubits | 85% of memory; 16 or 8 bytes per amplitude |

## Programming notes

- Compile with `-arch=sm_120`; needs CUDA 12.8 or newer.
- Do not assume B200 code runs here. `sm_120` has no tensor memory, its shared memory stops at 100 KB per SM and FP64 runs at 1/64 of FP32.
- It has about the same bandwidth as an A100 40 GB with 2.4× the memory and about 6× the FP32 rate. Bandwidth-bound kernels should run at similar speed on both.
- Good for large single-GPU FP32 problems that would need two smaller cards.
- No NVLink: multi-GPU runs share PCIe.

## Where to run it

AWS `g7e.2xlarge` (1×).

## Sources

- [RTX PRO 6000 Blackwell Server Edition](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) (NVIDIA product page)
- [RTX PRO 6000 Server Edition product guide](https://lenovopress.lenovo.com/lp2263.pdf) (Lenovo Press)
- [RTX Blackwell PRO architecture whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf) (NVIDIA; GB202, Workstation and Max-Q editions)
- [CUDA compute capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) (CUDA Programming Guide; per-SM limits)
- [Supported MIG profiles](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html) (NVIDIA MIG User Guide)

Unmarked values are from these documents. † = computed here from published values.
