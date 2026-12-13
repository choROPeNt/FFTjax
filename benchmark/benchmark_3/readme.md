# Benchmark 3: TexGen weave elastic solves

`elastic_solve.py` runs `problems.elastic.solve_elastic` on every `*.vtu` TexGen export in a
directory (smallest first). Each file carries a per-voxel yarn orientation (`YarnTangent` or
`Orientation`) that orients the transversely isotropic yarn phase in the epoxy matrix. Material
constants and the load case are `MATRIX`, `YARN` and `EPS_BAR` at the top of the script
(illustrative carbon/epoxy, yarn at fibre volume fraction 0.75). The `.vtu` data is not in the repo:
`texgen_creation.py` regenerates it (2-layer nested plain weave, needs TexGen's Python bindings).
`estimate_memory.py` gives each solver's device memory at a target grid without running a solve.

```bash
python benchmark/benchmark_3/elastic_solve.py --data-dir data/benchmark_3
python benchmark/benchmark_3/elastic_solve.py --data-dir data/benchmark_3 --solvers ls_rotated --max-voxels 1200000
slurm/submit.sh benchmark/benchmark_3/benchmark_3.slurm
```

Solvers: `ls_rotated`, `ls_standard`, `displacement`, `galerkin`. Each one splits the grid over
all local devices (x-slabs, nothing gathered on one device). The device count must divide Nx and
Ny; the `n_devices_pmap` field reports how many devices a run used.

## Slurm runs (`benchmark_3.slurm`)

| Run | Grids | Devices |
|---|---|---|
| `gpu<N>` | all | all N GPUs of the allocation |
| `cpu` | at most `CPU_MAX_VOXELS` (default 1.2 M: 25² to 200²) | 1 CPU device |
| `cpu_sharded` | same | `CPU_SHARDS` virtual CPU devices (default 5) |

`CPU=0` skips the CPU runs. At the end, all runs are merged into `scaling.csv`: per solver, grid
and run, the compile and solve time, the device memory and the convergence flag.

## Output

`<out>/results_<date>.json` and a printed table per run, with one row per (file, solver):

- `jit_time_s` / `solve_time_s`: each pair is solved twice. The first time includes XLA
  compilation; the second is the steady-state solve.
- `host_peak_rss_mb`: every pair runs in its own subprocess, so this is a true per-run peak and
  the GPU allocator starts clean.
- `problem_device_mb`: GPU memory the solve needs above the fixed CUDA runtime cost, which is
  measured after a warm-up as `baseline_device_mb`. This is the number to report.
  - `bytes_per_voxel` divides it by the voxel count.
  - `max_voxels_at_limit` extrapolates it to the allocator limit
    (`XLA_PYTHON_CLIENT_MEM_FRACTION` × device memory).
  - A `<=` prefix means only an upper bound is known.
  - On out-of-memory, the failure line shows XLA's "trying to allocate" request.
- `E_eff_MPa`: homogenized modulus at `LOADED_COMPONENT` (default 11). It is constrained, because
  the boundary conditions prescribe strain only.

`--write-fields` also writes the solved fields to `<stem>.h5` / `.xdmf` for ParaView: phase, yarn
index, orientation, strain, stress, von Mises and displacement. It is off by default, because the
write costs time and memory on top of the solve.
