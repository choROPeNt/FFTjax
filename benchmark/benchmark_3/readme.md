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

Each run solves the whole data set before the next one starts, GPUs first:

| Run | Grids | Devices |
|---|---|---|
| `gpu1` … `gpuN` | all (at most `GPU_MAX_VOXELS`, if set) | n GPUs, n = 1 … N (`GPU_COUNTS`) |
| `cpu1` | at most `CPU_MAX_VOXELS` (default 1.2 M: 25² to 200²) | 1 CPU device |
| `cpu<k>` | same | k = C, 2C … NC virtual CPU devices, C = CPUs per GPU (6) (`CPU_COUNTS`) |

`PAD=1` (default) passes `--pad`: Nx and Ny grow at the high end, with homogenized bulk voxels,
up to a multiple of the run's device count, so every grid splits over all devices. The bulk is
an isotropic third phase: the Hill moduli of matrix and yarn, mixed at the file's yarn volume
fraction. The voxel size stays the same, and `E_eff_MPa` (and the averaged strain and stress) always
cover the file's own voxels only. Padding still changes the periodic cell slightly, so take E_eff from the
unpadded `gpu1`/`cpu1` runs. With `PAD=0`, a device count that does not divide Nx and Ny falls
back to the largest one that does (12 on 200² uses 10). The `split` column shows what a run used,
`n_solved` the padded grid.

The GPU runs also write the solution fields (`<run>/<grid>__<solver>.h5/.xdmf`, ParaView) for
grids up to `WRITE_MAX_VOXELS` (default 1.2 M, `0` for none), outside the timed solve. A
`padding` field marks the added bulk voxels.

`CPU=0` skips the CPU runs. At the end, all runs are merged into `scaling.csv`: per solver, grid
and run, the compile and solve time, the device memory, the convergence flag, and the strong
scaling against the same backend's 1-device run (`gpu1` for the GPU series, `cpu1` for
the CPU series): `speedup` = voxels per second over the 1-device run's (so padding is not
penalized) and `efficiency` = speedup / split. A grid that runs out of
memory on fewer GPUs has no row for that run, and its larger runs show no speed-up.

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
