"""
Domain-decomposition policy: how many devices one grid is split across.

The devices are JAX's local devices: the GPUs when JAX sees any, else the
virtual CPU devices of FFTJAX_CPU_DEVICES (utils.precision). Solvers called
with ``n_devices=None`` follow the policy set here; set it once per process,
before the first solve (jitted solvers resolve it at trace time).
"""

from math import prod

import jax

# auto only: guards tiny grids, where the slab exchange costs more than it
# saves. Measured on CPU: 2 devices still win at 32^2 (512 voxels each), 8 at
# 104^2 (benchmark/benchmark_elastic_scaling.py).
MIN_VOXELS_PER_DEVICE = 512

_decompose: str | int = "auto"


def _parse(decompose) -> str | int:
    if decompose is None or str(decompose).strip().lower() == "auto":
        return "auto"
    if decompose is False or str(decompose).strip().lower() in ("off", "false", "none"):
        return 1
    value = int(decompose)
    if value < 1:
        raise ValueError(f"decompose must be 'auto', 'off' or a device count >= 1, got {decompose!r}")
    return value


def set_decomposition(decompose="auto") -> None:
    """
    ``"auto"``: all local devices, at least MIN_VOXELS_PER_DEVICE each;
    ``"off"``: single device; N: at most N devices.
    """
    global _decompose
    _decompose = _parse(decompose)


def device_cap(n: tuple[int, ...]) -> int:
    """Most devices the policy allows for grid ``n`` (divisibility not checked)."""
    available = jax.local_device_count()
    if _decompose == "auto":
        return max(1, min(available, prod(n) // MIN_VOXELS_PER_DEVICE))
    return min(available, int(_decompose))


def device_limit() -> int:
    """Most devices the policy allows, whatever the grid: all local ones under
    auto, else at most N (solvers.batch spreads independent solves over them)."""
    available = jax.local_device_count()
    return available if _decompose == "auto" else min(available, int(_decompose))


def grid_multiple() -> int:
    """What Nx, Ny should be a multiple of for the policy's full device count."""
    return device_limit()


def describe(n: tuple[int, ...] | None = None) -> str:
    """One line: backend, device count, policy and, given ``n``, the split used."""
    from fftjax.operators.fft_distributed import choose_device_count

    backend = jax.default_backend()
    available = jax.local_device_count()
    kind = " virtual" if backend == "cpu" and available > 1 else ""
    policy = "off" if _decompose == 1 else _decompose
    line = f"{backend} x{available}{kind}, decompose={policy}"
    if n is not None:
        used = choose_device_count(n)
        line += f": grid {'x'.join(map(str, n))} split in {used}"
        cap = device_cap(n)
        if used < cap:
            line += f" (Nx, Ny not divisible by {cap}: generate with grid_multiple {cap})"
    return line


def configure_devices(cfg: dict, n: tuple[int, ...] | None = None) -> str:
    """Apply a config's ``devices: {decompose: auto|off|N}`` block; returns ``describe(n)``."""
    set_decomposition((cfg.get("devices") or {}).get("decompose", "auto"))
    return describe(n)


def machine_name() -> str:
    """Hardware label for benchmark results: accelerator kind, else the CPU model."""
    import platform
    import subprocess

    device = jax.devices()[0]
    if device.platform != "cpu":
        return f"{device.device_kind} x{jax.device_count()}"
    if platform.system() == "Darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if out.stdout.strip():
            return out.stdout.strip()
    try:
        with open("/proc/cpuinfo") as f:
            model = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), None)
        with open("/proc/version") as f:
            wsl = "microsoft" in f.read().lower()
        if model:
            return f"{model} (WSL2)" if wsl else model
    except OSError:
        pass
    return platform.processor() or platform.machine()
