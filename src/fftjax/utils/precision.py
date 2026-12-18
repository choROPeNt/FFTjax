"""
JAX precision and memory setup, applied on import. Import it first in every
entry-point module, before ``import jax``:

    import fftjax.utils.precision  # noqa: F401

- loads ``.env`` from the working directory, then from the root of a source
  checkout (shell variables win; see ``.env.example``)
- float64 on CPU/GPU (the CG solvers assume it), float32 on TPU (no native
  float64); an explicit JAX_ENABLE_X64 is respected
- no GPU memory preallocation; cap growth with XLA_PYTHON_CLIENT_MEM_FRACTION
  (a fraction of device memory, not bytes)
- FFTJAX_CPU_DEVICES=auto|N: virtual CPU devices for the domain decomposition
  (default auto: largest power of two <= min(8, CPU count)); ignored when
  GPUs are visible, since JAX then runs on those (see utils.devices)
"""
import os
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimal KEY=VALUE loader: setdefault only, skips comments and blanks, strips quotes."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key:
            os.environ.setdefault(key, value)


# The working directory covers an installed package (no checkout above it); the
# first file to set a key wins.
for _env in dict.fromkeys((Path.cwd() / ".env", Path(__file__).resolve().parents[3] / ".env")):
    _load_dotenv(_env)

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _cpu_device_count(value: str) -> int:
    """FFTJAX_CPU_DEVICES -> device count; auto = largest power of two <= min(8, CPUs)."""
    if value.strip().lower() != "auto":
        return max(1, int(value))
    cpus = min(8, os.cpu_count() or 1)
    return 1 << (cpus.bit_length() - 1)


# Split the host CPU into JAX devices so the domain decomposition also runs on
# CPU. Harmless with GPUs: the flag only shapes the CPU platform, and JAX
# defaults to the GPUs. XLA reads it only before jax is first imported.
_cpu_devices = _cpu_device_count(os.environ.get("FFTJAX_CPU_DEVICES", "auto"))
if _cpu_devices > 1 and "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                               + f" --xla_force_host_platform_device_count={_cpu_devices}").strip()

import jax

if "JAX_ENABLE_X64" in os.environ:
    X64_ENABLED = os.environ["JAX_ENABLE_X64"].lower() in ("1", "true")
else:
    X64_ENABLED = jax.default_backend() != "tpu"
    jax.config.update("jax_enable_x64", X64_ENABLED)
