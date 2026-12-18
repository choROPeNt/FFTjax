"""
Where benchmark results go: one folder per machine under the docs' static
data, listed in ``machines.json`` for the Benchmark page's Machine selector.
"""

import json
import os
import platform
import re
from pathlib import Path

from fftjax.utils.devices import machine_name

DOCS_DATA = Path("docs/static/data")


def machine_slug(name: str | None = None) -> str:
    """``"Intel(R) Core(TM) i7-12700K CPU @ 3.60GHz (WSL2)"`` -> ``"intel-core-i7-12700k-wsl2"``."""
    name = name or machine_name()
    name = re.sub(r"\((R|TM)\)|\bCPU\b|@\s*[\d.]+\s*GHz", " ", name, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def machine_label() -> str:
    """Selector label: model, cores, RAM, OS."""
    parts = [machine_name(), f"{os.cpu_count()} cores"]
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
        parts.append(f"{ram:.0f} GiB")
    except (ValueError, OSError, AttributeError):
        pass
    parts.append({"Darwin": "macOS"}.get(platform.system(), platform.system()))
    return " · ".join(parts)


def resolve_out(path: str) -> str:
    """Fill ``{machine}`` in an output path; a path under DOCS_DATA registers the machine."""
    slug = machine_slug()
    out = Path(path.format(machine=slug))
    if DOCS_DATA.resolve() in out.resolve().parents:
        register_machine(slug)
    return str(out)


def register_machine(slug: str) -> None:
    """Add (or relabel) this machine in DOCS_DATA/machines.json."""
    manifest = DOCS_DATA / "machines.json"
    machines = json.loads(manifest.read_text()) if manifest.is_file() else []
    entry = {"slug": slug, "label": machine_label()}
    if any(m["slug"] == slug for m in machines):
        machines = [entry if m["slug"] == slug else m for m in machines]
    else:
        machines.append(entry)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(machines, indent=2, ensure_ascii=False) + "\n")
