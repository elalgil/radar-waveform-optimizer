"""Which machine produced a result (AGENTS.md §3, "Machine of every result").

Why: the team runs experiments on different machines (an Apple M4 and a Windows laptop so far). Our solvers are
time-limited, so the same code reaches different objective values on different machines (E10 vs E11: the M4 has
idle time where the laptop has none). An improvement is only real when both sides of a comparison ran on the
same machine, so every result must say where it ran.

Usage, in any script that writes results:

    from machine import machine_info
    out = {"machine": machine_info(), ...}            # JSON
    print("machine:", machine_tag(), flush=True)      # first line of the log

Each teammate sets the environment variable RADAR_MACHINE once to their machine's ID from the registry in NOTES.md
("Machines"), e.g. `export RADAR_MACHINE=M4` (macOS) or `setx RADAR_MACHINE WIN-I5-120U` (Windows, new shells).
Without it, the ID is "unregistered" and the raw platform data below still identifies the machine afterwards.
No host name or user name is recorded: results are committed to a shared repository.
"""
import os
import platform
import sys


def machine_info():
    """A dict describing this machine and the numeric stack: registry ID, OS, CPU, cores, Python, NumPy, SciPy,
    and the BLAS thread variables (benchmarks must run with 1 thread, AGENTS.md §2)."""
    info = {
        "id": os.environ.get("RADAR_MACHINE", "unregistered"),
        "platform": platform.platform(),
        "arch": platform.machine(),
        "processor": platform.processor() or "",
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                   "VECLIB_MAXIMUM_THREADS")},
    }
    for mod in ("numpy", "scipy"):
        m = sys.modules.get(mod)
        if m is None:
            try:
                m = __import__(mod)
            except ImportError:
                m = None
        info[mod] = getattr(m, "__version__", None)
    return info


def machine_tag():
    """One line for logs: '<ID> (<platform>, <cpu_count> CPUs, 1-thread vars: ...)'."""
    i = machine_info()
    one = all(v == "1" for v in i["threads"].values())
    return f"{i['id']} ({i['platform']}, {i['cpu_count']} CPUs, BLAS threads {'1' if one else 'NOT all 1'})"


if __name__ == "__main__":
    print(machine_tag())
