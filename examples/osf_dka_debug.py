"""Run diagnostics for the OSF DKA scripts on Nightingale.

What it prints to the job log is safe to share: stage names, times, memory,
package versions, the error *type*, the code location (file, line, function)
and a hint. Error messages and full tracebacks can quote data values (a date
that failed to parse, a file path with a patient name), so they go only to a
file in protected storage (``--log-dir``), to read on the cluster.

Hangs and time limits: ``faulthandler`` prints where every thread is (code
locations only) when the job gets SIGTERM (Slurm's time limit) or SIGUSR1
(``scancel --signal=USR1 <jobid>`` to check a job that seems stuck).
"""

import contextlib
import faulthandler
import os
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Iterator, Optional

# Exit codes by stage, so a failed job's code says where it failed.
STAGE_EXIT_CODES = {"setup": 10, "dataset": 11, "task": 12, "model": 13, "train": 14,
                    "evaluate": 15}

# (test on the exception, hint). Tested against type name and message, but
# only the hint is printed.
_HINTS = [
    (lambda t, m: "OutOfMemoryError" in t or "CUDA out of memory" in m,
     "GPU out of memory: lower --batch-size, or use a smaller model."),
    (lambda t, m: "MPS backend out of memory" in m,
     "Apple GPU out of memory: lower --batch-size, or close other apps using the GPU."),
    (lambda t, m: "MPS" in m and ("float64" in m or "not currently implemented" in m
                                  or "not supported" in m),
     "An operation isn't supported on Apple's GPU: rerun with --device cpu, or set "
     "PYTORCH_ENABLE_MPS_FALLBACK=1 to run just that operation on the CPU."),
    (lambda t, m: t == "MemoryError",
     "Host out of memory: ask for more with the launcher's --mem, or use fewer --num-workers."),
    (lambda t, m: "Expected 2 unique labels" in m,
     "The training split has only one label (no DKA windows): use a longer "
     "--horizon-days, drop --dev, or check the label counts."),
    (lambda t, m: t in ("ModuleNotFoundError", "ImportError"),
     "Package missing: activate the right conda env and run 'pip install -e .' in ~/PyHealth."),
    (lambda t, m: t == "FileNotFoundError",
     "A file or folder is missing: check the paths in ~/.osf_dka.env and that preparation ran."),
    (lambda t, m: t == "PermissionError",
     "No permission: the cache, log or glucose folder isn't writable by you."),
    (lambda t, m: "to_datetime" in m or "strptime" in m or "conversion from `str`" in m,
     "A timestamp didn't parse: run osf_dka_prepare_glucose.py --config-only and check "
     "the unparsed counts and formats."),
    (lambda t, m: "not found in config" in m or "Table" in m and "not found" in m,
     "A table is missing from the config: rerun with --rebuild, or check the YAML."),
    (lambda t, m: "accepted_views" in m or "No view fits" in m,
     "The model and the task have no view in common: pick another --model."),
    (lambda t, m: t == "OSError" and "No space left" in m,
     "Disk full: free space in the cache folder."),
]


def _log(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def _peak_gb() -> float:
    # ru_maxrss is in KB on Linux, bytes on macOS.
    scale = 1 if sys.platform == "darwin" else 1024
    usage = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return usage * scale / 1e9


class RunDiagnostics:
    """Environment report, timed stages and safe error summaries.

    Args:
        log_dir: Protected folder for full tracebacks. Created if missing.
    """

    def __init__(self, log_dir: Optional[str]) -> None:
        self.log_dir = Path(log_dir) if log_dir else None
        self.run_id = os.environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d-%H%M%S")
        faulthandler.enable()
        for sig in (signal.SIGTERM, signal.SIGUSR1):
            faulthandler.register(sig, chain=sig == signal.SIGTERM)

    def environment(self, check_dirs: dict) -> None:
        """Prints versions, hardware and whether folders exist and are writable."""
        _log("Environment")
        print(f"  python {platform.python_version()} on {platform.node()} ({platform.platform()})")
        for module in ("pyhealth", "polars", "pandas", "numpy", "torch", "narwhals", "litdata"):
            try:
                mod = __import__(module)
                print(f"  {module} {getattr(mod, '__version__', '?')}")
            except Exception as error:  # noqa: BLE001
                print(f"  {module}: not importable ({type(error).__name__})")
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                    text=True, cwd=Path(__file__).parent, timeout=10).stdout.strip()
            print(f"  code commit {commit or 'unknown'}")
        except Exception:  # noqa: BLE001
            pass
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        print(f"  cpus usable: {cpus}")
        for var in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK",
                    "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "CUDA_VISIBLE_DEVICES"):
            if var in os.environ:
                print(f"  {var}={os.environ[var]}")
        try:
            import torch

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    print(f"  gpu {i}: {props.name}, {props.total_memory / 1e9:.0f} GB")
            else:
                if torch.backends.mps.is_available():
                    print("  gpu: Apple Metal (MPS)")
                else:
                    print("  gpu: none visible to torch")
        except Exception as error:  # noqa: BLE001
            print(f"  gpu check failed ({type(error).__name__})")
        for label, path in check_dirs.items():
            if not path:
                continue
            p = Path(path)
            state = "exists" if p.exists() else "MISSING"
            if p.exists():
                state += ", writable" if os.access(p, os.W_OK) else ", read-only"
                if p.is_dir():
                    state += f", {shutil.disk_usage(p).free / 1e9:.0f} GB free"
            print(f"  {label}: {state}")

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Times a stage; on error, prints a safe summary and exits with its code."""
        _log(f"Stage {name}: start")
        start = time.monotonic()
        try:
            yield
        except SystemExit:
            raise
        except BaseException as error:  # noqa: BLE001 - report every failure
            self._report(name, error, time.monotonic() - start)
            raise SystemExit(STAGE_EXIT_CODES.get(name, 1)) from None
        _log(f"Stage {name}: done in {time.monotonic() - start:.0f}s, "
             f"peak memory {_peak_gb():.1f} GB")

    def _report(self, name: str, error: BaseException, elapsed: float) -> None:
        kind = type(error).__name__
        message = str(error)
        frames = traceback.extract_tb(error.__traceback__)
        ours = [f for f in frames if "pyhealth" in f.filename or "examples" in f.filename]
        where = ours[-1] if ours else (frames[-1] if frames else None)
        print("=" * 70, flush=True)
        _log(f"FAILED in stage '{name}' after {elapsed:.0f}s "
             f"(peak memory {_peak_gb():.1f} GB, exit code {STAGE_EXIT_CODES.get(name, 1)})")
        print(f"  error type: {kind}")
        if where is not None:
            print(f"  raised at: {Path(where.filename).name}:{where.lineno} in {where.name}()")
        if frames and where is not frames[-1]:
            last = frames[-1]
            print(f"  innermost: {Path(last.filename).name}:{last.lineno} in {last.name}()")
        print("  call path: " + " > ".join(f"{f.name}()" for f in ours[-6:]))
        for test, hint in _HINTS:
            try:
                if test(kind, message):
                    print(f"  hint: {hint}")
                    break
            except Exception:  # noqa: BLE001
                continue
        else:
            print("  hint: none known; read the full traceback below on the cluster.")
        if self.log_dir is not None:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                path = self.log_dir / f"traceback_{self.run_id}_{name}.txt"
                path.write_text("".join(traceback.format_exception(error)))
                os.chmod(path, 0o640)
                print(f"  full traceback (may quote data; read on the cluster only): {path}")
            except Exception as write_error:  # noqa: BLE001
                print(f"  could not write the traceback file ({type(write_error).__name__})")
        else:
            print("  pass --log-dir to keep the full traceback in protected storage")
        print("=" * 70, flush=True)
