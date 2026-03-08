import dataclasses
import json
import pathlib
import signal
import subprocess
import sys
import time
from typing import Literal

import tyro


@dataclasses.dataclass(frozen=True)
class Args:
    compiled_model_path: str
    compute_unit: Literal["cpu_only", "cpu_and_ne"] = "cpu_and_ne"
    timeout_sec: int = 180
    poll_interval_sec: float = 2.0
    output_json: str = "artifacts/runtime_compiled/compiled_load_pressure.json"


def _write_json(path: pathlib.Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _run_capture(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return proc.stdout.strip()
    except subprocess.CalledProcessError as exc:
        return exc.stdout.strip() or exc.stderr.strip()


def _ps_snapshot(pid: int) -> dict[str, object] | None:
    raw = _run_capture(["ps", "-o", "pid=,ppid=,state=,etime=,rss=,vsz=,command=", "-p", str(pid)])
    if not raw:
        return None
    return {"raw": raw}


def _vm_stat_snapshot() -> dict[str, object]:
    raw = _run_capture(["vm_stat"])
    lines = raw.splitlines()
    head = lines[:20]
    parsed: dict[str, object] = {"raw_head": head}
    for line in lines[1:]:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().rstrip(".")
        value = value.replace(".", "")
        value = value.replace(",", "")
        if value.isdigit():
            parsed[key.strip()] = int(value)
    return parsed


def _swap_snapshot() -> dict[str, object]:
    raw = _run_capture(["sysctl", "vm.swapusage"])
    return {"raw": raw}


def _memory_pressure_snapshot() -> dict[str, object]:
    raw = _run_capture(["memory_pressure", "-Q"])
    return {"raw": raw}


def _run_child(compiled_model_path: pathlib.Path, compute_unit: str) -> subprocess.Popen[str]:
    child_code = f"""
import json
import pathlib
import time
import coremltools as ct

compiled_model_path = pathlib.Path({str(compiled_model_path)!r})
compute_unit = {compute_unit!r}
mapping = {{
    "cpu_only": ct.ComputeUnit.CPU_ONLY,
    "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
}}

payload = {{
    "compiled_model_path": str(compiled_model_path),
    "compute_unit": compute_unit,
    "stage": "before_load",
}}
print(json.dumps(payload))
start = time.perf_counter()
ct.models.CompiledMLModel(str(compiled_model_path), compute_units=mapping[compute_unit])
payload["stage"] = "after_load"
payload["load_sec"] = time.perf_counter() - start
print(json.dumps(payload))
"""
    return subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def main(args: Args) -> None:
    compiled_model_path = pathlib.Path(args.compiled_model_path).resolve()
    output_path = pathlib.Path(args.output_json).resolve()

    summary: dict[str, object] = {
        "compiled_model_path": str(compiled_model_path),
        "compute_unit": args.compute_unit,
        "timeout_sec": args.timeout_sec,
        "poll_interval_sec": args.poll_interval_sec,
        "snapshots": [],
    }
    _write_json(output_path, summary)

    proc = _run_child(compiled_model_path, args.compute_unit)
    start = time.perf_counter()
    status = "running"
    stdout = ""
    stderr = ""

    while True:
        elapsed = time.perf_counter() - start
        snapshots = summary["snapshots"]
        assert isinstance(snapshots, list)
        snapshots.append(
            {
                "elapsed_sec": round(elapsed, 3),
                "ps": _ps_snapshot(proc.pid),
                "vm_stat": _vm_stat_snapshot(),
                "swap": _swap_snapshot(),
                "memory_pressure": _memory_pressure_snapshot(),
            }
        )
        _write_json(output_path, summary)

        if proc.poll() is not None:
            stdout, stderr = proc.communicate()
            status = "completed" if proc.returncode == 0 else "failed"
            break
        if elapsed >= args.timeout_sec:
            proc.send_signal(signal.SIGTERM)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
            status = "timeout"
            break
        time.sleep(args.poll_interval_sec)

    summary["run"] = {
        "status": status,
        "elapsed_sec": round(time.perf_counter() - start, 6),
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
    }
    _write_json(output_path, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))
