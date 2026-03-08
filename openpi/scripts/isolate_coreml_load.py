import dataclasses
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
from typing import Literal

import tyro


E5RT_RELATIVE_CACHE = pathlib.Path("Library") / "Caches" / "org.python.python" / "com.apple.e5rt.e5bundlecache"


@dataclasses.dataclass(frozen=True)
class Args:
    model_path: str
    compute_units: tuple[Literal["cpu_only", "cpu_and_ne"], ...] = ("cpu_only", "cpu_and_ne")
    base_home_dir: str = "artifacts/runtime_isolation"
    timeout_sec: int = 120
    output_json: str = "artifacts/runtime_isolation/isolation_summary.json"


@dataclasses.dataclass(frozen=True)
class ChildArgs:
    model_path: str
    compute_unit: Literal["cpu_only", "cpu_and_ne"]
    output_json: str


def _dir_size_bytes(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _write_json(path: pathlib.Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _compute_unit(name: str):
    import coremltools as ct

    return {
        "cpu_only": ct.ComputeUnit.CPU_ONLY,
        "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
    }[name]


def _run_child(args: ChildArgs) -> None:
    cache_dir = pathlib.Path.home() / E5RT_RELATIVE_CACHE
    output_path = pathlib.Path(args.output_json)
    payload: dict[str, object] = {
        "model_path": str(pathlib.Path(args.model_path).resolve()),
        "compute_unit": args.compute_unit,
        "home": str(pathlib.Path.home()),
        "cache_dir": str(cache_dir),
        "cache_bytes_before": _dir_size_bytes(cache_dir),
        "stage": "before_load",
    }
    _write_json(output_path, payload)

    import coremltools as ct

    start = time.perf_counter()
    mlmodel = ct.models.MLModel(args.model_path, compute_units=_compute_unit(args.compute_unit))
    load_sec = time.perf_counter() - start
    payload["stage"] = "after_load"
    payload["load_sec"] = round(load_sec, 6)
    payload["cache_bytes_after_load"] = _dir_size_bytes(cache_dir)
    payload["inputs"] = [spec.name for spec in mlmodel.get_spec().description.input]
    payload["outputs"] = [spec.name for spec in mlmodel.get_spec().description.output]
    _write_json(output_path, payload)
    print(json.dumps(payload, indent=2))


def _run_parent(args: Args) -> None:
    model_path = pathlib.Path(args.model_path).resolve()
    base_home = pathlib.Path(args.base_home_dir).resolve()
    summary: dict[str, object] = {
        "model_path": str(model_path),
        "timeout_sec": args.timeout_sec,
        "runs": [],
    }

    for index, compute_unit in enumerate(args.compute_units):
        run_home = base_home / f"{compute_unit}_run_{index:02d}"
        child_json = run_home / "result.json"
        env = os.environ.copy()
        env["HOME"] = str(run_home)
        run_home.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            __file__,
            "child",
            "--model-path",
            str(model_path),
            "--compute-unit",
            compute_unit,
            "--output-json",
            str(child_json),
        ]
        start = time.perf_counter()
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            stdout, stderr = proc.communicate(timeout=args.timeout_sec)
            status = "completed" if proc.returncode == 0 else "failed"
        except subprocess.TimeoutExpired:
            proc.send_signal(signal.SIGTERM)
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
            status = "timeout"
        elapsed_sec = time.perf_counter() - start

        result: dict[str, object] = {
            "compute_unit": compute_unit,
            "status": status,
            "elapsed_sec": round(elapsed_sec, 6),
            "home": str(run_home),
            "result_json": str(child_json),
        }
        if stdout:
            result["stdout"] = stdout.strip()
        if stderr:
            result["stderr"] = stderr.strip()
        if child_json.exists():
            result["partial"] = json.loads(child_json.read_text())
        summary["runs"].append(result)
        _write_json(pathlib.Path(args.output_json), summary)
        print(json.dumps(result, indent=2))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        sys.argv.pop(1)
        cli_args = tyro.cli(ChildArgs)
        _run_child(cli_args)
        return
    cli_args = tyro.cli(Args)
    _run_parent(cli_args)


if __name__ == "__main__":
    main()
