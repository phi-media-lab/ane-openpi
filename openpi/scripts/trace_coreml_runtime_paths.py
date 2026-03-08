import dataclasses
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time
import uuid
from typing import Literal

import tyro


@dataclasses.dataclass(frozen=True)
class Args:
    model_path: str
    compute_unit: Literal["cpu_only", "cpu_and_ne"] = "cpu_only"
    timeout_sec: int = 90
    output_json: str = "artifacts/runtime_trace/trace_summary.json"
    trace_cache_root: str = str(pathlib.Path.home() / "Library" / "Caches")
    trace_tmp_root: str = os.environ.get("TMPDIR", "/tmp")
    max_matches: int = 200


def _write_json(path: pathlib.Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _find_recent_paths(root: pathlib.Path, marker: pathlib.Path, *, token: str, max_matches: int) -> list[dict[str, object]]:
    if not root.exists():
        return []

    try:
        proc = subprocess.run(
            ["find", str(root), "-newer", str(marker), "-print"],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        return []

    paths = []
    for line in proc.stdout.splitlines():
        path = pathlib.Path(line)
        if token not in path.name and token not in str(path):
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        paths.append(
            {
                "path": str(path),
                "is_dir": path.is_dir(),
                "size_bytes": stat.st_size,
                "mtime": stat.st_mtime,
            }
        )

    paths.sort(key=lambda item: (item["mtime"], item["size_bytes"]), reverse=True)
    return paths[:max_matches]


def _run_load(model_path: pathlib.Path, compute_unit: str, timeout_sec: int) -> dict[str, object]:
    child_code = f"""
import json
import pathlib
import time
import coremltools as ct

model_path = pathlib.Path({str(model_path)!r})
compute_unit = {compute_unit!r}
mapping = {{
    "cpu_only": ct.ComputeUnit.CPU_ONLY,
    "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
}}
start = time.perf_counter()
mlmodel = ct.models.MLModel(str(model_path), compute_units=mapping[compute_unit])
elapsed = time.perf_counter() - start
print(json.dumps({{
    "stage": "after_load",
    "load_sec": elapsed,
    "inputs": [spec.name for spec in mlmodel.get_spec().description.input],
    "outputs": [spec.name for spec in mlmodel.get_spec().description.output],
}}, indent=2))
"""

    start = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    status = "completed"
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        status = "timeout"
        proc.send_signal(signal.SIGTERM)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
    elapsed = time.perf_counter() - start
    if status != "timeout" and proc.returncode != 0:
        status = "failed"
    return {
        "status": status,
        "elapsed_sec": round(elapsed, 6),
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
    }


def main(args: Args) -> None:
    model_path = pathlib.Path(args.model_path).resolve()
    output_path = pathlib.Path(args.output_json).resolve()
    trace_dir = output_path.parent
    trace_dir.mkdir(parents=True, exist_ok=True)

    token = uuid.uuid4().hex[:12]
    unique_model_path = trace_dir / f"{model_path.stem}_{token}{model_path.suffix}"
    if unique_model_path.exists() or unique_model_path.is_symlink():
        unique_model_path.unlink()
    unique_model_path.symlink_to(model_path, target_is_directory=True)

    marker = trace_dir / f"marker_{token}"
    marker.write_text(token)

    cache_root = pathlib.Path(args.trace_cache_root).expanduser().resolve()
    tmp_root = pathlib.Path(args.trace_tmp_root).expanduser().resolve()

    summary: dict[str, object] = {
        "model_path": str(model_path),
        "unique_model_path": str(unique_model_path),
        "compute_unit": args.compute_unit,
        "timeout_sec": args.timeout_sec,
        "token": token,
        "trace_cache_root": str(cache_root),
        "trace_tmp_root": str(tmp_root),
    }
    _write_json(output_path, summary)

    run = _run_load(unique_model_path, args.compute_unit, args.timeout_sec)
    summary["run"] = run
    _write_json(output_path, summary)

    summary["tmp_matches"] = _find_recent_paths(tmp_root, marker, token=token, max_matches=args.max_matches)
    summary["cache_matches"] = _find_recent_paths(cache_root, marker, token=token, max_matches=args.max_matches)

    if not summary["cache_matches"]:
        # Fallback: collect newly modified e5rt paths even if they do not include the token.
        summary["cache_e5rt_recent"] = _find_recent_paths(
            cache_root,
            marker,
            token="com.apple.e5rt",
            max_matches=args.max_matches,
        )

    _write_json(output_path, summary)
    print(json.dumps(summary, indent=2))

    try:
        unique_model_path.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main(tyro.cli(Args))
