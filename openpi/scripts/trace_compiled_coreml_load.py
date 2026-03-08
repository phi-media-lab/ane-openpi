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


DEFAULT_CACHE_ROOT = pathlib.Path.home() / "Library" / "Caches" / "org.python.python" / "com.apple.e5rt.e5bundlecache"
DEFAULT_TMP_ROOT = pathlib.Path(os.environ.get("TMPDIR", "/tmp"))


@dataclasses.dataclass(frozen=True)
class Args:
    compiled_model_path: str
    compute_unit: Literal["cpu_only", "cpu_and_ne"] = "cpu_and_ne"
    timeout_sec: int = 90
    poll_interval_sec: float = 2.0
    output_json: str = "artifacts/runtime_compiled/compiled_load_trace.json"
    trace_cache_root: str = str(DEFAULT_CACHE_ROOT)
    trace_tmp_root: str = str(DEFAULT_TMP_ROOT)
    max_recent_paths: int = 200
    snapshot_limit: int = 40


def _write_json(path: pathlib.Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _find_recent_paths(
    root: pathlib.Path,
    marker: pathlib.Path,
    *,
    include_terms: tuple[str, ...],
    max_matches: int,
) -> list[dict[str, object]]:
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

    paths: list[dict[str, object]] = []
    for raw in proc.stdout.splitlines():
        path = pathlib.Path(raw)
        haystack = str(path)
        if include_terms and not any(term in haystack for term in include_terms):
            continue
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        paths.append(
            {
                "path": haystack,
                "is_dir": path.is_dir(),
                "size_bytes": stat.st_size,
                "mtime": stat.st_mtime,
            }
        )
    paths.sort(key=lambda item: (item["mtime"], item["size_bytes"]), reverse=True)
    return paths[:max_matches]


def _ps_snapshot(pid: int) -> dict[str, object] | None:
    try:
        proc = subprocess.run(
            ["ps", "-o", "pid=,ppid=,state=,etime=,rss=,command=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError:
        return None

    line = proc.stdout.strip()
    if not line:
        return None
    return {"raw": line}


def _run_child(
    compiled_model_path: pathlib.Path,
    compute_unit: str,
    child_json: pathlib.Path,
) -> subprocess.Popen[str]:
    child_code = f"""
import json
import pathlib
import time
import coremltools as ct

compiled_model_path = pathlib.Path({str(compiled_model_path)!r})
child_json = pathlib.Path({str(child_json)!r})
compute_unit = {compute_unit!r}
mapping = {{
    "cpu_only": ct.ComputeUnit.CPU_ONLY,
    "cpu_and_ne": ct.ComputeUnit.CPU_AND_NE,
}}

def write(payload):
    child_json.parent.mkdir(parents=True, exist_ok=True)
    child_json.write_text(json.dumps(payload, indent=2) + "\\n")

payload = {{
    "compiled_model_path": str(compiled_model_path),
    "compute_unit": compute_unit,
    "stage": "before_load",
}}
write(payload)
start = time.perf_counter()
model = ct.models.CompiledMLModel(str(compiled_model_path), compute_units=mapping[compute_unit])
payload["stage"] = "after_load"
payload["load_sec"] = time.perf_counter() - start
write(payload)
print(json.dumps(payload, indent=2))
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
    output_path.parent.mkdir(parents=True, exist_ok=True)

    token = uuid.uuid4().hex[:12]
    alias_path = output_path.parent / f"{compiled_model_path.stem}_{token}{compiled_model_path.suffix}"
    if alias_path.exists() or alias_path.is_symlink():
        if alias_path.is_dir() and not alias_path.is_symlink():
            shutil.rmtree(alias_path)
        else:
            alias_path.unlink()
    alias_path.symlink_to(compiled_model_path, target_is_directory=True)

    marker = output_path.parent / f"marker_{token}"
    marker.write_text(token)
    child_json = output_path.parent / f"child_{token}.json"
    cache_root = pathlib.Path(args.trace_cache_root).expanduser().resolve()
    tmp_root = pathlib.Path(args.trace_tmp_root).expanduser().resolve()

    summary: dict[str, object] = {
        "compiled_model_path": str(compiled_model_path),
        "alias_path": str(alias_path),
        "compute_unit": args.compute_unit,
        "timeout_sec": args.timeout_sec,
        "poll_interval_sec": args.poll_interval_sec,
        "trace_cache_root": str(cache_root),
        "trace_tmp_root": str(tmp_root),
        "token": token,
        "snapshots": [],
    }
    _write_json(output_path, summary)

    start = time.perf_counter()
    proc = _run_child(alias_path, args.compute_unit, child_json)

    status = "running"
    stdout = ""
    stderr = ""
    while True:
        elapsed = time.perf_counter() - start
        child_state = None
        if child_json.exists():
            try:
                child_state = json.loads(child_json.read_text())
            except json.JSONDecodeError:
                child_state = {"stage": "json_decode_incomplete"}

        snapshot = {
            "elapsed_sec": round(elapsed, 3),
            "child_state": child_state,
            "ps": _ps_snapshot(proc.pid),
            "cache_recent": _find_recent_paths(
                cache_root,
                marker,
                include_terms=("main_ane", "ane_mil_model", ".e5bundlecache", token),
                max_matches=50,
            ),
            "tmp_recent": _find_recent_paths(
                tmp_root,
                marker,
                include_terms=(token, alias_path.stem, ".mlmodelc"),
                max_matches=50,
            ),
        }
        snapshots = summary["snapshots"]
        assert isinstance(snapshots, list)
        snapshots.append(snapshot)
        if len(snapshots) > args.snapshot_limit:
            del snapshots[0]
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
    if child_json.exists():
        try:
            summary["child_final"] = json.loads(child_json.read_text())
        except json.JSONDecodeError:
            summary["child_final"] = {"stage": "json_decode_incomplete"}
    summary["final_cache_recent"] = _find_recent_paths(
        cache_root,
        marker,
        include_terms=("main_ane", "ane_mil_model", ".e5bundlecache", token),
        max_matches=args.max_recent_paths,
    )
    summary["final_tmp_recent"] = _find_recent_paths(
        tmp_root,
        marker,
        include_terms=(token, alias_path.stem, ".mlmodelc"),
        max_matches=args.max_recent_paths,
    )
    _write_json(output_path, summary)
    print(json.dumps(summary, indent=2))

    try:
        alias_path.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    main(tyro.cli(Args))
