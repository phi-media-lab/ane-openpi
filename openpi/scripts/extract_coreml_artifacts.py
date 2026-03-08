import dataclasses
import hashlib
import json
import pathlib
import shutil
import tempfile
import time

import coremltools as ct
import tyro


def _sha256(path: pathlib.Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _copy_if_exists(src: pathlib.Path, dst: pathlib.Path) -> dict[str, object] | None:
    if not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {
        "source": str(src),
        "copied_to": str(dst),
        "size_bytes": src.stat().st_size,
        "sha256": _sha256(src),
    }


def _copy_matches(base_dir: pathlib.Path, patterns: list[str], dst_root: pathlib.Path) -> list[dict[str, object]]:
    copied: list[dict[str, object]] = []
    seen: set[pathlib.Path] = set()
    for pattern in patterns:
        for src in base_dir.rglob(pattern):
            if not src.is_file() or src in seen:
                continue
            seen.add(src)
            rel = src.relative_to(base_dir)
            dst = dst_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(
                {
                    "source": str(src),
                    "relative_path": str(rel),
                    "copied_to": str(dst),
                    "size_bytes": src.stat().st_size,
                    "sha256": _sha256(src),
                }
            )
    return sorted(copied, key=lambda item: item["relative_path"])


def _describe_spec(model_path: pathlib.Path) -> dict[str, object]:
    mlmodel = ct.models.MLModel(str(model_path), skip_model_load=True)
    spec = mlmodel.get_spec()
    return {
        "inputs": [
            {
                "name": feature.name,
                "shape": list(feature.type.multiArrayType.shape),
            }
            for feature in spec.description.input
        ],
        "outputs": [feature.name for feature in spec.description.output],
    }


@dataclasses.dataclass(frozen=True)
class Args:
    model_path: str
    output_dir: str
    compile_model: bool = True


def main(args: Args) -> None:
    model_path = pathlib.Path(args.model_path).resolve()
    output_dir = pathlib.Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = {
        "model_path": str(model_path),
        "model_name": model_path.name,
        "suffix": model_path.suffix,
        "compile_model": args.compile_model,
    }

    if model_path.suffix in {".mlpackage", ".mlmodel"}:
        results["spec"] = _describe_spec(model_path)

    if model_path.suffix == ".mlpackage":
        src_model = model_path / "Data" / "com.apple.CoreML" / "model.mlmodel"
        src_weight = model_path / "Data" / "com.apple.CoreML" / "weights" / "weight.bin"
        source_dir = output_dir / "source_package"
        source_dir.mkdir(parents=True, exist_ok=True)
        results["source_package"] = {
            "model_mlmodel": _copy_if_exists(src_model, source_dir / "model.mlmodel"),
            "weight_bin": _copy_if_exists(src_weight, source_dir / "weights" / "weight.bin"),
        }

    compiled_dir: pathlib.Path | None = None
    if args.compile_model:
        compile_root = output_dir / "compiled"
        compile_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ct_compile_", dir=str(compile_root)) as tmp_dir:
            destination = pathlib.Path(tmp_dir) / f"{model_path.stem}.mlmodelc"
            start = time.perf_counter()
            compiled_path = pathlib.Path(ct.models.utils.compile_model(str(model_path), str(destination))).resolve()
            compile_sec = time.perf_counter() - start
            compiled_dir = compile_root / compiled_path.name
            if compiled_dir.exists():
                shutil.rmtree(compiled_dir)
            shutil.copytree(compiled_path, compiled_dir)
            results["compiled"] = {
                "compile_sec": round(compile_sec, 6),
                "compiled_model_path": str(compiled_dir),
            }

    if compiled_dir is not None:
        extract_dir = output_dir / "compiled_extract"
        patterns = [
            "model.mil",
            "coremldata.bin",
            "weight.bin",
            "weights*.bin",
            "*.e5",
            "*.anehash",
            "*.bnnsir",
        ]
        results["compiled_extract"] = _copy_matches(compiled_dir, patterns, extract_dir)

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main(tyro.cli(Args))
