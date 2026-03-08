import dataclasses
import json
import pathlib
import subprocess
import tempfile

from huggingface_hub import hf_hub_download
from huggingface_hub import hf_hub_url
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import tyro

from openpi.shared import observation_io
from openpi.training import config as training_config
from openpi import transforms as _transforms


@dataclasses.dataclass(frozen=True)
class Args:
    config_name: str = "pi0_aloha_sim"
    repo_id: str = "lerobot/aloha_sim_transfer_cube_human"
    parquet_path: str = "data/chunk-000/file-000.parquet"
    video_key: str = "observation.images.top"
    row_index: int = 0
    output_path: str = "artifacts/observations/aloha_sim_row000000.npz"
    metadata_path: str | None = None


def _ensure_paligemma_tokenizer_cached() -> pathlib.Path:
    cache_path = pathlib.Path.home() / ".cache" / "openpi" / "big_vision" / "paligemma_tokenizer.model"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return cache_path

    subprocess.run(
        [
            "curl",
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
            "-o",
            str(cache_path),
        ],
        check=True,
    )
    return cache_path


def _extract_video_frame(video_path: str, frame_index: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmpdir:
        frame_path = pathlib.Path(tmpdir) / "frame.png"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            video_path,
            "-vf",
            f"select=eq(n\\,{frame_index})",
            "-vframes",
            "1",
            str(frame_path),
        ]
        subprocess.run(cmd, check=True)
        image = np.asarray(Image.open(frame_path).convert("RGB"))
    return image


def _download_video(repo_id: str, video_relpath: str) -> pathlib.Path:
    cache_dir = pathlib.Path.home() / ".cache" / "openpi" / "public_observations"
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path = cache_dir / pathlib.Path(video_relpath).name
    if output_path.exists():
        return output_path

    url = hf_hub_url(repo_id=repo_id, repo_type="dataset", filename=video_relpath)
    subprocess.run(
        ["curl", "-L", "--fail", "--silent", "--show-error", url, "-o", str(output_path)],
        check=True,
    )
    return output_path


def main(args: Args) -> None:
    _ensure_paligemma_tokenizer_cached()
    train_cfg = training_config.get_config(args.config_name)
    data_cfg = train_cfg.data.create(train_cfg.assets_dirs, train_cfg.model)
    prompt = None
    for transform in data_cfg.model_transforms.inputs:
        if isinstance(transform, _transforms.InjectDefaultPrompt):
            prompt = transform.prompt
            break

    parquet_local = hf_hub_download(repo_id=args.repo_id, repo_type="dataset", filename=args.parquet_path)
    table = pq.read_table(parquet_local)
    if args.row_index < 0 or args.row_index >= table.num_rows:
        raise ValueError(f"row_index out of range: {args.row_index} not in [0, {table.num_rows})")
    row = table.slice(args.row_index, 1).to_pylist()[0]

    video_relpath = f"videos/{args.video_key}/chunk-000/file-000.mp4"
    video_local = _download_video(args.repo_id, video_relpath)
    image_hwc = _extract_video_frame(video_local, args.row_index)

    raw_input = {
        "state": np.asarray(row["observation.state"], dtype=np.float32),
        "images": {
            "cam_high": np.transpose(image_hwc, (2, 0, 1)),
        },
        "prompt": prompt,
    }

    transforms = [
        *data_cfg.data_transforms.inputs,
        _transforms.Normalize(data_cfg.norm_stats, use_quantiles=data_cfg.use_quantile_norm),
        *data_cfg.model_transforms.inputs,
    ]
    observation_dict = _transforms.compose(transforms)(raw_input)
    observation_dict = observation_io.batchify_observation_dict(observation_dict)
    output_path = observation_io.write_observation_dict_npz(observation_dict, args.output_path)

    metadata_path = pathlib.Path(args.metadata_path) if args.metadata_path is not None else pathlib.Path(args.output_path).with_suffix(".json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config_name": args.config_name,
        "repo_id": args.repo_id,
        "parquet_path": args.parquet_path,
        "video_key": args.video_key,
        "video_path": video_relpath,
        "row_index": args.row_index,
        "frame_index": int(row["frame_index"]),
        "episode_index": int(row["episode_index"]),
        "timestamp": float(row["timestamp"]),
        "prompt": raw_input["prompt"],
        "output_path": str(output_path),
        "observation_summary": observation_io.summarize_observation_npz(output_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print(f"wrote_observation={output_path}")
    print(f"wrote_metadata={metadata_path.resolve()}")


if __name__ == "__main__":
    main(tyro.cli(Args))
