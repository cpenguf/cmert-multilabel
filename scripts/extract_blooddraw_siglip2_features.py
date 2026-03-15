#!/usr/bin/env python3
"""
Extract per-frame SigLIP2 features for BloodDraw sessions.

Outputs one .npy per session with shape [T, D], where:
- T is exactly the number of label frames in target_perframe/<session>.npy
- D is the model embedding dimension (depends on SigLIP2 variant)

Example:
python scripts/extract_blooddraw_siglip2_features.py \
  --model-name google/siglip2-base-patch16-224 \
  --split all \
  --batch-size 32 \
  --target-fps 4 \
  --copy-to-motion \
  --motion-out-dir data/BloodDraw/features/siglip2/google--siglip2-base-patch16-224/flow_blooddraw_siglip2
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_video_root = (
        Path("/orange/yonghui.wu/chengpeng/red/PARADIAM/data")
        / "Blood-Draw-Annotation-v0-8_2025_09-23-25"
        / "blood-draw-dataset"
    )

    parser = argparse.ArgumentParser(description="Extract SigLIP2 features for BloodDraw sessions.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--model-name", type=str, default="google/siglip2-base-patch16-224")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp32", "fp16", "bf16"],
        default="fp16",
        help="Used when running on CUDA; CPU always uses fp32.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--target-fps", type=float, default=4.0)

    parser.add_argument("--session-index-csv", type=Path, default=repo_root / "data/BloodDraw/session_index.csv")
    parser.add_argument("--target-perframe-dir", type=Path, default=repo_root / "data/BloodDraw/target_perframe")
    parser.add_argument("--video-root", type=Path, default=default_video_root)
    parser.add_argument("--split", type=str, default="all", choices=["all", "train", "test", "validation"])

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output dir for RGB features. Default: "
            "data/BloodDraw/features/siglip2/<model-tag>/rgb_blooddraw_siglip2"
        ),
    )
    parser.add_argument("--copy-to-motion", action="store_true")
    parser.add_argument(
        "--motion-out-dir",
        type=Path,
        default=None,
        help=(
            "Output dir for motion features when --copy-to-motion is set. Default: "
            "data/BloodDraw/features/siglip2/<model-tag>/flow_blooddraw_siglip2"
        ),
    )

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--sessions",
        type=str,
        default="",
        help="Comma-separated explicit session IDs. If set, split/sharding are applied on this subset.",
    )
    parser.add_argument("--max-sessions", type=int, default=0, help="0 means no limit.")

    parser.add_argument("--metadata-json", type=Path, default=None, help="Optional output metadata JSON.")
    args = parser.parse_args()

    model_tag = args.model_name.replace("/", "--")
    default_root = repo_root / "data/BloodDraw/features/siglip2" / model_tag
    if args.out_dir is None:
        args.out_dir = default_root / "rgb_blooddraw_siglip2"
    if args.motion_out_dir is None:
        args.motion_out_dir = default_root / "flow_blooddraw_siglip2"
    return args


def setup_logger() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def read_session_index(path: Path) -> Dict[str, Dict[str, str]]:
    rows: Dict[str, Dict[str, str]] = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            session_id = row["session_id"].strip()
            rows[session_id] = row
    return rows


def resolve_video_path(
    session_id: str,
    session_row: Optional[Dict[str, str]],
    video_root: Path,
) -> Path:
    if session_row is not None:
        p = Path(session_row["video_path"])
        if p.exists():
            return p

    collect, video_id = session_id.split("__", 1)
    candidate1 = video_root / collect / "videos" / video_id / "oak_d_pro3_color.mp4"
    candidate2 = video_root / collect / "videos" / video_id / "oak_d_pro1_color.mp4"
    if candidate1.exists():
        return candidate1
    if candidate2.exists():
        return candidate2
    raise FileNotFoundError(f"Missing video for session {session_id}: {candidate1} / {candidate2}")


def split_filter(
    sessions: Sequence[str],
    session_rows: Dict[str, Dict[str, str]],
    split: str,
) -> List[str]:
    if split == "all":
        return list(sessions)
    out = []
    for s in sessions:
        row = session_rows.get(s)
        if row is None:
            continue
        if row.get("split", "").strip() == split:
            out.append(s)
    return out


def shard_filter(sessions: Sequence[str], num_shards: int, shard_index: int) -> List[str]:
    if num_shards <= 1:
        return list(sessions)
    return [s for i, s in enumerate(sessions) if i % num_shards == shard_index]


def make_target_indices(num_target_frames: int, target_fps: float, video_fps: float, num_video_frames: int) -> np.ndarray:
    target_times = np.arange(num_target_frames, dtype=np.float64) / float(target_fps)
    indices = np.rint(target_times * float(video_fps)).astype(np.int64)
    return np.clip(indices, 0, max(0, num_video_frames - 1))


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    import torch

    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def infer_dtype(device: torch.device, precision: str) -> Optional[torch.dtype]:
    import torch

    if device.type != "cuda":
        return None
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def extract_session_features(
    video_path: Path,
    num_target_frames: int,
    target_fps: float,
    processor,
    model,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    import torch

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(video_fps) or video_fps <= 0:
        video_fps = target_fps

    num_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if num_video_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has invalid frame count: {video_path}")

    frame_indices = make_target_indices(num_target_frames, target_fps, video_fps, num_video_frames)
    features: List[np.ndarray] = []

    current_video_idx = 0
    prev_needed = -1
    prev_rgb: Optional[np.ndarray] = None
    image_batch: List[Image.Image] = []

    for needed in frame_indices:
        if int(needed) == prev_needed and prev_rgb is not None:
            rgb = prev_rgb
        else:
            while current_video_idx <= int(needed):
                ret, frame_bgr = cap.read()
                if not ret:
                    cap.release()
                    raise RuntimeError(
                        f"Decode failed at frame {current_video_idx} / needed {needed} for video {video_path}"
                    )
                if current_video_idx == int(needed):
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                current_video_idx += 1
            prev_needed = int(needed)
            prev_rgb = rgb

        image_batch.append(Image.fromarray(rgb))

        if len(image_batch) >= batch_size:
            inputs = processor(images=image_batch, return_tensors="pt")
            inputs = to_device(inputs, device)
            with torch.no_grad():
                if hasattr(model, "get_image_features"):
                    out = model.get_image_features(**inputs)
                else:
                    outputs = model(**inputs)
                    if hasattr(outputs, "image_embeds") and outputs.image_embeds is not None:
                        out = outputs.image_embeds
                    elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                        out = outputs.pooler_output
                    elif hasattr(outputs, "last_hidden_state"):
                        out = outputs.last_hidden_state.mean(dim=1)
                    else:
                        raise RuntimeError("Model output does not include image embeddings.")
            features.append(out.detach().float().cpu().numpy())
            image_batch = []

    if image_batch:
        inputs = processor(images=image_batch, return_tensors="pt")
        inputs = to_device(inputs, device)
        with torch.no_grad():
            if hasattr(model, "get_image_features"):
                out = model.get_image_features(**inputs)
            else:
                outputs = model(**inputs)
                if hasattr(outputs, "image_embeds") and outputs.image_embeds is not None:
                    out = outputs.image_embeds
                elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    out = outputs.pooler_output
                elif hasattr(outputs, "last_hidden_state"):
                    out = outputs.last_hidden_state.mean(dim=1)
                else:
                    raise RuntimeError("Model output does not include image embeddings.")
        features.append(out.detach().float().cpu().numpy())

    cap.release()
    session_feats = np.concatenate(features, axis=0)
    if session_feats.shape[0] != num_target_frames:
        raise RuntimeError(
            f"Feature length mismatch for {video_path}: got {session_feats.shape[0]}, expected {num_target_frames}"
        )
    return session_feats.astype(np.float32, copy=False)


def main() -> None:
    args = parse_args()
    setup_logger()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_to_motion:
        args.motion_out_dir.mkdir(parents=True, exist_ok=True)

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")

    session_rows: Dict[str, Dict[str, str]] = {}
    if args.session_index_csv.exists():
        session_rows = read_session_index(args.session_index_csv)
    else:
        logging.warning("session_index.csv not found: %s (continuing with fallback video lookup)", args.session_index_csv)

    if args.sessions.strip():
        sessions = [s.strip() for s in args.sessions.split(",") if s.strip()]
    else:
        sessions = sorted([p.stem for p in args.target_perframe_dir.glob("*.npy")])

    if not sessions:
        raise RuntimeError(f"No sessions found from {args.target_perframe_dir}")

    sessions = split_filter(sessions, session_rows, args.split)
    sessions = shard_filter(sessions, args.num_shards, args.shard_index)
    if args.max_sessions > 0:
        sessions = sessions[: args.max_sessions]

    logging.info("Sessions selected: %d", len(sessions))
    if len(sessions) == 0:
        logging.info("No sessions to process. Exiting.")
        return

    if args.dry_run:
        num_ok = 0
        num_fail = 0
        failed_sessions: List[str] = []
        for idx, session_id in enumerate(sessions, start=1):
            try:
                target_path = args.target_perframe_dir / f"{session_id}.npy"
                if not target_path.exists():
                    raise FileNotFoundError(f"Missing target file: {target_path}")
                row = session_rows.get(session_id)
                video_path = resolve_video_path(session_id, row, args.video_root)
                logging.info("[dry-run] %s -> %s", session_id, video_path)
                num_ok += 1
            except Exception as exc:  # noqa: BLE001
                logging.error("[dry-run] failed %s: %s", session_id, exc)
                failed_sessions.append(session_id)
                num_fail += 1

            if idx % args.log_every == 0:
                logging.info("Dry-run progress %d/%d | ok=%d fail=%d", idx, len(sessions), num_ok, num_fail)

        summary = {
            "model_name": args.model_name,
            "device": None,
            "precision": args.precision,
            "target_fps": args.target_fps,
            "batch_size": args.batch_size,
            "split": args.split,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "sessions_total": len(sessions),
            "sessions_ok": num_ok,
            "sessions_skipped": 0,
            "sessions_failed": num_fail,
            "feature_dim": None,
            "out_dir": str(args.out_dir),
            "motion_out_dir": str(args.motion_out_dir) if args.copy_to_motion else None,
            "failed_sessions": failed_sessions,
            "dry_run": True,
        }
        logging.info("Summary: %s", json.dumps(summary, indent=2))
        if args.metadata_json is not None:
            args.metadata_json.parent.mkdir(parents=True, exist_ok=True)
            with args.metadata_json.open("w") as f:
                json.dump(summary, f, indent=2)
        if num_fail > 0:
            raise SystemExit(2)
        return

    import torch
    from transformers import AutoModel, AutoProcessor

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = infer_dtype(device, args.precision)
    logging.info("Device: %s | precision: %s", device, args.precision)

    model_kwargs = {}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    processor = AutoProcessor.from_pretrained(args.model_name)
    model = AutoModel.from_pretrained(args.model_name, **model_kwargs).to(device)
    model.eval()

    dim_seen = None
    num_ok = 0
    num_skip = 0
    num_fail = 0

    failed_sessions: List[str] = []
    for idx, session_id in enumerate(sessions, start=1):
        out_path = args.out_dir / f"{session_id}.npy"
        motion_path = args.motion_out_dir / f"{session_id}.npy"

        if out_path.exists() and not args.overwrite:
            if args.copy_to_motion and not motion_path.exists():
                arr = np.load(out_path, mmap_mode="r")
                if not args.dry_run:
                    np.save(motion_path, arr.astype(np.float32))
            num_skip += 1
            continue

        target_path = args.target_perframe_dir / f"{session_id}.npy"
        if not target_path.exists():
            logging.error("Missing target file for %s: %s", session_id, target_path)
            failed_sessions.append(session_id)
            num_fail += 1
            continue

        try:
            target = np.load(target_path, mmap_mode="r")
            target_len = int(target.shape[0])
            row = session_rows.get(session_id)
            video_path = resolve_video_path(session_id, row, args.video_root)

            feats = extract_session_features(
                video_path=video_path,
                num_target_frames=target_len,
                target_fps=args.target_fps,
                processor=processor,
                model=model,
                device=device,
                batch_size=args.batch_size,
            )

            if dim_seen is None:
                dim_seen = int(feats.shape[1])
                logging.info("Detected feature dim: %d", dim_seen)
            elif int(feats.shape[1]) != dim_seen:
                raise RuntimeError(
                    f"Inconsistent dim for {session_id}: got {feats.shape[1]} vs expected {dim_seen}"
                )

            np.save(out_path, feats.astype(np.float32))
            if args.copy_to_motion:
                np.save(motion_path, feats.astype(np.float32))
            num_ok += 1
        except Exception as exc:  # noqa: BLE001
            logging.exception("Failed session %s: %s", session_id, exc)
            failed_sessions.append(session_id)
            num_fail += 1

        if idx % args.log_every == 0:
            logging.info(
                "Progress %d/%d | ok=%d skip=%d fail=%d",
                idx,
                len(sessions),
                num_ok,
                num_skip,
                num_fail,
            )

    summary = {
        "model_name": args.model_name,
        "device": str(device),
        "precision": args.precision,
        "target_fps": args.target_fps,
        "batch_size": args.batch_size,
        "split": args.split,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "sessions_total": len(sessions),
        "sessions_ok": num_ok,
        "sessions_skipped": num_skip,
        "sessions_failed": num_fail,
        "feature_dim": dim_seen,
        "out_dir": str(args.out_dir),
        "motion_out_dir": str(args.motion_out_dir) if args.copy_to_motion else None,
        "failed_sessions": failed_sessions,
    }
    logging.info("Summary: %s", json.dumps(summary, indent=2))

    if args.metadata_json is not None:
        args.metadata_json.parent.mkdir(parents=True, exist_ok=True)
        with args.metadata_json.open("w") as f:
            json.dump(summary, f, indent=2)

    if num_fail > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
