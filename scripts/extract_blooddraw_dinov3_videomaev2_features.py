#!/usr/bin/env python3
"""
Extract BloodDraw CMeRT features with two encoders:
- Spatial stream: DINOv3 (or any HF image encoder)
- Temporal stream: VideoMAE v2 (or any HF video encoder)

Outputs one .npy per session per stream with shape [T, D], where:
- T == number of label frames in target_perframe/<session>.npy
- D == embedding dim of each selected encoder

Default output layout:
- data/BloodDraw/features/dinov3/<spatial-model-tag>/rgb_blooddraw_dinov3/<session>.npy
- data/BloodDraw/features/videomaev2/<temporal-model-tag>/flow_blooddraw_videomaev2/<session>.npy

View support:
- --view pro1: extract from oak_d_pro1_color.mp4
- --view pro3: extract from oak_d_pro3_color.mp4
- --view both: extract both views; outputs are separated by --both-output-layout
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_video_root = (
        Path("/orange/yonghui.wu/chengpeng/red/PARADIAM/data")
        / "Blood-Draw-Annotation-v0-8_2025_09-23-25"
        / "blood-draw-dataset"
    )
    default_local_dinov3_repo = Path("/orange/yonghui.wu/chengpeng/red/PARADIAM/dinov3")
    default_local_dinov3_weights = repo_root / "models" / "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"

    parser = argparse.ArgumentParser(
        description="Extract DINOv3 + VideoMAE v2 per-frame features for BloodDraw sessions."
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)

    parser.add_argument(
        "--spatial-model-name",
        type=str,
        default="facebook/dinov3-vitb16-pretrain-lvd1689m",
        help="HF model id for spatial/image encoder.",
    )
    parser.add_argument(
        "--spatial-backend",
        type=str,
        choices=["hf", "local_dinov3"],
        default="hf",
        help="Backend used for spatial stream extraction.",
    )
    parser.add_argument(
        "--spatial-fallback-model-name",
        type=str,
        default="facebook/dinov2-base",
        help="Fallback HF image model if primary spatial model cannot be loaded.",
    )
    parser.add_argument(
        "--local-dinov3-repo",
        type=Path,
        default=default_local_dinov3_repo,
        help="Path to local cloned DINOv3 repository.",
    )
    parser.add_argument(
        "--local-dinov3-arch",
        type=str,
        default="dinov3_vith16plus",
        help="Backbone factory from dinov3.hub.backbones (e.g., dinov3_vith16plus).",
    )
    parser.add_argument(
        "--local-dinov3-weights",
        type=Path,
        default=default_local_dinov3_weights,
        help="Path to local DINOv3 .pth checkpoint.",
    )
    parser.add_argument(
        "--temporal-model-name",
        type=str,
        default="OpenGVLab/VideoMAEv2-Base",
        help="HF model id for temporal/video encoder.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True when loading HF models/processors.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default="",
        help="Optional HF token for gated/private models (e.g., some DINOv3 checkpoints).",
    )
    parser.add_argument(
        "--spatial-pooling",
        type=str,
        choices=["auto", "cls", "mean_patch", "mean_all", "pooler"],
        default="cls",
        help="Pooling rule for spatial embeddings.",
    )
    parser.add_argument(
        "--temporal-pooling",
        type=str,
        choices=["auto", "cls", "mean_patch", "mean_all", "pooler"],
        default="mean_patch",
        help="Pooling rule for temporal embeddings.",
    )

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp32", "fp16", "bf16"],
        default="fp16",
        help="Used when running on CUDA; CPU always uses fp32.",
    )

    parser.add_argument("--spatial-batch-size", type=int, default=64)
    parser.add_argument(
        "--spatial-resize-short",
        type=int,
        default=256,
        help="Resize short side before center crop for local DINOv3 preprocessing.",
    )
    parser.add_argument(
        "--spatial-center-crop",
        type=int,
        default=224,
        help="Center crop size for local DINOv3 preprocessing.",
    )
    parser.add_argument("--temporal-batch-size", type=int, default=16)
    parser.add_argument("--target-fps", type=float, default=4.0)

    parser.add_argument(
        "--temporal-clip-len",
        type=int,
        default=16,
        help="Frames per temporal clip.",
    )
    parser.add_argument(
        "--temporal-clip-step",
        type=int,
        default=0,
        help=(
            "Step in original video frames between clip frames. "
            "0 means auto: round(video_fps / target_fps)."
        ),
    )
    parser.add_argument(
        "--temporal-layout",
        type=str,
        choices=["btchw", "bcthw"],
        default="bcthw",
        help="Input tensor layout for temporal encoder.",
    )
    parser.add_argument(
        "--temporal-resize-short",
        type=int,
        default=256,
        help="Resize short side to this value before center crop for temporal clips.",
    )
    parser.add_argument("--temporal-center-crop", type=int, default=224)

    parser.add_argument("--session-index-csv", type=Path, default=repo_root / "data/BloodDraw/session_index.csv")
    parser.add_argument("--target-perframe-dir", type=Path, default=repo_root / "data/BloodDraw/target_perframe")
    parser.add_argument("--video-root", type=Path, default=default_video_root)
    parser.add_argument("--split", type=str, default="all", choices=["all", "train", "test", "validation"])
    parser.add_argument(
        "--view",
        type=str,
        choices=["pro1", "pro3", "both"],
        default="pro1",
        help="Camera view to extract. Use 'both' to extract pro1 and pro3 in one run.",
    )
    parser.add_argument(
        "--both-output-layout",
        type=str,
        choices=["subdirs", "suffix"],
        default="subdirs",
        help=(
            "Output naming when --view=both. "
            "'subdirs' -> <out>/<view>/<session>.npy, "
            "'suffix' -> <out>/<session>__<view>.npy"
        ),
    )
    parser.add_argument(
        "--single-view-output-layout",
        type=str,
        choices=["plain", "suffix"],
        default="plain",
        help=(
            "Output naming when --view=pro1 or --view=pro3. "
            "'plain' -> <out>/<session>.npy, "
            "'suffix' -> <out>/<session>__<view>.npy"
        ),
    )
    parser.add_argument(
        "--both-require-all",
        action="store_true",
        help="When --view=both, fail a session if either pro1 or pro3 video is missing.",
    )

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output dir for spatial features.",
    )
    parser.add_argument(
        "--motion-out-dir",
        type=Path,
        default=None,
        help="Output dir for temporal/motion features.",
    )
    parser.add_argument(
        "--copy-spatial-to-motion",
        action="store_true",
        help="Skip temporal model and copy spatial features to motion output.",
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
        help="Comma-separated explicit session IDs. If set, split/sharding apply on this subset.",
    )
    parser.add_argument("--max-sessions", type=int, default=0, help="0 means no limit.")

    parser.add_argument("--metadata-json", type=Path, default=None, help="Optional output metadata JSON.")
    args = parser.parse_args()

    if args.spatial_backend == "local_dinov3":
        ckpt_tag = args.local_dinov3_weights.stem if args.local_dinov3_weights is not None else "no_weights"
        spatial_tag = f"local-{args.local_dinov3_arch}-{ckpt_tag}"
    else:
        spatial_tag = args.spatial_model_name.replace("/", "--")
    temporal_tag = args.temporal_model_name.replace("/", "--")

    if args.out_dir is None:
        args.out_dir = repo_root / "data/BloodDraw/features/dinov3" / spatial_tag / "rgb_blooddraw_dinov3"
    if args.motion_out_dir is None:
        args.motion_out_dir = (
            repo_root
            / "data/BloodDraw/features/videomaev2"
            / temporal_tag
            / "flow_blooddraw_videomaev2"
        )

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


VIEW_TO_FILENAME = {
    "pro1": "oak_d_pro1_color.mp4",
    "pro3": "oak_d_pro3_color.mp4",
}


def _resolve_row_view_path(session_row: Optional[Dict[str, str]], view: str) -> Optional[Path]:
    if session_row is None:
        return None
    raw = session_row.get("video_path", "").strip()
    if not raw:
        return None

    row_path = Path(raw)
    row_parent = row_path.parent
    wanted_name = VIEW_TO_FILENAME[view]

    # Prefer same session directory with requested view filename.
    candidate = row_parent / wanted_name
    if candidate.exists():
        return candidate

    if row_path.exists():
        # If the indexed path is already one of known pro camera files, only accept
        # it when it matches the requested view.
        known_view_files = set(VIEW_TO_FILENAME.values())
        if row_path.name in known_view_files:
            if row_path.name == wanted_name:
                return row_path
            return None

        # For generic datasets without pro1/pro3 naming, trust the explicit index path.
        return row_path

    return None


def _resolve_default_view_path(session_id: str, video_root: Path, view: str) -> Path:
    collect, video_id = session_id.split("__", 1)
    return video_root / collect / "videos" / video_id / VIEW_TO_FILENAME[view]


def resolve_video_path_for_view(
    session_id: str,
    session_row: Optional[Dict[str, str]],
    video_root: Path,
    view: str,
) -> Path:
    if view not in VIEW_TO_FILENAME:
        raise ValueError(f"Unknown view: {view}")

    row_candidate = _resolve_row_view_path(session_row, view)
    if row_candidate is not None:
        return row_candidate

    fallback = _resolve_default_view_path(session_id, video_root, view)
    if fallback.exists():
        return fallback

    raise FileNotFoundError(f"Missing {view} video for session {session_id}: {fallback}")


def resolve_video_paths(
    session_id: str,
    session_row: Optional[Dict[str, str]],
    video_root: Path,
    view_mode: str,
    both_require_all: bool = False,
) -> List[Tuple[str, Path]]:
    if view_mode in ("pro1", "pro3"):
        return [(view_mode, resolve_video_path_for_view(session_id, session_row, video_root, view_mode))]

    if view_mode != "both":
        raise ValueError(f"Unknown view mode: {view_mode}")

    out: List[Tuple[str, Path]] = []
    missing: List[str] = []
    for v in ("pro1", "pro3"):
        try:
            vp = resolve_video_path_for_view(session_id, session_row, video_root, v)
            out.append((v, vp))
        except FileNotFoundError:
            missing.append(v)

    if both_require_all and missing:
        raise FileNotFoundError(
            f"Missing required views for {session_id}: {','.join(missing)}"
        )
    if not out:
        raise FileNotFoundError(
            f"No available views for {session_id} under {video_root}"
        )
    return out


def build_feature_output_paths(
    out_dir: Path,
    motion_out_dir: Path,
    session_id: str,
    view_name: str,
    view_mode: str,
    both_output_layout: str,
    single_view_output_layout: str,
) -> Tuple[Path, Path]:
    if view_mode == "both":
        if both_output_layout == "subdirs":
            out_path = out_dir / view_name / f"{session_id}.npy"
            motion_path = motion_out_dir / view_name / f"{session_id}.npy"
        elif both_output_layout == "suffix":
            out_path = out_dir / f"{session_id}__{view_name}.npy"
            motion_path = motion_out_dir / f"{session_id}__{view_name}.npy"
        else:
            raise ValueError(f"Unknown both output layout: {both_output_layout}")
    else:
        if single_view_output_layout == "plain":
            stem = session_id
        elif single_view_output_layout == "suffix":
            stem = f"{session_id}__{view_name}"
        else:
            raise ValueError(f"Unknown single view output layout: {single_view_output_layout}")
        out_path = out_dir / f"{stem}.npy"
        motion_path = motion_out_dir / f"{stem}.npy"
    return out_path, motion_path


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


def to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def infer_dtype(device: torch.device, precision: str) -> Optional[torch.dtype]:
    if device.type != "cuda":
        return None
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def _reduce_tensor(
    out: torch.Tensor,
    pooling: str,
    stream: str,
) -> torch.Tensor:
    if out.ndim == 2:
        return out

    if out.ndim == 3:
        if pooling == "cls":
            return out[:, 0, :]
        if pooling == "mean_patch":
            # For spatial models that include a CLS token, drop token 0.
            if stream == "spatial" and out.shape[1] > 1:
                return out[:, 1:, :].mean(dim=1)
            return out.mean(dim=1)
        if pooling == "mean_all":
            return out.mean(dim=1)
        raise RuntimeError(f"Unexpected pooling for 3D tensor: {pooling}")

    if out.ndim > 3:
        reduce_dims = tuple(range(1, out.ndim))
        return out.mean(dim=reduce_dims)

    raise RuntimeError(f"Unexpected embedding shape: {tuple(out.shape)}")


def _collapse_embedding(
    outputs: Any,
    stream: str,
    pooling: str,
) -> torch.Tensor:
    if stream not in {"spatial", "temporal"}:
        raise ValueError(f"Unknown stream type: {stream}")

    default_pooling = "cls" if stream == "spatial" else "mean_patch"
    effective_pooling = default_pooling if pooling == "auto" else pooling

    if torch.is_tensor(outputs):
        return _reduce_tensor(outputs, effective_pooling, stream)

    if isinstance(outputs, dict):
        cls_token = outputs.get("x_norm_clstoken")
        storage_tokens = outputs.get("x_storage_tokens")
        patch_tokens = outputs.get("x_norm_patchtokens")

        if effective_pooling in {"cls", "pooler"}:
            if cls_token is None:
                raise RuntimeError(f"{stream} dict output has no x_norm_clstoken for pooling={effective_pooling}.")
            return cls_token
        if effective_pooling == "mean_patch":
            if patch_tokens is not None:
                return patch_tokens.mean(dim=1)
            if cls_token is not None:
                return cls_token
            raise RuntimeError(f"{stream} dict output has neither patch nor cls tokens for pooling=mean_patch.")
        if effective_pooling == "mean_all":
            parts: List[torch.Tensor] = []
            if cls_token is not None:
                parts.append(cls_token.unsqueeze(1))
            if storage_tokens is not None:
                parts.append(storage_tokens)
            if patch_tokens is not None:
                parts.append(patch_tokens)
            if not parts:
                raise RuntimeError(f"{stream} dict output has no tokens for pooling=mean_all.")
            return torch.cat(parts, dim=1).mean(dim=1)
        raise RuntimeError(f"Unsupported pooling mode: {effective_pooling}")

    primary_embed_name = "image_embeds" if stream == "spatial" else "video_embeds"
    secondary_embed_name = "video_embeds" if stream == "spatial" else "image_embeds"

    primary_embed = getattr(outputs, primary_embed_name, None)
    secondary_embed = getattr(outputs, secondary_embed_name, None)
    last_hidden_state = getattr(outputs, "last_hidden_state", None)
    pooler_output = getattr(outputs, "pooler_output", None)
    logits = getattr(outputs, "logits", None)

    if pooling == "pooler":
        if pooler_output is None:
            raise RuntimeError(f"pooler_output is not available for {stream} stream.")
        return _reduce_tensor(pooler_output, "mean_all", stream)

    if pooling == "auto":
        if primary_embed is not None:
            return _reduce_tensor(primary_embed, "mean_all", stream)
        if secondary_embed is not None:
            return _reduce_tensor(secondary_embed, "mean_all", stream)
        if last_hidden_state is not None:
            return _reduce_tensor(last_hidden_state, default_pooling, stream)
        if pooler_output is not None:
            return _reduce_tensor(pooler_output, "mean_all", stream)
        if logits is not None:
            return _reduce_tensor(logits, "mean_all", stream)
        raise RuntimeError("Model output does not include usable embeddings.")

    if last_hidden_state is not None:
        return _reduce_tensor(last_hidden_state, effective_pooling, stream)
    if primary_embed is not None:
        return _reduce_tensor(primary_embed, effective_pooling, stream)
    if secondary_embed is not None:
        return _reduce_tensor(secondary_embed, effective_pooling, stream)
    if pooler_output is not None:
        return _reduce_tensor(pooler_output, "mean_all", stream)
    if logits is not None:
        return _reduce_tensor(logits, "mean_all", stream)

    raise RuntimeError("Model output does not include usable embeddings.")


def _pad_if_needed(img: np.ndarray, min_h: int, min_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    pad_h = max(0, min_h - h)
    pad_w = max(0, min_w - w)
    if pad_h == 0 and pad_w == 0:
        return img
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right, borderType=cv2.BORDER_REPLICATE)


def resize_short_and_center_crop(image_rgb: np.ndarray, resize_short: int, center_crop: int) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    short = min(h, w)
    if short <= 0:
        raise RuntimeError("Invalid frame size")
    scale = float(resize_short) / float(short)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    resized = _pad_if_needed(resized, center_crop, center_crop)

    rh, rw = resized.shape[:2]
    y0 = max(0, (rh - center_crop) // 2)
    x0 = max(0, (rw - center_crop) // 2)
    crop = resized[y0 : y0 + center_crop, x0 : x0 + center_crop]
    if crop.shape[0] != center_crop or crop.shape[1] != center_crop:
        crop = _pad_if_needed(crop, center_crop, center_crop)
        crop = crop[:center_crop, :center_crop]
    return crop


def get_norm_stats(processor: Any, model: torch.nn.Module) -> Tuple[np.ndarray, np.ndarray]:
    image_mean = getattr(processor, "image_mean", None) if processor is not None else None
    image_std = getattr(processor, "image_std", None) if processor is not None else None
    model_config = getattr(model, "config", None)

    if image_mean is None and model_config is not None and hasattr(model_config, "image_mean"):
        image_mean = model_config.image_mean
    if image_std is None and model_config is not None and hasattr(model_config, "image_std"):
        image_std = model_config.image_std

    if image_mean is None:
        image_mean = [0.485, 0.456, 0.406]
    if image_std is None:
        image_std = [0.229, 0.224, 0.225]

    return np.asarray(image_mean, dtype=np.float32), np.asarray(image_std, dtype=np.float32)


def _as_int_scalar(x: Any) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, (list, tuple)) and len(x) > 0:
        x = x[0]
    try:
        return int(x)
    except Exception:  # noqa: BLE001
        return None


def preprocess_spatial_images_manual(
    images: List[np.ndarray],
    resize_short: int,
    center_crop: int,
    image_mean: np.ndarray,
    image_std: np.ndarray,
    device: torch.device,
    input_dtype: torch.dtype,
) -> torch.Tensor:
    proc = []
    for img in images:
        frame = resize_short_and_center_crop(img, resize_short, center_crop)
        arr = frame.astype(np.float32) / 255.0  # [H,W,C]
        arr = arr.transpose(2, 0, 1)  # [C,H,W]
        arr = (arr - image_mean[:, None, None]) / image_std[:, None, None]
        proc.append(arr)
    batch = np.stack(proc, axis=0)  # [B,C,H,W]
    pixel_values = torch.from_numpy(batch).to(device=device, dtype=input_dtype)
    return pixel_values


def preprocess_temporal_clips_manual(
    clips: List[np.ndarray],
    resize_short: int,
    center_crop: int,
    image_mean: np.ndarray,
    image_std: np.ndarray,
    layout: str,
    device: torch.device,
    input_dtype: torch.dtype,
) -> torch.Tensor:
    proc = []
    for clip in clips:
        frames = [resize_short_and_center_crop(fr, resize_short, center_crop) for fr in clip]
        arr = np.stack(frames, axis=0).astype(np.float32) / 255.0  # [T,H,W,C]
        arr = arr.transpose(0, 3, 1, 2)  # [T,C,H,W]
        arr = (arr - image_mean[None, :, None, None]) / image_std[None, :, None, None]
        proc.append(arr)

    batch = np.stack(proc, axis=0)  # [B,T,C,H,W]
    pixel_values = torch.from_numpy(batch)
    if layout == "bcthw":
        pixel_values = pixel_values.permute(0, 2, 1, 3, 4).contiguous()
    pixel_values = pixel_values.to(device=device, dtype=input_dtype)
    return pixel_values


def preprocess_temporal_with_processor(
    clips: List[np.ndarray],
    processor: Any,
    device: torch.device,
    input_dtype: torch.dtype,
    layout: str,
) -> Dict[str, Any]:
    # Try common HF signatures across versions.
    last_exc: Optional[Exception] = None
    for kwargs in (
        {"videos": clips, "return_tensors": "pt"},
        {"images": clips, "return_tensors": "pt"},
        {"return_tensors": "pt"},
    ):
        try:
            if "videos" in kwargs:
                batch = processor(**kwargs)
            elif "images" in kwargs:
                batch = processor(**kwargs)
            else:
                batch = processor(clips, **kwargs)
            batch = to_device(batch, device)
            if "pixel_values" in batch and torch.is_tensor(batch["pixel_values"]):
                pv = batch["pixel_values"]
                if layout == "bcthw" and pv.ndim == 5 and pv.shape[1] != 3 and pv.shape[2] == 3:
                    pv = pv.permute(0, 2, 1, 3, 4).contiguous()
                if layout == "btchw" and pv.ndim == 5 and pv.shape[1] == 3 and pv.shape[2] != 3:
                    pv = pv.permute(0, 2, 1, 3, 4).contiguous()
                batch["pixel_values"] = pv.to(dtype=input_dtype)
            return batch
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    raise RuntimeError(f"Temporal processor could not preprocess clips: {last_exc}")


def extract_spatial_session_features(
    video_path: Path,
    num_target_frames: int,
    target_fps: float,
    spatial_backend: str,
    processor: Any,
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    pooling: str,
    resize_short: int,
    center_crop: int,
) -> np.ndarray:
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
    image_mean, image_std = get_norm_stats(processor, model)

    current_video_idx = 0
    prev_needed = -1
    prev_rgb: Optional[np.ndarray] = None
    decode_fallback_warned = False
    image_batch: List[np.ndarray] = []

    for needed in frame_indices:
        if int(needed) == prev_needed and prev_rgb is not None:
            rgb = prev_rgb
        else:
            while current_video_idx <= int(needed):
                ret, frame_bgr = cap.read()
                if not ret:
                    if prev_rgb is not None:
                        if not decode_fallback_warned:
                            logging.warning(
                                "Decode failed at frame %d / needed %d for %s. "
                                "Reusing last valid frame for remaining samples.",
                                current_video_idx,
                                int(needed),
                                video_path,
                            )
                            decode_fallback_warned = True
                        rgb = prev_rgb
                        # Force exit of this seek loop for the current target index.
                        current_video_idx = int(needed) + 1
                        break
                    cap.release()
                    raise RuntimeError(
                        f"Decode failed at frame {current_video_idx} / needed {needed} for video {video_path}"
                    )
                if current_video_idx == int(needed):
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                current_video_idx += 1
            prev_needed = int(needed)
            prev_rgb = rgb

        image_batch.append(rgb)

        if len(image_batch) >= batch_size:
            with torch.no_grad():
                if spatial_backend == "local_dinov3":
                    model_dtype = next(model.parameters()).dtype
                    if model_dtype not in (torch.float16, torch.bfloat16, torch.float32):
                        model_dtype = torch.float32
                    pixel_values = preprocess_spatial_images_manual(
                        images=image_batch,
                        resize_short=resize_short,
                        center_crop=center_crop,
                        image_mean=image_mean,
                        image_std=image_std,
                        device=device,
                        input_dtype=model_dtype,
                    )
                    if hasattr(model, "forward_features"):
                        out = _collapse_embedding(
                            model.forward_features(pixel_values),
                            stream="spatial",
                            pooling=pooling,
                        )
                    else:
                        out = _collapse_embedding(model(pixel_values), stream="spatial", pooling=pooling)
                else:
                    inputs = processor(images=[Image.fromarray(x) for x in image_batch], return_tensors="pt")
                    inputs = to_device(inputs, device)
                    if hasattr(model, "get_image_features"):
                        out = model.get_image_features(**inputs)
                    else:
                        out = _collapse_embedding(model(**inputs), stream="spatial", pooling=pooling)
            features.append(out.detach().float().cpu().numpy())
            image_batch = []

    if image_batch:
        with torch.no_grad():
            if spatial_backend == "local_dinov3":
                model_dtype = next(model.parameters()).dtype
                if model_dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    model_dtype = torch.float32
                pixel_values = preprocess_spatial_images_manual(
                    images=image_batch,
                    resize_short=resize_short,
                    center_crop=center_crop,
                    image_mean=image_mean,
                    image_std=image_std,
                    device=device,
                    input_dtype=model_dtype,
                )
                if hasattr(model, "forward_features"):
                    out = _collapse_embedding(
                        model.forward_features(pixel_values),
                        stream="spatial",
                        pooling=pooling,
                    )
                else:
                    out = _collapse_embedding(model(pixel_values), stream="spatial", pooling=pooling)
            else:
                inputs = processor(images=[Image.fromarray(x) for x in image_batch], return_tensors="pt")
                inputs = to_device(inputs, device)
                if hasattr(model, "get_image_features"):
                    out = model.get_image_features(**inputs)
                else:
                    out = _collapse_embedding(model(**inputs), stream="spatial", pooling=pooling)
        features.append(out.detach().float().cpu().numpy())

    cap.release()
    session_feats = np.concatenate(features, axis=0)
    if session_feats.shape[0] != num_target_frames:
        raise RuntimeError(
            f"Spatial length mismatch for {video_path}: got {session_feats.shape[0]}, expected {num_target_frames}"
        )
    return session_feats.astype(np.float32, copy=False)


def _build_causal_clip_from_history(
    current_idx: int,
    history_map: Dict[int, np.ndarray],
    clip_len: int,
    clip_step: int,
) -> np.ndarray:
    if not history_map:
        raise RuntimeError("Temporal history is empty.")

    oldest_idx = min(history_map.keys())
    oldest = history_map[oldest_idx]

    start_idx = current_idx - (clip_len - 1) * clip_step
    frames: List[np.ndarray] = []
    for k in range(clip_len):
        idx = start_idx + k * clip_step
        if idx < 0:
            idx = 0
        frame = history_map.get(idx, oldest)
        frames.append(frame)
    return np.stack(frames, axis=0)


def _run_temporal_model(
    clips: List[np.ndarray],
    model: torch.nn.Module,
    processor: Any,
    device: torch.device,
    resize_short: int,
    center_crop: int,
    layout: str,
    pooling: str,
) -> np.ndarray:
    def _run_forward(pixel_values: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            if hasattr(model, "get_video_features"):
                out = model.get_video_features(pixel_values=pixel_values)
            else:
                out = _collapse_embedding(model(pixel_values=pixel_values), stream="temporal", pooling=pooling)
        return out.detach().float().cpu().numpy()

    def _is_channel_layout_mismatch(exc: Exception) -> bool:
        msg = str(exc)
        return "to have 3 channels, but got" in msg or "Expected 5-dimensional input" in msg

    model_dtype = next(model.parameters()).dtype
    if model_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        model_dtype = torch.float32

    processor_disabled = bool(getattr(model, "_temporal_processor_disabled", False))
    if processor is not None and not processor_disabled:
        try:
            inputs = preprocess_temporal_with_processor(
                clips=clips,
                processor=processor,
                device=device,
                input_dtype=model_dtype,
                layout=layout,
            )
            with torch.no_grad():
                if hasattr(model, "get_video_features") and "pixel_values" in inputs:
                    out = model.get_video_features(pixel_values=inputs["pixel_values"])
                else:
                    out = _collapse_embedding(model(**inputs), stream="temporal", pooling=pooling)
            return out.detach().float().cpu().numpy()
        except Exception as exc:  # noqa: BLE001
            logging.warning("Temporal processor path failed; falling back to manual preprocess. Error: %s", exc)
            setattr(model, "_temporal_processor_disabled", True)

    effective_layout = str(getattr(model, "_temporal_layout_override", layout))
    mean, std = get_norm_stats(processor, model)
    pixel_values = preprocess_temporal_clips_manual(
        clips=clips,
        resize_short=resize_short,
        center_crop=center_crop,
        image_mean=mean,
        image_std=std,
        layout=effective_layout,
        device=device,
        input_dtype=model_dtype,
    )
    try:
        return _run_forward(pixel_values)
    except RuntimeError as exc:
        if not _is_channel_layout_mismatch(exc):
            raise

        alt_layout = "bcthw" if effective_layout == "btchw" else "btchw"
        logging.warning(
            "Temporal forward failed with layout=%s (%s). Retrying with layout=%s.",
            effective_layout,
            exc,
            alt_layout,
        )
        if pixel_values.ndim != 5:
            raise
        pixel_values_alt = pixel_values.permute(0, 2, 1, 3, 4).contiguous()
        out = _run_forward(pixel_values_alt)
        setattr(model, "_temporal_layout_override", alt_layout)
        return out


def extract_temporal_session_features(
    video_path: Path,
    num_target_frames: int,
    target_fps: float,
    model: torch.nn.Module,
    processor: Any,
    device: torch.device,
    batch_size: int,
    clip_len: int,
    clip_step: int,
    temporal_resize_short: int,
    temporal_center_crop: int,
    temporal_layout: str,
    pooling: str,
) -> np.ndarray:
    if clip_len < 1:
        raise ValueError("temporal clip length must be >= 1")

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

    target_indices = make_target_indices(num_target_frames, target_fps, video_fps, num_video_frames)
    positions_by_frame: Dict[int, List[int]] = defaultdict(list)
    for pos, idx in enumerate(target_indices.tolist()):
        positions_by_frame[int(idx)].append(pos)

    if clip_step <= 0:
        clip_step = max(1, int(round(float(video_fps) / float(target_fps))))

    max_needed = int(target_indices.max()) if len(target_indices) > 0 else -1
    max_back = (clip_len - 1) * clip_step

    history_queue: deque[Tuple[int, np.ndarray]] = deque()
    history_map: Dict[int, np.ndarray] = {}
    decode_fallback_warned = False

    out_feats: List[Optional[np.ndarray]] = [None] * num_target_frames
    pending_clips: List[np.ndarray] = []
    pending_pos: List[int] = []

    current_idx = 0
    while current_idx <= max_needed:
        ret, frame_bgr = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        else:
            if history_queue:
                if not decode_fallback_warned:
                    logging.warning(
                        "Temporal decode failed at frame %d for %s (max needed %d). "
                        "Reusing last valid frame for remaining samples.",
                        current_idx,
                        video_path,
                        max_needed,
                    )
                    decode_fallback_warned = True
                rgb = history_queue[-1][1]
            else:
                cap.release()
                raise RuntimeError(
                    f"Decode failed at frame {current_idx} for {video_path}; expected up to frame {max_needed}."
                )

        history_queue.append((current_idx, rgb))
        history_map[current_idx] = rgb

        cutoff = current_idx - max_back
        while history_queue and history_queue[0][0] < cutoff:
            old_idx, _ = history_queue.popleft()
            history_map.pop(old_idx, None)

        positions = positions_by_frame.get(current_idx)
        if positions:
            clip = _build_causal_clip_from_history(current_idx, history_map, clip_len, clip_step)
            for pos in positions:
                pending_clips.append(clip)
                pending_pos.append(pos)

            if len(pending_clips) >= batch_size:
                batch_embeds = _run_temporal_model(
                    clips=pending_clips,
                    model=model,
                    processor=processor,
                    device=device,
                    resize_short=temporal_resize_short,
                    center_crop=temporal_center_crop,
                    layout=temporal_layout,
                    pooling=pooling,
                )
                for p, emb in zip(pending_pos, batch_embeds):
                    out_feats[p] = emb.astype(np.float32, copy=False)
                pending_clips = []
                pending_pos = []

        current_idx += 1

    cap.release()

    if pending_clips:
        batch_embeds = _run_temporal_model(
            clips=pending_clips,
            model=model,
            processor=processor,
            device=device,
            resize_short=temporal_resize_short,
            center_crop=temporal_center_crop,
            layout=temporal_layout,
            pooling=pooling,
        )
        for p, emb in zip(pending_pos, batch_embeds):
            out_feats[p] = emb.astype(np.float32, copy=False)

    missing = [i for i, x in enumerate(out_feats) if x is None]
    if missing:
        raise RuntimeError(f"Missing temporal features for {len(missing)} positions in {video_path}.")

    session_feats = np.stack([x for x in out_feats if x is not None], axis=0).astype(np.float32, copy=False)
    if session_feats.shape[0] != num_target_frames:
        raise RuntimeError(
            f"Temporal length mismatch for {video_path}: got {session_feats.shape[0]}, expected {num_target_frames}"
        )
    return session_feats


def load_models(
    spatial_backend: str,
    spatial_model_name: str,
    spatial_fallback_model_name: str,
    local_dinov3_repo: Path,
    local_dinov3_arch: str,
    local_dinov3_weights: Path,
    temporal_model_name: str,
    device: torch.device,
    dtype: Optional[torch.dtype],
    trust_remote_code: bool,
    hf_token: str,
    skip_temporal: bool,
):
    from transformers import AutoImageProcessor, AutoModel

    model_kwargs: Dict[str, Any] = {}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype

    common_kwargs: Dict[str, Any] = {}
    if trust_remote_code:
        common_kwargs["trust_remote_code"] = True
    if hf_token:
        common_kwargs["token"] = hf_token

    if spatial_backend == "local_dinov3":
        if not local_dinov3_repo.exists():
            raise FileNotFoundError(f"Local DINOv3 repo not found: {local_dinov3_repo}")
        if not local_dinov3_weights.exists():
            raise FileNotFoundError(f"Local DINOv3 weights not found: {local_dinov3_weights}")

        repo_str = str(local_dinov3_repo.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        try:
            backbones = importlib.import_module("dinov3.hub.backbones")
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to import dinov3.hub.backbones from local repo: {local_dinov3_repo}"
            ) from exc
        if not hasattr(backbones, local_dinov3_arch):
            raise RuntimeError(
                f"Unknown local DINOv3 arch `{local_dinov3_arch}`. "
                "Use a function exposed by dinov3.hub.backbones (e.g., dinov3_vith16plus)."
            )

        build_fn = getattr(backbones, local_dinov3_arch)
        spatial_model = build_fn(pretrained=True, weights=str(local_dinov3_weights), check_hash=False)
        if device.type == "cuda" and dtype is not None:
            spatial_model = spatial_model.to(device=device, dtype=dtype)
        else:
            spatial_model = spatial_model.to(device)
        spatial_processor = None
        used_spatial_model_name = f"local:{local_dinov3_arch}:{local_dinov3_weights}"
    else:
        used_spatial_model_name = spatial_model_name
        try:
            spatial_processor = AutoImageProcessor.from_pretrained(spatial_model_name, **common_kwargs)
            spatial_model = AutoModel.from_pretrained(spatial_model_name, **model_kwargs, **common_kwargs).to(device)
        except Exception as exc:  # noqa: BLE001
            if (
                spatial_fallback_model_name
                and spatial_fallback_model_name != spatial_model_name
            ):
                logging.warning(
                    "Failed to load spatial model %s (%s). Falling back to %s.",
                    spatial_model_name,
                    exc,
                    spatial_fallback_model_name,
                )
                used_spatial_model_name = spatial_fallback_model_name
                spatial_processor = AutoImageProcessor.from_pretrained(spatial_fallback_model_name, **common_kwargs)
                spatial_model = AutoModel.from_pretrained(
                    spatial_fallback_model_name, **model_kwargs, **common_kwargs
                ).to(device)
            else:
                raise
    spatial_model.eval()

    temporal_model = None
    temporal_processor = None
    used_temporal_model_name = temporal_model_name
    if not skip_temporal:
        try:
            temporal_model = AutoModel.from_pretrained(temporal_model_name, **model_kwargs, **common_kwargs).to(device)
        except ImportError as exc:
            if "easydict" in str(exc):
                raise RuntimeError(
                    "VideoMAE v2 remote code requires `easydict`. Install it in the container environment."
                ) from exc
            raise
        temporal_model.eval()

        # Try video-specific processor first (newer transformers), then image processor fallback.
        try:
            from transformers import AutoVideoProcessor

            temporal_processor = AutoVideoProcessor.from_pretrained(temporal_model_name, **common_kwargs)
        except Exception:  # noqa: BLE001
            try:
                temporal_processor = AutoImageProcessor.from_pretrained(temporal_model_name, **common_kwargs)
            except Exception:  # noqa: BLE001
                temporal_processor = None

    return (
        spatial_processor,
        spatial_model,
        temporal_processor,
        temporal_model,
        used_spatial_model_name,
        used_temporal_model_name,
    )


def main() -> None:
    args = parse_args()
    setup_logger()

    args.out_dir.mkdir(parents=True, exist_ok=True)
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
        num_skip = 0
        failed_sessions: List[str] = []

        for idx, session_id in enumerate(sessions, start=1):
            try:
                target_path = args.target_perframe_dir / f"{session_id}.npy"
                if not target_path.exists():
                    raise FileNotFoundError(f"Missing target file: {target_path}")
                row = session_rows.get(session_id)
                view_paths = resolve_video_paths(
                    session_id=session_id,
                    session_row=row,
                    video_root=args.video_root,
                    view_mode=args.view,
                    both_require_all=args.both_require_all,
                )
                if args.view == "both" and len(view_paths) < 2:
                    logging.warning(
                        "[dry-run] %s missing one view (found=%s).",
                        session_id,
                        ",".join(v for v, _ in view_paths),
                    )
                    num_skip += 1
                for view_name, video_path in view_paths:
                    out_path, motion_path = build_feature_output_paths(
                        out_dir=args.out_dir,
                        motion_out_dir=args.motion_out_dir,
                        session_id=session_id,
                        view_name=view_name,
                        view_mode=args.view,
                        both_output_layout=args.both_output_layout,
                        single_view_output_layout=args.single_view_output_layout,
                    )
                    logging.info("[dry-run] %s (%s) -> %s | out=%s motion=%s",
                                 session_id, view_name, video_path, out_path, motion_path)
                    num_ok += 1
            except Exception as exc:  # noqa: BLE001
                logging.error("[dry-run] failed %s: %s", session_id, exc)
                failed_sessions.append(session_id)
                num_fail += 1

            if idx % args.log_every == 0:
                logging.info("Dry-run progress %d/%d | ok=%d skip=%d fail=%d", idx, len(sessions), num_ok, num_skip, num_fail)

        summary = {
            "spatial_backend": args.spatial_backend,
            "spatial_model_name": args.spatial_model_name,
            "spatial_fallback_model_name": args.spatial_fallback_model_name,
            "local_dinov3_repo": str(args.local_dinov3_repo),
            "local_dinov3_arch": args.local_dinov3_arch,
            "local_dinov3_weights": str(args.local_dinov3_weights),
            "temporal_model_name": args.temporal_model_name,
            "spatial_pooling": args.spatial_pooling,
            "temporal_pooling": args.temporal_pooling,
            "copy_spatial_to_motion": args.copy_spatial_to_motion,
            "view_mode": args.view,
            "both_output_layout": args.both_output_layout,
            "single_view_output_layout": args.single_view_output_layout,
            "both_require_all": args.both_require_all,
            "device": None,
            "precision": args.precision,
            "target_fps": args.target_fps,
            "spatial_batch_size": args.spatial_batch_size,
            "spatial_resize_short": args.spatial_resize_short,
            "spatial_center_crop": args.spatial_center_crop,
            "temporal_batch_size": args.temporal_batch_size,
            "temporal_clip_len": args.temporal_clip_len,
            "temporal_clip_step": args.temporal_clip_step,
            "temporal_layout": args.temporal_layout,
            "split": args.split,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "sessions_total": len(sessions),
            "sessions_ok": num_ok,
            "sessions_skipped": num_skip,
            "sessions_failed": num_fail,
            "spatial_feature_dim": None,
            "temporal_feature_dim": None,
            "out_dir": str(args.out_dir),
            "motion_out_dir": str(args.motion_out_dir),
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

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = infer_dtype(device, args.precision)
    logging.info("Device: %s | precision: %s", device, args.precision)

    (
        spatial_processor,
        spatial_model,
        temporal_processor,
        temporal_model,
        used_spatial_model_name,
        used_temporal_model_name,
    ) = load_models(
        spatial_backend=args.spatial_backend,
        spatial_model_name=args.spatial_model_name,
        spatial_fallback_model_name=args.spatial_fallback_model_name,
        local_dinov3_repo=args.local_dinov3_repo,
        local_dinov3_arch=args.local_dinov3_arch,
        local_dinov3_weights=args.local_dinov3_weights,
        temporal_model_name=args.temporal_model_name,
        device=device,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        hf_token=args.hf_token,
        skip_temporal=args.copy_spatial_to_motion,
    )
    logging.info("Spatial backend: %s", args.spatial_backend)
    logging.info("Spatial model used: %s", used_spatial_model_name)
    if not args.copy_spatial_to_motion:
        logging.info("Temporal model used: %s", used_temporal_model_name)
    logging.info("Pooling | spatial=%s temporal=%s", args.spatial_pooling, args.temporal_pooling)
    if args.copy_spatial_to_motion:
        logging.info("copy_spatial_to_motion=1, temporal pooling is ignored.")
    if not args.copy_spatial_to_motion:
        if temporal_model is not None:
            expected_frames = _as_int_scalar(getattr(temporal_model.config, "num_frames", None))
            expected_image_size = _as_int_scalar(getattr(temporal_model.config, "image_size", None))

            if expected_frames is not None and expected_frames > 0 and args.temporal_clip_len != expected_frames:
                logging.warning(
                    "Overriding temporal clip length from %d to model-required %d",
                    args.temporal_clip_len,
                    expected_frames,
                )
                args.temporal_clip_len = expected_frames

            if expected_image_size is not None and expected_image_size > 0 and args.temporal_center_crop != expected_image_size:
                logging.warning(
                    "Overriding temporal center crop from %d to model-required %d",
                    args.temporal_center_crop,
                    expected_image_size,
                )
                args.temporal_center_crop = expected_image_size

            if args.temporal_resize_short < args.temporal_center_crop:
                logging.warning(
                    "Increasing temporal resize-short from %d to %d to satisfy center crop size",
                    args.temporal_resize_short,
                    args.temporal_center_crop,
                )
                args.temporal_resize_short = args.temporal_center_crop

    spatial_dim_seen = None
    temporal_dim_seen = None
    num_ok = 0
    num_skip = 0
    num_fail = 0

    failed_sessions: List[str] = []
    for idx, session_id in enumerate(sessions, start=1):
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
            view_paths = resolve_video_paths(
                session_id=session_id,
                session_row=row,
                video_root=args.video_root,
                view_mode=args.view,
                both_require_all=args.both_require_all,
            )

            if args.view == "both" and len(view_paths) < 2:
                logging.warning(
                    "Session %s missing one view (found=%s).",
                    session_id,
                    ",".join(v for v, _ in view_paths),
                )

            for view_name, video_path in view_paths:
                out_path, motion_path = build_feature_output_paths(
                    out_dir=args.out_dir,
                    motion_out_dir=args.motion_out_dir,
                    session_id=session_id,
                    view_name=view_name,
                    view_mode=args.view,
                    both_output_layout=args.both_output_layout,
                    single_view_output_layout=args.single_view_output_layout,
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                motion_path.parent.mkdir(parents=True, exist_ok=True)

                if out_path.exists() and motion_path.exists() and not args.overwrite:
                    num_skip += 1
                    continue

                spatial_feats = extract_spatial_session_features(
                    video_path=video_path,
                    num_target_frames=target_len,
                    target_fps=args.target_fps,
                    spatial_backend=args.spatial_backend,
                    processor=spatial_processor,
                    model=spatial_model,
                    device=device,
                    batch_size=args.spatial_batch_size,
                    pooling=args.spatial_pooling,
                    resize_short=args.spatial_resize_short,
                    center_crop=args.spatial_center_crop,
                )

                if spatial_dim_seen is None:
                    spatial_dim_seen = int(spatial_feats.shape[1])
                    logging.info("Detected spatial dim: %d", spatial_dim_seen)
                elif int(spatial_feats.shape[1]) != spatial_dim_seen:
                    raise RuntimeError(
                        f"Inconsistent spatial dim for {session_id} ({view_name}): "
                        f"got {spatial_feats.shape[1]} vs expected {spatial_dim_seen}"
                    )

                if args.copy_spatial_to_motion:
                    temporal_feats = spatial_feats.copy()
                else:
                    if temporal_model is None:
                        raise RuntimeError("Temporal model is not loaded.")
                    temporal_feats = extract_temporal_session_features(
                        video_path=video_path,
                        num_target_frames=target_len,
                        target_fps=args.target_fps,
                        model=temporal_model,
                        processor=temporal_processor,
                        device=device,
                        batch_size=args.temporal_batch_size,
                        clip_len=args.temporal_clip_len,
                        clip_step=args.temporal_clip_step,
                        temporal_resize_short=args.temporal_resize_short,
                        temporal_center_crop=args.temporal_center_crop,
                        temporal_layout=args.temporal_layout,
                        pooling=args.temporal_pooling,
                    )

                if temporal_dim_seen is None:
                    temporal_dim_seen = int(temporal_feats.shape[1])
                    logging.info("Detected temporal dim: %d", temporal_dim_seen)
                elif int(temporal_feats.shape[1]) != temporal_dim_seen:
                    raise RuntimeError(
                        f"Inconsistent temporal dim for {session_id} ({view_name}): "
                        f"got {temporal_feats.shape[1]} vs expected {temporal_dim_seen}"
                    )

                np.save(out_path, spatial_feats.astype(np.float32))
                np.save(motion_path, temporal_feats.astype(np.float32))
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
        "spatial_backend": args.spatial_backend,
        "spatial_model_name_requested": args.spatial_model_name,
        "spatial_model_name_used": used_spatial_model_name,
        "local_dinov3_repo": str(args.local_dinov3_repo),
        "local_dinov3_arch": args.local_dinov3_arch,
        "local_dinov3_weights": str(args.local_dinov3_weights),
        "temporal_model_name_requested": args.temporal_model_name,
        "temporal_model_name_used": used_temporal_model_name,
        "spatial_pooling": args.spatial_pooling,
        "temporal_pooling": args.temporal_pooling,
        "copy_spatial_to_motion": args.copy_spatial_to_motion,
        "view_mode": args.view,
        "both_output_layout": args.both_output_layout,
        "single_view_output_layout": args.single_view_output_layout,
        "both_require_all": args.both_require_all,
        "device": str(device),
        "precision": args.precision,
        "target_fps": args.target_fps,
        "spatial_batch_size": args.spatial_batch_size,
        "spatial_resize_short": args.spatial_resize_short,
        "spatial_center_crop": args.spatial_center_crop,
        "temporal_batch_size": args.temporal_batch_size,
        "temporal_clip_len": args.temporal_clip_len,
        "temporal_clip_step": args.temporal_clip_step,
        "temporal_layout": args.temporal_layout,
        "split": args.split,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "sessions_total": len(sessions),
        "sessions_ok": num_ok,
        "sessions_skipped": num_skip,
        "sessions_failed": num_fail,
        "spatial_feature_dim": spatial_dim_seen,
        "temporal_feature_dim": temporal_dim_seen,
        "out_dir": str(args.out_dir),
        "motion_out_dir": str(args.motion_out_dir),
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
