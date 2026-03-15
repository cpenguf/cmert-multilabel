#!/usr/bin/env python3
"""Benchmark postprocessing strategies for CMeRT BloodDraw evaluation.

This script runs CMeRT stream inference once, then evaluates baseline + multiple
postprocessing strategies (including composite pipelines like A+B+C)
using the same fusion metrics pipeline:
precision, recall, f1_score, temporal_recall, complete_accuracy.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm


LOGGER = logging.getLogger("cmert_postproc_benchmark")
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))

from rekognition_online_action_detection.datasets import build_dataset  # noqa: E402
from rekognition_online_action_detection.models import build_model  # noqa: E402
from rekognition_online_action_detection.utils.checkpointer import setup_checkpointer  # noqa: E402
from rekognition_online_action_detection.utils.env import setup_environment  # noqa: E402
from rekognition_online_action_detection.utils.parser import load_cfg  # noqa: E402

from eval_cmert_with_gemma_fusion_metrics import (  # noqa: E402
    aggregate_metrics,
    apply_fusion_smoothing,
    conversation_from_events,
    evaluate_predictions,
    evaluate_predictions_by_label,
    load_labelstudio_annotations,
    load_session_to_video_uid_map,
    normalize_and_split_labels,
    parse_csv_list,
    predictions_from_conversation,
    resolve_video_map_files,
    score_to_prob,
)


EPS = 1e-6

STRATEGY_TOKENS: Set[str] = {
    "baseline",
    "checkpoint_ensemble",
    "per_class_threshold",
    "hysteresis",
    "ema_smoothing",
    "min_duration_filter",
    "gap_merge",
    "protocol_order",
    "cooccurrence_mutex",
    "lookahead_confirmation",
    "temperature_scaling",
}
DECODER_TOKENS: Set[str] = {"hysteresis", "lookahead_confirmation"}
TOKEN_STAGE: Dict[str, int] = {
    "temperature_scaling": 1,
    "ema_smoothing": 1,
    "per_class_threshold": 1,
    "hysteresis": 2,
    "lookahead_confirmation": 2,
    "cooccurrence_mutex": 3,
    "min_duration_filter": 4,
    "gap_merge": 4,
    "protocol_order": 4,
}


@dataclass
class VideoRecord:
    session_id: str
    video_uid: str
    scores: np.ndarray
    targets: np.ndarray


@dataclass
class Segment:
    label: str
    start: float
    end: float


def parse_float_list(raw: str) -> List[float]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError(f"Unable to parse float list from: {raw!r}")
    return [float(x) for x in values]


def parse_str_list(raw: str) -> List[str]:
    values = [x.strip() for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError(f"Unable to parse strategy list from: {raw!r}")
    return values


def strategy_slug(strategy_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "__", strategy_name.strip())
    return slug or "strategy"


def parse_strategy_tokens(strategy_name: str) -> Tuple[List[str], bool]:
    raw_tokens = [tok.strip() for tok in strategy_name.split("+") if tok.strip()]
    if not raw_tokens:
        raise ValueError(f"Invalid strategy spec (empty): {strategy_name!r}")

    unknown = [tok for tok in raw_tokens if tok not in STRATEGY_TOKENS]
    if unknown:
        known = ", ".join(sorted(STRATEGY_TOKENS))
        raise ValueError(f"Unknown strategy token(s) in '{strategy_name}': {unknown}; known: {known}")

    use_ensemble = "checkpoint_ensemble" in raw_tokens

    # baseline/checkpoint_ensemble are source/no-op markers; the rest are operations.
    tokens = [tok for tok in raw_tokens if tok not in {"baseline", "checkpoint_ensemble"}]

    # Reject duplicates to keep behavior explicit and deterministic.
    seen: Set[str] = set()
    for tok in tokens:
        if tok in seen:
            raise ValueError(f"Duplicate token '{tok}' in strategy '{strategy_name}'")
        seen.add(tok)

    decoder_tokens = [tok for tok in tokens if tok in DECODER_TOKENS]
    if len(decoder_tokens) > 1:
        raise ValueError(
            f"Only one decoder token is allowed in '{strategy_name}', got {decoder_tokens}"
        )

    # Enforce a sensible pipeline order: score ops -> decode -> label ops -> segment ops.
    last_stage = 0
    for tok in tokens:
        stage = TOKEN_STAGE.get(tok, 0)
        if stage < last_stage:
            raise ValueError(
                f"Invalid token order in '{strategy_name}': '{tok}' appears too early."
            )
        last_stage = stage

    return tokens, use_ensemble


def build_cfg_from_args(args: argparse.Namespace):
    original_argv = sys.argv[:]
    cfg_argv = [
        "cmert_postproc_benchmark",
        "--config_file",
        str(args.config_file),
        "--gpu",
        str(args.gpu),
        "--test",
        "1",
        "MODEL.CHECKPOINT",
        str(args.checkpoint),
        "DATA_LOADER.BATCH_SIZE",
        str(args.batch_size),
        "DATA_LOADER.NUM_WORKERS",
        str(args.num_workers),
        "DATA_LOADER.PIN_MEMORY",
        "False",
    ]
    if args.cfg_opts:
        cfg_argv.extend(args.cfg_opts)
    try:
        sys.argv = cfg_argv
        cfg = load_cfg()
    finally:
        sys.argv = original_argv
    return cfg


def sanitize_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(scores, EPS, 1.0 - EPS)


def collect_cmert_scores_and_targets(
    cfg,
    model: torch.nn.Module,
    device: torch.device,
    phase: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    model.eval()
    data_loader = torch.utils.data.DataLoader(
        dataset=build_dataset(cfg, phase=phase, tag="StreamInference"),
        batch_size=cfg.DATA_LOADER.BATCH_SIZE,
        num_workers=cfg.DATA_LOADER.NUM_WORKERS,
        pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
    )

    pred_scores: Dict[str, np.ndarray] = {}
    gt_targets: Dict[str, np.ndarray] = {}
    work_rate = int(cfg.MODEL.LSTR.WORK_MEMORY_SAMPLE_RATE)
    ant_samples = int(cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES)
    valid_starts = set(range(work_rate))

    with torch.no_grad():
        for data in tqdm(data_loader, desc=f"CMeRT-{phase}"):
            target, _, _ = data[-4]
            score = model(*[x.to(device) for x in data[:-4]])
            score = score_to_prob(
                score[0][-1],
                multi_label=cfg.MODEL.MULTI_LABEL,
                dim=-1,
            ).cpu().numpy()

            for bs, (session, query_indices, num_frames) in enumerate(zip(*data[-3:])):
                session_key = str(session)
                frame_count = int(num_frames)
                indices = query_indices.cpu().numpy().astype(np.int64)
                target_bs = target[bs].cpu().numpy().astype(np.float32)

                if session_key not in pred_scores:
                    pred_scores[session_key] = np.zeros((frame_count, cfg.DATA.NUM_CLASSES), dtype=np.float32)
                    gt_targets[session_key] = np.zeros((frame_count, cfg.DATA.NUM_CLASSES), dtype=np.float32)

                if int(query_indices[0]) in valid_starts:
                    pred_scores[session_key][indices] = score[bs][: len(indices)]
                    gt_targets[session_key][indices] = target_bs
                else:
                    pred_scores[session_key][indices[-1]] = score[bs][-1 - ant_samples]
                    gt_targets[session_key][indices[-1]] = target_bs[-1]

    for key in list(pred_scores.keys()):
        pred_scores[key] = sanitize_scores(pred_scores[key]).astype(np.float32)
        gt_targets[key] = np.nan_to_num(gt_targets[key], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return pred_scores, gt_targets


def load_scores_from_dir(score_dir: Path) -> Dict[str, np.ndarray]:
    scores: Dict[str, np.ndarray] = {}
    for npy_path in sorted(score_dir.glob("*.npy")):
        scores[npy_path.stem] = sanitize_scores(np.load(npy_path)).astype(np.float32)
    if not scores:
        raise RuntimeError(f"No .npy score files found in: {score_dir}")
    return scores


def save_scores_to_dir(scores: Dict[str, np.ndarray], score_dir: Path) -> None:
    score_dir.mkdir(parents=True, exist_ok=True)
    for session_id, arr in scores.items():
        np.save(score_dir / f"{session_id}.npy", arr.astype(np.float32))


def build_ground_truth_by_video(
    annotations_by_video: Dict[str, List[Dict[str, float]]],
    se_mode: str,
    time_offset: float,
) -> Dict[str, List[Dict[str, float]]]:
    gt_by_video: Dict[str, List[Dict[str, float]]] = {}
    for video_uid, raw_events in annotations_by_video.items():
        events = []
        for item in raw_events:
            events.append({"label": item["label"], "phase": "start", "time": item["start"]})
            events.append({"label": item["label"], "phase": "end", "time": item["end"]})
        conversation = conversation_from_events(events, time_offset=time_offset, se_mode=se_mode)
        gt_labels = []
        for msg in conversation:
            if msg.get("role") == "assistant":
                gt_labels.append(
                    {
                        "content": str(msg.get("content", "")),
                        "time": float(msg.get("time", 0.0)),
                    }
                )
        gt_by_video[video_uid] = gt_labels
    return gt_by_video


def build_default_protocol_rank(
    annotations_by_video: Dict[str, List[Dict[str, float]]],
    video_uids: Sequence[str],
) -> Dict[str, int]:
    starts_by_label: Dict[str, List[float]] = {}
    for video_uid in video_uids:
        for evt in annotations_by_video.get(video_uid, []):
            starts_by_label.setdefault(evt["label"], []).append(float(evt["start"]))
    if not starts_by_label:
        return {}
    sorted_labels = sorted(starts_by_label.keys(), key=lambda lbl: float(np.median(starts_by_label[lbl])))
    return {label: idx for idx, label in enumerate(sorted_labels)}


def valid_class_mask(num_classes: int, include_background: bool, ignore_index: int) -> np.ndarray:
    mask = np.ones((num_classes,), dtype=bool)
    if not include_background and num_classes > 0:
        mask[0] = False
    if 0 <= ignore_index < num_classes:
        mask[ignore_index] = False
    return mask


def decode_multilabel_threshold(
    scores: np.ndarray,
    thresholds: np.ndarray,
    class_mask: np.ndarray,
) -> List[List[int]]:
    labels_by_frame: List[List[int]] = []
    for row in scores:
        active = np.where((row >= thresholds) & class_mask)[0].astype(int).tolist()
        labels_by_frame.append(active)
    return labels_by_frame


def decode_hysteresis(
    scores: np.ndarray,
    on_thresholds: np.ndarray,
    off_thresholds: np.ndarray,
    class_mask: np.ndarray,
) -> List[List[int]]:
    state = np.zeros(scores.shape[1], dtype=bool)
    labels_by_frame: List[List[int]] = []
    valid_indices = np.where(class_mask)[0].astype(int)
    for row in scores:
        for c in valid_indices:
            if not state[c] and row[c] >= on_thresholds[c]:
                state[c] = True
            elif state[c] and row[c] < off_thresholds[c]:
                state[c] = False
        labels_by_frame.append(np.where(state & class_mask)[0].astype(int).tolist())
    return labels_by_frame


def decode_lookahead(
    scores: np.ndarray,
    thresholds: np.ndarray,
    class_mask: np.ndarray,
    window: int,
    min_hits: int,
) -> List[List[int]]:
    num_frames, num_classes = scores.shape
    active = np.zeros((num_frames, num_classes), dtype=bool)
    valid_indices = np.where(class_mask)[0].astype(int)
    for c in valid_indices:
        is_active = False
        for t in range(num_frames):
            if not is_active:
                if scores[t, c] >= thresholds[c]:
                    end = min(num_frames, t + max(1, window))
                    hits = int(np.sum(scores[t:end, c] >= thresholds[c]))
                    if hits >= min_hits:
                        is_active = True
            else:
                if scores[t, c] < thresholds[c]:
                    is_active = False
            active[t, c] = is_active
    labels_by_frame = []
    for t in range(num_frames):
        labels_by_frame.append(np.where(active[t] & class_mask)[0].astype(int).tolist())
    return labels_by_frame


def apply_mutex_pairs(
    labels_by_frame: List[List[int]],
    scores: np.ndarray,
    mutex_pairs: Sequence[Tuple[int, int]],
) -> List[List[int]]:
    if not mutex_pairs:
        return labels_by_frame
    resolved: List[List[int]] = []
    for t, active in enumerate(labels_by_frame):
        active_set = set(active)
        for a, b in mutex_pairs:
            if a in active_set and b in active_set:
                if scores[t, a] >= scores[t, b]:
                    active_set.discard(b)
                else:
                    active_set.discard(a)
        resolved.append(sorted(active_set))
    return resolved


def ema_smooth(scores: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    if alpha <= 0.0:
        return scores.copy()
    smoothed = np.empty_like(scores, dtype=np.float32)
    smoothed[0] = scores[0]
    for t in range(1, scores.shape[0]):
        smoothed[t] = alpha * scores[t] + (1.0 - alpha) * smoothed[t - 1]
    return sanitize_scores(smoothed)


def apply_temperature(scores: np.ndarray, temperature: float) -> np.ndarray:
    temperature = max(float(temperature), EPS)
    logits = np.log(np.clip(scores, EPS, 1.0 - EPS) / np.clip(1.0 - scores, EPS, 1.0))
    calibrated = 1.0 / (1.0 + np.exp(-logits / temperature))
    return sanitize_scores(calibrated.astype(np.float32))


def fit_temperature(
    scores_all: np.ndarray,
    targets_all: np.ndarray,
    class_mask: np.ndarray,
    candidates: Sequence[float],
) -> float:
    valid = class_mask.astype(bool)
    if not np.any(valid):
        return 1.0
    y = targets_all[:, valid]
    p = np.clip(scores_all[:, valid], EPS, 1.0 - EPS)
    logits = np.log(p / (1.0 - p))
    best_t = 1.0
    best_loss = float("inf")
    for t in candidates:
        p_t = 1.0 / (1.0 + np.exp(-logits / max(t, EPS)))
        p_t = np.clip(p_t, EPS, 1.0 - EPS)
        loss = -np.mean(y * np.log(p_t) + (1.0 - y) * np.log(1.0 - p_t))
        if loss < best_loss:
            best_loss = float(loss)
            best_t = float(t)
    return best_t


def f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = float(np.sum((y_true == 1) & (y_pred == 1)))
    fp = float(np.sum((y_true == 0) & (y_pred == 1)))
    fn = float(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2.0 * tp + fp + fn
    if denom <= 0.0:
        return 0.0
    return 2.0 * tp / denom


def fit_per_class_thresholds(
    scores_all: np.ndarray,
    targets_all: np.ndarray,
    class_mask: np.ndarray,
    global_threshold: float,
    threshold_grid: Sequence[float],
) -> np.ndarray:
    num_classes = scores_all.shape[1]
    thresholds = np.full((num_classes,), float(global_threshold), dtype=np.float32)
    for c in range(num_classes):
        if not class_mask[c]:
            continue
        y = targets_all[:, c].astype(np.int32)
        if int(y.sum()) == 0:
            continue
        best_thr = float(global_threshold)
        best_f1 = -1.0
        for thr in threshold_grid:
            y_hat = (scores_all[:, c] >= thr).astype(np.int32)
            f1 = f1_binary(y, y_hat)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(thr)
        thresholds[c] = best_thr
    return thresholds


def derive_mutex_pairs(
    targets_all: np.ndarray,
    class_mask: np.ndarray,
    max_cooccur_frac: float,
    min_positive: int,
) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    valid_indices = np.where(class_mask)[0].astype(int).tolist()
    if len(valid_indices) < 2:
        return pairs
    for i_idx in range(len(valid_indices)):
        i = valid_indices[i_idx]
        pos_i = int(np.sum(targets_all[:, i] > 0.5))
        if pos_i < min_positive:
            continue
        for j in valid_indices[i_idx + 1 :]:
            pos_j = int(np.sum(targets_all[:, j] > 0.5))
            if pos_j < min_positive:
                continue
            co = int(np.sum((targets_all[:, i] > 0.5) & (targets_all[:, j] > 0.5)))
            denom = max(1, min(pos_i, pos_j))
            frac = float(co) / float(denom)
            if frac <= max_cooccur_frac:
                pairs.append((i, j))
    return pairs


def labels_to_dense_history(
    video_uid: str,
    labels_by_frame: List[List[int]],
    class_names: Sequence[str],
    fps: float,
) -> Dict:
    conversation = []
    for frame_idx, class_indices in enumerate(labels_by_frame):
        labels = [class_names[idx] for idx in class_indices]
        conversation.append(
            {
                "role": "assistant",
                "content": ", ".join(labels),
                "time": float(frame_idx) / float(fps),
                "fps": -1.0,
                "cost": -1.0,
            }
        )
    return {
        "video_path": video_uid,
        "frame_fps": float(fps),
        "conversation": conversation,
    }


def sparse_to_segments(sparse_history: Dict, video_end_time: float) -> List[Segment]:
    open_starts: Dict[str, float] = {}
    segments: List[Segment] = []
    msgs = sorted(
        [m for m in sparse_history.get("conversation", []) if m.get("role") == "assistant"],
        key=lambda m: float(m.get("time", 0.0)),
    )
    for msg in msgs:
        label = str(msg.get("content", "")).strip()
        phase = str(msg.get("phase", "start"))
        t = float(msg.get("time", 0.0))
        if not label:
            continue
        if phase == "start":
            if label not in open_starts:
                open_starts[label] = t
        elif phase == "end":
            start_t = open_starts.pop(label, None)
            if start_t is not None and t >= start_t:
                segments.append(Segment(label=label, start=start_t, end=t))
    for label, start_t in open_starts.items():
        if video_end_time >= start_t:
            segments.append(Segment(label=label, start=start_t, end=video_end_time))
    segments.sort(key=lambda s: (s.start, s.end, s.label))
    return segments


def segments_to_sparse_history(base_history: Dict, segments: Sequence[Segment]) -> Dict:
    conversation = []
    for seg in sorted(segments, key=lambda s: (s.start, s.end, s.label)):
        conversation.append(
            {
                "role": "assistant",
                "content": seg.label,
                "phase": "start",
                "time": float(seg.start),
                "fps": -1.0,
                "cost": -1.0,
            }
        )
        conversation.append(
            {
                "role": "assistant",
                "content": seg.label,
                "phase": "end",
                "time": float(seg.end),
                "fps": -1.0,
                "cost": -1.0,
            }
        )
    out = dict(base_history)
    out["conversation"] = conversation
    return out


def filter_min_duration(segments: Sequence[Segment], min_duration_sec: float) -> List[Segment]:
    return [seg for seg in segments if (seg.end - seg.start) >= min_duration_sec]


def merge_short_gaps(segments: Sequence[Segment], max_gap_sec: float) -> List[Segment]:
    by_label: Dict[str, List[Segment]] = {}
    for seg in segments:
        by_label.setdefault(seg.label, []).append(seg)
    merged: List[Segment] = []
    for label, segs in by_label.items():
        segs = sorted(segs, key=lambda s: (s.start, s.end))
        cur = segs[0]
        for nxt in segs[1:]:
            if (nxt.start - cur.end) <= max_gap_sec:
                cur = Segment(label=label, start=cur.start, end=max(cur.end, nxt.end))
            else:
                merged.append(cur)
                cur = nxt
        merged.append(cur)
    merged.sort(key=lambda s: (s.start, s.end, s.label))
    return merged


def apply_protocol_order(
    segments: Sequence[Segment],
    rank_by_label: Dict[str, int],
    max_backtrack: int,
    max_jump: int,
) -> List[Segment]:
    if not rank_by_label:
        return list(segments)
    kept: List[Segment] = []
    last_rank: Optional[int] = None
    for seg in sorted(segments, key=lambda s: (s.start, s.end, s.label)):
        rank = rank_by_label.get(seg.label)
        if rank is None:
            kept.append(seg)
            continue
        if last_rank is None:
            kept.append(seg)
            last_rank = rank
            continue
        if rank < (last_rank - max_backtrack):
            continue
        if rank > (last_rank + max_jump):
            continue
        kept.append(seg)
        if rank > last_rank:
            last_rank = rank
    return kept


def evaluate_sparse_histories(
    sparse_by_video: Dict[str, Dict],
    gt_by_video: Dict[str, List[Dict[str, float]]],
    time_threshold: float,
) -> Dict:
    metric_rows: List[Dict[str, float]] = []
    metrics_by_video: Dict[str, Dict] = {}
    metrics_by_collection: Dict[str, List[Dict[str, float]]] = {}
    per_label_metric_rows: Dict[str, List[Dict[str, float]]] = {}
    per_label_collection_rows: Dict[str, Dict[str, List[Dict[str, float]]]] = {}

    for video_uid, sparse_history in sparse_by_video.items():
        gt_labels = gt_by_video.get(video_uid)
        if not gt_labels:
            continue
        predictions = predictions_from_conversation(sparse_history.get("conversation", []))
        overall = evaluate_predictions(gt_labels, predictions, time_threshold)
        by_label = evaluate_predictions_by_label(gt_labels, predictions, time_threshold)
        metric_rows.append(overall)
        metrics_by_video[video_uid] = {"overall": overall, "by_label": by_label}

        for label, row in by_label.items():
            per_label_metric_rows.setdefault(label, []).append(row)

        collection = video_uid.split("/", 1)[0] if "/" in video_uid else "unknown"
        metrics_by_collection.setdefault(collection, []).append(overall)
        per_label_collection_rows.setdefault(collection, {})
        for label, row in by_label.items():
            per_label_collection_rows[collection].setdefault(label, []).append(row)

    metrics_by_video["aggregate"] = aggregate_metrics(metric_rows)
    metrics_by_video["aggregate_per_label"] = {
        label: aggregate_metrics(rows) for label, rows in per_label_metric_rows.items()
    }
    metrics_by_video["collections"] = {
        collection: aggregate_metrics(rows) for collection, rows in metrics_by_collection.items()
    }
    metrics_by_video["collections_per_label"] = {
        collection: {
            label: aggregate_metrics(rows) for label, rows in label_rows.items()
        }
        for collection, label_rows in per_label_collection_rows.items()
    }
    return metrics_by_video


def save_histories(output_dir: Path, histories: Dict[str, Dict], prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for video_uid, history in histories.items():
        out_name = "_".join(Path(video_uid).with_suffix(".json").parts)
        out_path = output_dir / f"{prefix}_{out_name}"
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)


def run_strategy(
    strategy_name: str,
    strategy_tokens: Sequence[str],
    use_ensemble_scores: bool,
    records: Sequence[VideoRecord],
    score_source: Dict[str, np.ndarray],
    class_names: Sequence[str],
    fps: float,
    class_mask: np.ndarray,
    all_steps: Sequence[str],
    min_restart_margin: float,
    threshold_global: float,
    threshold_per_class: np.ndarray,
    mutex_pairs: Sequence[Tuple[int, int]],
    protocol_rank: Dict[str, int],
    args: argparse.Namespace,
    fitted_temperature: float,
) -> Tuple[Dict[str, Dict], Dict[str, object]]:
    strategy_meta: Dict[str, object] = {
        "pipeline_tokens": list(strategy_tokens),
        "uses_ensemble_scores": bool(use_ensemble_scores),
    }

    if "temperature_scaling" in strategy_tokens:
        strategy_meta["temperature"] = fitted_temperature
    if "ema_smoothing" in strategy_tokens:
        strategy_meta["ema_alpha"] = float(args.ema_alpha)
    if "per_class_threshold" in strategy_tokens:
        strategy_meta["per_class_thresholds"] = threshold_per_class.tolist()
    if "hysteresis" in strategy_tokens:
        strategy_meta["hysteresis_delta"] = float(args.hysteresis_delta)
    if "lookahead_confirmation" in strategy_tokens:
        strategy_meta["lookahead_window"] = int(args.lookahead_window)
        strategy_meta["lookahead_min_hits"] = int(args.lookahead_min_hits)
    if "cooccurrence_mutex" in strategy_tokens:
        strategy_meta["mutex_pair_count"] = int(len(mutex_pairs))
    if "min_duration_filter" in strategy_tokens:
        strategy_meta["min_duration_sec"] = float(args.min_duration_sec)
    if "gap_merge" in strategy_tokens:
        strategy_meta["gap_merge_sec"] = float(args.gap_merge_sec)
    if "protocol_order" in strategy_tokens:
        strategy_meta["protocol_max_backtrack"] = int(args.protocol_max_backtrack)
        strategy_meta["protocol_max_jump"] = int(args.protocol_max_jump)
        strategy_meta["protocol_rank_size"] = int(len(protocol_rank))

    segment_ops = [tok for tok in strategy_tokens if tok in {"min_duration_filter", "gap_merge", "protocol_order"}]
    sparse_by_video: Dict[str, Dict] = {}

    for rec in records:
        scores = score_source[rec.session_id]
        thresholds = np.full((scores.shape[1],), float(threshold_global), dtype=np.float32)
        used_scores = scores
        labels_by_frame: Optional[List[List[int]]] = None

        for token in strategy_tokens:
            if token == "temperature_scaling":
                used_scores = apply_temperature(used_scores, fitted_temperature)
            elif token == "ema_smoothing":
                used_scores = ema_smooth(used_scores, alpha=float(args.ema_alpha))
            elif token == "per_class_threshold":
                thresholds = threshold_per_class
            elif token == "hysteresis":
                on_th = np.clip(thresholds + float(args.hysteresis_delta), 0.0, 1.0)
                off_th = np.clip(thresholds - float(args.hysteresis_delta), 0.0, 1.0)
                labels_by_frame = decode_hysteresis(used_scores, on_th, off_th, class_mask)
            elif token == "lookahead_confirmation":
                labels_by_frame = decode_lookahead(
                    used_scores,
                    thresholds,
                    class_mask,
                    window=int(args.lookahead_window),
                    min_hits=int(args.lookahead_min_hits),
                )
            elif token == "cooccurrence_mutex":
                if labels_by_frame is None:
                    labels_by_frame = decode_multilabel_threshold(used_scores, thresholds, class_mask)
                labels_by_frame = apply_mutex_pairs(labels_by_frame, used_scores, mutex_pairs)

        if labels_by_frame is None:
            labels_by_frame = decode_multilabel_threshold(used_scores, thresholds, class_mask)

        dense_history = labels_to_dense_history(
            video_uid=rec.video_uid,
            labels_by_frame=labels_by_frame,
            class_names=class_names,
            fps=fps,
        )
        sparse_history = apply_fusion_smoothing(
            dense_history=dense_history,
            all_steps=all_steps,
            min_restart_margin=float(min_restart_margin),
        )

        if segment_ops:
            video_end_time = max(0.0, (float(scores.shape[0]) - 1.0) / float(fps))
            segments = sparse_to_segments(sparse_history, video_end_time=video_end_time)
            for op in segment_ops:
                if op == "min_duration_filter":
                    segments = filter_min_duration(segments, min_duration_sec=float(args.min_duration_sec))
                elif op == "gap_merge":
                    segments = merge_short_gaps(segments, max_gap_sec=float(args.gap_merge_sec))
                elif op == "protocol_order":
                    segments = apply_protocol_order(
                        segments,
                        rank_by_label=protocol_rank,
                        max_backtrack=int(args.protocol_max_backtrack),
                        max_jump=int(args.protocol_max_jump),
                    )
            sparse_history = segments_to_sparse_history(sparse_history, segments)

        sparse_by_video[rec.video_uid] = sparse_history

    return sparse_by_video, strategy_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark postprocessing strategies for CMeRT BloodDraw fusion evaluation."
    )
    parser.add_argument("--config-file", required=True, help="CMeRT yaml config path")
    parser.add_argument("--checkpoint", required=True, help="Primary checkpoint path (.pth)")
    parser.add_argument("--ensemble-checkpoints", default="", help="Optional CSV list of additional checkpoints")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--phase", default="test", choices=["train", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-sessions", type=int, default=0, help="0 means all sessions")

    parser.add_argument("--annotation-file", required=True, help="CSV list of annotation json files")
    parser.add_argument("--video-url-map", default="", help="CSV list of video_url_to_path.json files")
    parser.add_argument(
        "--session-index-csv",
        default=str(REPO_ROOT / "data/BloodDraw/session_index.csv"),
        help="session_id to video_path mapping CSV",
    )
    parser.add_argument(
        "--video-root",
        default="",
        help="If provided, video_path in session_index.csv is converted to relative path under this root",
    )

    parser.add_argument("--output-dir", required=True, help="Directory for strategy metrics outputs")
    parser.add_argument("--save-score-dir", default="", help="Optional folder to dump per-session score npy")
    parser.add_argument("--load-score-dir", default="", help="Optional folder with precomputed per-session score npy")
    parser.add_argument("--save-predictions", action="store_true", help="Write sparse JSON per strategy")
    parser.add_argument("--time-threshold", type=float, default=1.0)
    parser.add_argument("--min-restart-margin", type=float, default=1.0)
    parser.add_argument("--gt-time-offset", type=float, default=0.5)
    parser.add_argument("--se-mode", choices=["start", "gt_end_model_start"], default="start")

    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--include-background", action="store_true")
    parser.add_argument(
        "--strategies",
        default="baseline,per_class_threshold,hysteresis,ema_smoothing,min_duration_filter,gap_merge,protocol_order,cooccurrence_mutex,lookahead_confirmation,temperature_scaling,checkpoint_ensemble",
        help=(
            "CSV strategy list; use 'all' for default list. "
            "Composite pipelines are supported with '+', e.g. "
            "'per_class_threshold+hysteresis+cooccurrence_mutex'."
        ),
    )
    parser.add_argument(
        "--summary-sort-key",
        choices=["f1_score", "complete_accuracy", "temporal_recall", "precision", "recall"],
        default="f1_score",
        help="Primary key used to rank strategy_summary outputs.",
    )

    parser.add_argument("--threshold-grid", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8")
    parser.add_argument("--temperature-candidates", default="0.5,0.75,1.0,1.25,1.5,2.0,3.0")
    parser.add_argument("--hysteresis-delta", type=float, default=0.1)
    parser.add_argument("--ema-alpha", type=float, default=0.4)
    parser.add_argument("--min-duration-sec", type=float, default=0.75)
    parser.add_argument("--gap-merge-sec", type=float, default=0.75)
    parser.add_argument("--cooccur-max-frac", type=float, default=0.0)
    parser.add_argument("--cooccur-min-positive", type=int, default=20)
    parser.add_argument("--lookahead-window", type=int, default=4)
    parser.add_argument("--lookahead-min-hits", type=int, default=2)
    parser.add_argument("--protocol-max-backtrack", type=int, default=1)
    parser.add_argument("--protocol-max-jump", type=int, default=4)
    parser.add_argument("--cfg-opts", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    os.chdir(REPO_ROOT)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_file = Path(args.config_file).resolve()
    primary_checkpoint = Path(args.checkpoint).resolve()
    if not config_file.exists():
        raise FileNotFoundError(config_file)
    if not primary_checkpoint.exists() and not args.load_score_dir:
        raise FileNotFoundError(primary_checkpoint)

    annotation_files = [Path(p).resolve() for p in parse_csv_list(args.annotation_file)]
    if not annotation_files:
        raise ValueError("No annotation files provided")
    for ann_file in annotation_files:
        if not ann_file.exists():
            raise FileNotFoundError(ann_file)
    video_url_map_files = resolve_video_map_files(annotation_files, args.video_url_map)
    annotations_by_video = load_labelstudio_annotations(annotation_files, video_url_map_files)

    cfg = build_cfg_from_args(args)
    device = setup_environment(cfg)
    LOGGER.info("Using device: %s", device)

    # Collect scores.
    pred_scores: Dict[str, np.ndarray]
    gt_targets: Dict[str, np.ndarray]
    ensemble_scores: Optional[Dict[str, np.ndarray]] = None
    ensemble_ckpts = [Path(p).resolve() for p in parse_csv_list(args.ensemble_checkpoints)] if args.ensemble_checkpoints else []

    if args.load_score_dir:
        load_score_dir = Path(args.load_score_dir).resolve()
        if not load_score_dir.exists():
            raise FileNotFoundError(load_score_dir)
        pred_scores = load_scores_from_dir(load_score_dir)
        LOGGER.info("Loaded %d score files from %s", len(pred_scores), load_score_dir)

        # Build gt targets directly from target_perframe for sessions we loaded.
        gt_targets = {}
        target_root = Path(cfg.DATA.DATA_ROOT) / cfg.INPUT.TARGET_PERFRAME
        for session_id in pred_scores.keys():
            target_path = target_root / f"{session_id}.npy"
            if not target_path.exists():
                raise FileNotFoundError(target_path)
            gt_targets[session_id] = np.load(target_path).astype(np.float32)
    else:
        model = build_model(cfg, device)
        checkpoints = [primary_checkpoint] + ensemble_ckpts
        all_score_maps: List[Dict[str, np.ndarray]] = []
        gt_targets = {}
        for ckpt in checkpoints:
            if not ckpt.exists():
                raise FileNotFoundError(ckpt)
            cfg.defrost()
            cfg.MODEL.CHECKPOINT = str(ckpt)
            cfg.freeze()
            checkpointer = setup_checkpointer(cfg, phase="test")
            checkpointer.load(model)
            cur_scores, cur_targets = collect_cmert_scores_and_targets(cfg, model, device, phase=args.phase)
            all_score_maps.append(cur_scores)
            if not gt_targets:
                gt_targets = cur_targets
            LOGGER.info("Collected predictions for %d sessions from %s", len(cur_scores), ckpt)

        pred_scores = all_score_maps[0]
        if len(all_score_maps) > 1:
            common_sessions = set(pred_scores.keys())
            for score_map in all_score_maps[1:]:
                common_sessions &= set(score_map.keys())
            if not common_sessions:
                raise RuntimeError("No common sessions across checkpoints for ensembling.")
            pred_scores = {k: pred_scores[k] for k in common_sessions}
            gt_targets = {k: gt_targets[k] for k in common_sessions}
            ensemble_scores = {}
            for session_id in sorted(common_sessions):
                stack = np.stack([m[session_id] for m in all_score_maps], axis=0)
                ensemble_scores[session_id] = sanitize_scores(np.mean(stack, axis=0))
            LOGGER.info("Prepared ensemble scores across %d checkpoints", len(all_score_maps))

    if args.max_sessions and args.max_sessions > 0:
        keep = set(sorted(pred_scores.keys())[: args.max_sessions])
        pred_scores = {k: v for k, v in pred_scores.items() if k in keep}
        gt_targets = {k: v for k, v in gt_targets.items() if k in keep}
        if ensemble_scores is not None:
            ensemble_scores = {k: v for k, v in ensemble_scores.items() if k in keep}
        LOGGER.info("Trimmed sessions to %d", len(pred_scores))

    if args.save_score_dir:
        save_score_dir = Path(args.save_score_dir).resolve()
        save_scores_to_dir(pred_scores, save_score_dir)
        LOGGER.info("Saved scores to %s", save_score_dir)

    session_index_csv = Path(args.session_index_csv).resolve()
    if not session_index_csv.exists():
        raise FileNotFoundError(session_index_csv)
    video_root = Path(args.video_root).resolve() if args.video_root else None
    session_to_video_uid = load_session_to_video_uid_map(session_index_csv, video_root)

    gt_by_video = build_ground_truth_by_video(
        annotations_by_video=annotations_by_video,
        se_mode=args.se_mode,
        time_offset=float(args.gt_time_offset),
    )

    records: List[VideoRecord] = []
    for session_id, scores in pred_scores.items():
        video_uid = session_to_video_uid.get(session_id)
        if not video_uid:
            continue
        if video_uid not in gt_by_video:
            continue
        target = gt_targets.get(session_id)
        if target is None:
            continue
        if target.shape[0] != scores.shape[0]:
            min_len = min(target.shape[0], scores.shape[0])
            target = target[:min_len]
            scores = scores[:min_len]
        records.append(
            VideoRecord(
                session_id=session_id,
                video_uid=video_uid,
                scores=scores.astype(np.float32),
                targets=target.astype(np.float32),
            )
        )

    if not records:
        raise RuntimeError("No evaluable session/video records found after mapping to ground truth.")
    LOGGER.info("Evaluating %d video records", len(records))

    num_classes = int(cfg.DATA.NUM_CLASSES)
    ignore_index = int(cfg.DATA.IGNORE_INDEX) if cfg.DATA.IGNORE_INDEX is not None else -1
    class_mask = valid_class_mask(
        num_classes=num_classes,
        include_background=bool(args.include_background),
        ignore_index=ignore_index,
    )
    class_names = list(cfg.DATA.CLASS_NAMES)
    fps = float(cfg.DATA.FPS)
    all_steps = sorted({evt["label"] for v in annotations_by_video.values() for evt in v})

    scores_all = np.concatenate([rec.scores for rec in records], axis=0)
    targets_all = np.concatenate([rec.targets for rec in records], axis=0)
    threshold_grid = parse_float_list(args.threshold_grid)
    threshold_per_class = fit_per_class_thresholds(
        scores_all=scores_all,
        targets_all=targets_all,
        class_mask=class_mask,
        global_threshold=float(args.score_threshold),
        threshold_grid=threshold_grid,
    )
    temperature_candidates = parse_float_list(args.temperature_candidates)
    fitted_temperature = fit_temperature(
        scores_all=scores_all,
        targets_all=targets_all,
        class_mask=class_mask,
        candidates=temperature_candidates,
    )
    mutex_pairs = derive_mutex_pairs(
        targets_all=targets_all,
        class_mask=class_mask,
        max_cooccur_frac=float(args.cooccur_max_frac),
        min_positive=int(args.cooccur_min_positive),
    )
    protocol_rank = build_default_protocol_rank(
        annotations_by_video=annotations_by_video,
        video_uids=[rec.video_uid for rec in records],
    )

    default_strategies = [
        "baseline",
        "per_class_threshold",
        "hysteresis",
        "ema_smoothing",
        "min_duration_filter",
        "gap_merge",
        "protocol_order",
        "cooccurrence_mutex",
        "lookahead_confirmation",
        "temperature_scaling",
        "per_class_threshold+hysteresis",
        "per_class_threshold+cooccurrence_mutex",
        "per_class_threshold+lookahead_confirmation",
        "per_class_threshold+hysteresis+cooccurrence_mutex",
        "per_class_threshold+cooccurrence_mutex+min_duration_filter",
        "checkpoint_ensemble",
        "checkpoint_ensemble+per_class_threshold",
    ]
    if args.strategies.strip().lower() == "all":
        strategies = list(default_strategies)
    else:
        requested = parse_str_list(args.strategies)
        if any(item.strip().lower() == "all" for item in requested):
            strategies = list(default_strategies)
            extras = [item for item in requested if item.strip().lower() != "all"]
            for item in extras:
                if item not in strategies:
                    strategies.append(item)
        else:
            strategies = requested

    summary_rows: List[Dict[str, object]] = []
    strategy_outputs_dir = output_dir / "strategy_metrics"
    strategy_outputs_dir.mkdir(parents=True, exist_ok=True)

    for strategy_name in strategies:
        strategy_tokens, use_ensemble_scores = parse_strategy_tokens(strategy_name)
        if use_ensemble_scores and ensemble_scores is None:
            LOGGER.info(
                "Skipping strategy '%s' (requires ensemble scores, but no --ensemble-checkpoints provided)",
                strategy_name,
            )
            continue
        score_source = ensemble_scores if use_ensemble_scores else pred_scores
        assert score_source is not None

        sparse_histories, strategy_meta = run_strategy(
            strategy_name=strategy_name,
            strategy_tokens=strategy_tokens,
            use_ensemble_scores=use_ensemble_scores,
            records=records,
            score_source=score_source,
            class_names=class_names,
            fps=fps,
            class_mask=class_mask,
            all_steps=all_steps,
            min_restart_margin=float(args.min_restart_margin),
            threshold_global=float(args.score_threshold),
            threshold_per_class=threshold_per_class,
            mutex_pairs=mutex_pairs,
            protocol_rank=protocol_rank,
            args=args,
            fitted_temperature=fitted_temperature,
        )
        metrics = evaluate_sparse_histories(
            sparse_by_video=sparse_histories,
            gt_by_video=gt_by_video,
            time_threshold=float(args.time_threshold),
        )
        aggregate = metrics.get("aggregate", {})
        row = {
            "strategy": strategy_name,
            "f1_score": float(aggregate.get("f1_score", 0.0)),
            "complete_accuracy": float(aggregate.get("complete_accuracy", 0.0)),
            "temporal_recall": float(aggregate.get("temporal_recall", 0.0)),
            "precision": float(aggregate.get("precision", 0.0)),
            "recall": float(aggregate.get("recall", 0.0)),
            "total_ground_truth": int(aggregate.get("total_ground_truth", 0)),
            "total_predictions": int(aggregate.get("total_predictions", 0)),
        }
        summary_rows.append(row)

        strategy_result = {
            "strategy": strategy_name,
            "aggregate": aggregate,
            "meta": strategy_meta,
            "metrics": metrics,
        }
        strategy_metrics_path = strategy_outputs_dir / f"metrics_{strategy_slug(strategy_name)}.json"
        with open(strategy_metrics_path, "w", encoding="utf-8") as handle:
            json.dump(strategy_result, handle, indent=2)

        if args.save_predictions:
            pred_dir = output_dir / "strategy_predictions" / strategy_slug(strategy_name)
            save_histories(pred_dir, sparse_histories, prefix="sparse")

        LOGGER.info(
            "[%s] f1=%.4f complete_acc=%.4f temporal_recall=%.4f",
            strategy_name,
            row["f1_score"],
            row["complete_accuracy"],
            row["temporal_recall"],
        )

    if not summary_rows:
        raise RuntimeError("No strategies were evaluated.")

    summary_rank_fields = [
        args.summary_sort_key,
        "complete_accuracy",
        "f1_score",
        "temporal_recall",
        "precision",
        "recall",
    ]
    # Preserve field order while removing duplicates.
    summary_rank_fields = list(dict.fromkeys(summary_rank_fields))
    summary_rows = sorted(
        summary_rows,
        key=lambda r: tuple(float(r.get(field, 0.0)) for field in summary_rank_fields),
        reverse=True,
    )
    summary_path = output_dir / "strategy_summary.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, indent=2)

    # Also write CSV for easy spreadsheet usage.
    csv_path = output_dir / "strategy_summary.csv"
    headers = [
        "strategy",
        "f1_score",
        "complete_accuracy",
        "temporal_recall",
        "precision",
        "recall",
        "total_ground_truth",
        "total_predictions",
    ]
    with open(csv_path, "w", encoding="utf-8") as handle:
        handle.write(",".join(headers) + "\n")
        for row in summary_rows:
            values = [str(row.get(k, "")) for k in headers]
            handle.write(",".join(values) + "\n")

    meta = {
        "config_file": str(args.config_file),
        "checkpoint": str(args.checkpoint),
        "ensemble_checkpoints": parse_csv_list(args.ensemble_checkpoints) if args.ensemble_checkpoints else [],
        "phase": args.phase,
        "fps": fps,
        "score_threshold": float(args.score_threshold),
        "threshold_grid": threshold_grid,
        "fitted_temperature": fitted_temperature,
        "cooccurrence_pair_count": len(mutex_pairs),
        "protocol_rank_size": len(protocol_rank),
        "records_evaluated": len(records),
        "summary_sort_key": args.summary_sort_key,
        "summary_rank_fields": summary_rank_fields,
        "summary_json": str(summary_path),
        "summary_csv": str(csv_path),
    }
    with open(output_dir / "run_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)

    best = summary_rows[0]
    LOGGER.info(
        "Best strategy: %s (f1=%.4f, complete_acc=%.4f)",
        best["strategy"],
        best["f1_score"],
        best["complete_accuracy"],
    )
    LOGGER.info("Summary: %s", summary_path)


if __name__ == "__main__":
    main()
