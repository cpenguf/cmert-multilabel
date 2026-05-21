#!/usr/bin/env python3
"""Evaluate CMeRT checkpoints with repo-aligned multitags metrics.

Pipeline:
1) Run CMeRT stream inference to get per-frame class probabilities.
2) Optionally smooth/filter per-frame labels and sparse predicted segments.
3) Convert per-frame labels into sparse start/end TaskEvents using ActivityFusion.
4) Write repo-style detection files: detections/<video>.detections.json.
5) Evaluate with the same metric stack as multitags eval_detections:
   - AP/mAP at IoU thresholds
   - complete-accuracy / precision / recall / F1 at time thresholds
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MULTITAGS_COLLAB_SRC = Path(
    "/orange/yonghui.wu/chengpeng/red/PARADIAM/multitags-collab/src"
)

sys.path.append(str(REPO_ROOT / "src"))

from rekognition_online_action_detection.datasets import build_dataset  # noqa: E402
from rekognition_online_action_detection.models import build_model  # noqa: E402
from rekognition_online_action_detection.utils.checkpointer import setup_checkpointer  # noqa: E402
from rekognition_online_action_detection.utils.env import setup_environment  # noqa: E402
from rekognition_online_action_detection.utils.parser import load_cfg  # noqa: E402


LOGGER = logging.getLogger("cmert_repo_eval")


@dataclass
class Segment:
    label: str
    start: float
    end: float


def add_multitags_src(multitags_collab_src: Path) -> None:
    src = multitags_collab_src.resolve()
    if not src.exists():
        raise FileNotFoundError(f"multitags-collab src not found: {src}")
    src_s = str(src)
    if src_s not in sys.path:
        sys.path.insert(0, src_s)


def load_multitags_task_model(model_id: str):
    """Load the multitags task schema across old and new multitags APIs."""
    try:
        from multitags_collab.tasks.task_model import TaskModel

        return TaskModel.from_file(model_id)
    except (ImportError, ModuleNotFoundError):
        from multitags_collab.tasks.task_definition import TaskDefinition

        return TaskDefinition.from_json_file(model_id=model_id)


def parse_csv_list(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_thresholds(raw: str) -> List[float]:
    vals = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    if not vals:
        raise ValueError("At least one time threshold is required.")
    return vals


def score_to_prob(score: torch.Tensor, multi_label: bool = False, dim: int = -1) -> torch.Tensor:
    if multi_label:
        return score.sigmoid()
    return score.softmax(dim=dim)


def build_cfg_from_args(args: argparse.Namespace):
    original_argv = sys.argv[:]
    cfg_argv = [
        "cmert_repo_eval",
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


def collect_cmert_scores(
    cfg,
    model: torch.nn.Module,
    device: torch.device,
    phase: str,
) -> Dict[str, np.ndarray]:
    model.eval()
    data_loader = torch.utils.data.DataLoader(
        dataset=build_dataset(cfg, phase=phase, tag="StreamInference"),
        batch_size=cfg.DATA_LOADER.BATCH_SIZE,
        num_workers=cfg.DATA_LOADER.NUM_WORKERS,
        pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
    )

    pred_scores: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for data in tqdm(data_loader, desc=f"CMeRT-{phase}"):
            score = model(*[x.to(device) for x in data[:-4]])
            score = score_to_prob(
                score[0][-1],
                multi_label=cfg.MODEL.MULTI_LABEL,
                dim=-1,
            ).cpu().numpy()

            for bs, (session, query_indices, num_frames) in enumerate(zip(*data[-3:])):
                session_key = str(session)
                indices = query_indices.cpu().numpy().astype(np.int64)
                frame_count = int(num_frames)

                if session_key not in pred_scores:
                    pred_scores[session_key] = np.zeros((frame_count, cfg.DATA.NUM_CLASSES), dtype=np.float32)

                if query_indices[0] in torch.arange(0, cfg.MODEL.LSTR.WORK_MEMORY_SAMPLE_RATE):
                    pred_scores[session_key][indices] = score[bs][: len(indices)]
                else:
                    pred_scores[session_key][indices[-1]] = score[bs][-1 - cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES]

    return pred_scores


def load_session_to_video_uid_map(session_index_csv: Path, video_root: Optional[Path]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    root_resolved = video_root.resolve() if video_root is not None else None
    fallback_abs_count = 0
    with open(session_index_csv, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"session_id", "video_path"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in {session_index_csv}: {sorted(missing)}")
        for row in reader:
            session_id = row["session_id"].strip()
            video_path_raw = row["video_path"].strip()
            if not session_id or not video_path_raw:
                continue
            video_path = Path(video_path_raw)
            if root_resolved is not None:
                try:
                    video_uid = video_path.resolve().relative_to(root_resolved).as_posix()
                except Exception:
                    fallback_abs_count += 1
                    video_uid = video_path.as_posix()
            else:
                video_uid = video_path.as_posix()
            mapping[session_id] = video_uid
    if root_resolved is not None and fallback_abs_count > 0:
        LOGGER.warning(
            "video_root relative conversion failed for %d session_index entries; "
            "falling back to absolute video_path keys.",
            fallback_abs_count,
        )
    return mapping


def _normalize_video_uid(path_value: str, video_root: Optional[Path]) -> str:
    path_value = path_value.strip()
    if not path_value:
        return ""
    path_obj = Path(path_value)
    if path_obj.is_absolute():
        if video_root is not None:
            try:
                return path_obj.resolve().relative_to(video_root.resolve()).as_posix()
            except Exception:
                return path_obj.as_posix()
        return path_obj.as_posix()
    return path_obj.as_posix()


def load_video_uid_allowlist(video_list_file: Path, video_root: Optional[Path]) -> Set[str]:
    video_uids: Set[str] = set()
    with open(video_list_file, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            normalized = _normalize_video_uid(raw_line, video_root)
            if normalized:
                video_uids.add(normalized)
    return video_uids


def choose_frame_labels(
    score_row: np.ndarray,
    class_names: Sequence[str],
    threshold: float,
    multi_label: bool,
    include_background: bool,
    ignore_index: int,
) -> List[str]:
    if multi_label:
        selected = np.where(score_row >= threshold)[0].tolist()
    else:
        selected = [int(np.argmax(score_row))]

    labels: List[str] = []
    for idx in selected:
        if idx < 0 or idx >= len(class_names):
            continue
        if not include_background and idx == 0:
            continue
        if ignore_index >= 0 and idx == ignore_index:
            continue
        labels.append(class_names[idx])
    return labels


def normalize_video_uid(
    uid: str,
    video_root: Path,
    selected_rel_paths: Set[str],
) -> Optional[str]:
    uid = uid.strip()
    if not uid:
        return None

    if uid in selected_rel_paths:
        return uid

    marker = "multitags-dvc/"
    if marker in uid:
        candidate = uid.split(marker, 1)[1].lstrip("/")
        candidate = candidate.replace("\\", "/")
        if candidate in selected_rel_paths:
            return candidate

    try:
        path_uid = Path(uid)
        if path_uid.is_absolute():
            rel = path_uid.resolve().relative_to(video_root.resolve())
            candidate = rel.as_posix()
            if candidate in selected_rel_paths:
                return candidate
    except Exception:
        pass

    matches = [p for p in selected_rel_paths if p.endswith(uid)]
    if len(matches) == 1:
        return matches[0]
    return None


def align_video_url_maps(
    annotation_files: Sequence[Path],
    video_url_map_files: Sequence[Path],
) -> List[Optional[Path]]:
    if not video_url_map_files:
        return [None] * len(annotation_files)

    if len(video_url_map_files) == 1 and len(annotation_files) > 1:
        return [video_url_map_files[0]] * len(annotation_files)

    if len(video_url_map_files) != len(annotation_files):
        raise ValueError(
            "Number of video URL maps must be 0, 1, or match number of annotation files."
        )
    return list(video_url_map_files)


def build_gt_df_from_annotation_files(
    *,
    dataset_config,
    inference_config,
    annotation_files: Sequence[Path],
    video_url_map_files: Sequence[Optional[Path]],
    annotation_assumed_fps: float,
    only_required: bool,
):
    from multitags_collab.action_detection.annotation_reader import ActionAnnotationReader
    from multitags_collab.action_detection.activity_fusion.utils import events_to_interval_df
    from multitags_collab.action_detection.types import ActionEventsForVideo, TaskEvent

    task_model = load_multitags_task_model(inference_config.task_model_id)
    annotation_reader = ActionAnnotationReader(task_model)
    selected_rel_paths = {spec.path.as_posix() for spec in dataset_config.video_specs}

    events_by_video_rel: Dict[str, List[TaskEvent]] = {}
    for annotation_file, map_file in zip(annotation_files, video_url_map_files):
        url_map: Dict[str, str] = {}
        if map_file is not None:
            if not map_file.exists():
                raise FileNotFoundError(map_file)
            with open(map_file, "r", encoding="utf-8") as handle:
                url_map = json.load(handle)

        loaded = annotation_reader.load_annotated_events(
            annotation_file,
            annotation_assumed_fps,
            label_studio_url=None,
            only_required=only_required,
        )
        assert isinstance(loaded, dict)

        for video_url, event_dicts in loaded.items():
            mapped_uid = url_map.get(video_url, video_url)
            normalized_uid = normalize_video_uid(
                mapped_uid, dataset_config.data_dir, selected_rel_paths
            )
            if normalized_uid is None:
                normalized_uid = normalize_video_uid(
                    video_url, dataset_config.data_dir, selected_rel_paths
                )
            if normalized_uid is None:
                continue

            bucket = events_by_video_rel.setdefault(normalized_uid, [])
            for event_dict in event_dicts:
                bucket.append(TaskEvent(event=event_dict, model_id=inference_config.task_model_id))

    ann_dfs = []
    missing = []
    for spec in dataset_config.video_specs:
        key = spec.path.as_posix()
        events = events_by_video_rel.get(key, [])
        if not events:
            missing.append(key)
            continue
        events.sort(key=lambda evt: evt.event["time"])
        ann_df = events_to_interval_df(
            ActionEventsForVideo(
                events=events,
                video_path=spec.path,
                assumed_fps=annotation_assumed_fps,
            ),
            strict="ignore",
        )
        ann_dfs.append(ann_df)

    if missing:
        LOGGER.warning(
            "Ground truth missing for %d selected videos (evaluation skips these): %s",
            len(missing),
            missing[:20],
        )
    if not ann_dfs:
        raise ValueError("No ground-truth intervals could be constructed for selected videos.")

    return pd.concat(ann_dfs, axis=0).reset_index(drop=True)


def evaluate_repo_aligned_with_explicit_annotations(
    *,
    dataset_config,
    inference_config,
    detection_dir: Path,
    output_dir: Path,
    annotation_files: Sequence[Path],
    video_url_map_files: Sequence[Optional[Path]],
    annotation_assumed_fps: float,
    only_required: bool,
    time_thresholds: Sequence[float],
):
    from multitags_collab.action_detection.eval_detections import (
        ALL_ACTION_LABEL,
        evaluate_predictions_single_video,
        get_prediction_df,
    )
    from multitags_collab.action_detection.metrics import wrapper_compute_average_precision

    pred_intervals = get_prediction_df(dataset_config, detection_dir, inference_config, only_required)
    gt_intervals = build_gt_df_from_annotation_files(
        dataset_config=dataset_config,
        inference_config=inference_config,
        annotation_files=annotation_files,
        video_url_map_files=video_url_map_files,
        annotation_assumed_fps=annotation_assumed_fps,
        only_required=only_required,
    )

    common_video_ids = sorted(
        set(pred_intervals["video_id"].tolist()) & set(gt_intervals["video_id"].tolist())
    )
    if not common_video_ids:
        raise ValueError("No overlapping video_ids between predictions and ground truth.")
    pred_intervals = pred_intervals[pred_intervals["video_id"].isin(common_video_ids)]
    gt_intervals = gt_intervals[gt_intervals["video_id"].isin(common_video_ids)]

    action_labels = [
        label
        for label in inference_config.step_event_labels
        if label in gt_intervals["label"].tolist()
    ]

    iou_thresholds = np.array([0.0, 0.05, 0.25, 0.5, 0.75, 0.95])
    ap = wrapper_compute_average_precision(
        gt_intervals,
        pred_intervals,
        tiou_thresholds=iou_thresholds,
        action_labels=action_labels,
    )
    mAP = ap.mean(axis=1)
    records = []
    for cidx, label in enumerate(action_labels):
        record = {"Action Label": label}
        for i, iou_thr in enumerate(iou_thresholds):
            record[f"AP @ {iou_thr:.2f}"] = ap[i, cidx]
        records.append(record)
    overall_record = {"Action Label": ALL_ACTION_LABEL}
    for i, iou_thr in enumerate(iou_thresholds):
        overall_record[f"AP @ {iou_thr:.2f}"] = mAP[i]
    records.append(overall_record)
    ap_df = pd.DataFrame.from_records(records)

    ca_df = None
    first_th = None
    for time_threshold in time_thresholds:
        rows = []
        for video_id in gt_intervals["video_id"].unique():
            rows.extend(
                evaluate_predictions_single_video(
                    gt_intervals[gt_intervals["video_id"] == video_id],
                    pred_intervals[pred_intervals["video_id"] == video_id],
                    video_id=video_id,
                    time_threshold=float(time_threshold),
                )
            )
        ca_df_th = pd.DataFrame.from_records(rows)
        if ca_df is None:
            ca_df = ca_df_th
            first_th = float(time_threshold)
        else:
            first_suffix = ""
            if first_th is not None:
                first_suffix = f"_{first_th:.1f}s"
                first_th = None
            last_suffix = f"_{float(time_threshold):.1f}s"
            ca_df = ca_df.merge(
                ca_df_th,
                on=("video_id", "Action Label"),
                suffixes=(first_suffix, last_suffix),
            )
    assert ca_df is not None
    ca_df = ca_df.groupby("Action Label").mean(numeric_only=True)

    final_df = ap_df.merge(ca_df, on="Action Label")
    final_csv = output_dir / "eval_results.csv"
    final_xlsx = output_dir / "eval_results.xlsx"
    final_df.to_csv(final_csv)
    final_df.to_excel(final_xlsx)
    LOGGER.info("Saved repo-aligned metrics to %s and %s", final_csv, final_xlsx)


def remap_and_filter_labels(
    raw_labels: Sequence[str],
    *,
    task_model,
    allowed_step_labels: Set[str],
    ignored_step_names: Set[str],
    unknown_counter: Dict[str, int],
) -> List[str]:
    mapped: List[str] = []
    seen: Set[str] = set()
    for raw in raw_labels:
        mapped_label = task_model.remap_label_if_needed(raw)
        if mapped_label in ignored_step_names:
            continue
        if mapped_label not in allowed_step_labels:
            unknown_counter[mapped_label] = unknown_counter.get(mapped_label, 0) + 1
            continue
        if mapped_label not in seen:
            seen.add(mapped_label)
            mapped.append(mapped_label)
    return mapped


def majority_vote_label_filter(label_indices: np.ndarray, window_frames: int) -> np.ndarray:
    """Smooth single-label frame predictions with a centered majority window."""
    window_frames = int(window_frames)
    if window_frames <= 1 or label_indices.size == 0:
        return label_indices
    if window_frames % 2 == 0:
        window_frames += 1

    half_window = window_frames // 2
    max_label = int(np.max(label_indices)) if label_indices.size else 0
    smoothed = np.empty_like(label_indices)
    for idx in range(label_indices.shape[0]):
        lo = max(0, idx - half_window)
        hi = min(label_indices.shape[0], idx + half_window + 1)
        counts = np.bincount(label_indices[lo:hi], minlength=max_label + 1)
        smoothed[idx] = int(np.argmax(counts))
    return smoothed


def apply_switch_margin(label_indices: np.ndarray, scores: np.ndarray, margin: float) -> np.ndarray:
    """Suppress low-confidence single-label class switches.

    A frame can switch from the previous class to a new class only when the
    new class probability exceeds the previous class probability by `margin`.
    """
    margin = float(margin)
    if margin <= 0.0 or label_indices.size <= 1:
        return label_indices

    gated = label_indices.copy()
    for idx in range(1, gated.shape[0]):
        prev_label = int(gated[idx - 1])
        next_label = int(label_indices[idx])
        if next_label == prev_label:
            gated[idx] = next_label
            continue
        prev_score = float(scores[idx, prev_label]) if 0 <= prev_label < scores.shape[1] else 0.0
        next_score = float(scores[idx, next_label]) if 0 <= next_label < scores.shape[1] else 0.0
        if (next_score - prev_score) < margin:
            gated[idx] = prev_label
        else:
            gated[idx] = next_label
    return gated


def events_to_segments(events: Sequence, video_end_time: float) -> List[Segment]:
    open_starts: Dict[str, float] = {}
    segments: List[Segment] = []
    for evt in sorted(events, key=lambda e: float(e.event.get("time", 0.0))):
        label = str(evt.event.get("label", "")).strip()
        phase = str(evt.event.get("phase", "start"))
        event_time = float(evt.event.get("time", 0.0))
        if not label:
            continue
        if phase == "start":
            if label not in open_starts:
                open_starts[label] = event_time
        elif phase == "end":
            start_time = open_starts.pop(label, None)
            if start_time is not None and event_time > start_time:
                segments.append(Segment(label=label, start=start_time, end=event_time))

    for label, start_time in open_starts.items():
        if video_end_time > start_time:
            segments.append(Segment(label=label, start=start_time, end=video_end_time))

    segments.sort(key=lambda seg: (seg.start, seg.end, seg.label))
    return segments


def merge_short_segment_gaps(segments: Sequence[Segment], max_gap_seconds: float) -> List[Segment]:
    max_gap_seconds = float(max_gap_seconds)
    if max_gap_seconds <= 0.0 or not segments:
        return list(segments)

    by_label: Dict[str, List[Segment]] = {}
    for seg in segments:
        by_label.setdefault(seg.label, []).append(seg)

    merged: List[Segment] = []
    for label, label_segments in by_label.items():
        label_segments = sorted(label_segments, key=lambda seg: (seg.start, seg.end))
        current = label_segments[0]
        for next_seg in label_segments[1:]:
            if (next_seg.start - current.end) <= max_gap_seconds:
                current = Segment(
                    label=label,
                    start=current.start,
                    end=max(current.end, next_seg.end),
                )
            else:
                merged.append(current)
                current = next_seg
        merged.append(current)

    merged.sort(key=lambda seg: (seg.start, seg.end, seg.label))
    return merged


def filter_short_segments(segments: Sequence[Segment], min_duration_seconds: float) -> List[Segment]:
    min_duration_seconds = float(min_duration_seconds)
    if min_duration_seconds <= 0.0:
        return list(segments)
    return [
        seg
        for seg in segments
        if (float(seg.end) - float(seg.start)) >= min_duration_seconds
    ]


def enforce_segment_label_order(
    segments: Sequence[Segment],
    label_order: Sequence[str],
    backtrack_tolerance: int,
) -> List[Segment]:
    rank_by_label = {label: idx for idx, label in enumerate(label_order)}
    if not rank_by_label:
        return list(segments)

    kept: List[Segment] = []
    last_rank: Optional[int] = None
    for seg in sorted(segments, key=lambda item: (item.start, item.end, item.label)):
        rank = rank_by_label.get(seg.label)
        if rank is None:
            kept.append(seg)
            continue
        if last_rank is None or rank >= (last_rank - int(backtrack_tolerance)):
            kept.append(seg)
            if last_rank is None or rank > last_rank:
                last_rank = rank
    return kept


def segments_to_events(segments: Sequence[Segment], *, model_id: str, fps: float) -> List:
    from multitags_collab.action_detection.types import TaskEvent

    events = []
    for seg in sorted(segments, key=lambda item: (item.start, item.end, item.label)):
        start_evt = TaskEvent(
            event={"label": seg.label, "phase": "start", "time": float(seg.start)},
            model_id=model_id,
            frame_id=int(round(float(seg.start) * float(fps))),
        )
        end_evt = TaskEvent(
            event={"label": seg.label, "phase": "end", "time": float(seg.end)},
            model_id=model_id,
            frame_id=int(round(float(seg.end) * float(fps))),
        )
        events.extend([start_evt, end_evt])
    events.sort(key=lambda evt: float(evt.event["time"]))
    return events


def postprocess_detection_events(
    events: Sequence,
    *,
    fps: float,
    num_frames: int,
    model_id: str,
    min_segment_duration: float,
    merge_gap: float,
    enforce_label_order: bool,
    order_backtrack_tolerance: int,
    label_order: Sequence[str],
) -> List:
    if (
        float(min_segment_duration) <= 0.0
        and float(merge_gap) <= 0.0
        and not bool(enforce_label_order)
    ):
        return list(events)

    video_end_time = float(max(num_frames - 1, 0)) / float(fps)
    segments = events_to_segments(events, video_end_time=video_end_time)
    original_count = len(segments)
    segments = merge_short_segment_gaps(segments, max_gap_seconds=float(merge_gap))
    segments = filter_short_segments(segments, min_duration_seconds=float(min_segment_duration))
    if enforce_label_order:
        segments = enforce_segment_label_order(
            segments,
            label_order=label_order,
            backtrack_tolerance=int(order_backtrack_tolerance),
        )
    if len(segments) != original_count:
        LOGGER.debug(
            "Postprocessed segments: %d -> %d",
            original_count,
            len(segments),
        )
    return segments_to_events(segments, model_id=model_id, fps=fps)


def scores_to_detection_events(
    scores: np.ndarray,
    *,
    fps: float,
    class_names: Sequence[str],
    threshold: float,
    multi_label: bool,
    include_background: bool,
    ignore_index: int,
    task_model,
    inference_config,
    min_restart_margin: float,
    single_label_smoothing_window: int,
    single_label_switch_margin: float,
    min_segment_duration: float,
    merge_gap: float,
    enforce_label_order: bool,
    order_backtrack_tolerance: int,
    unknown_counter: Dict[str, int],
):
    from multitags_collab.action_detection.activity_fusion.fusion_node import ActivityFusion
    from multitags_collab.action_detection.types import DenseTaskEvent

    fuser_topic = "only_fuser_topic"
    fuser = ActivityFusion(
        [fuser_topic],
        inference_config.step_event_labels,
        min_restart_margin=float(min_restart_margin),
    )

    allowed_step_labels = set(inference_config.step_event_labels)
    ignored_step_names = set(getattr(inference_config, "ignored_step_names", []) or [])

    single_label_indices: Optional[np.ndarray] = None
    if not multi_label:
        single_label_indices = np.argmax(scores, axis=1).astype(np.int64)
        single_label_indices = apply_switch_margin(
            single_label_indices,
            scores=scores,
            margin=float(single_label_switch_margin),
        )
        single_label_indices = majority_vote_label_filter(
            single_label_indices,
            window_frames=int(single_label_smoothing_window),
        )

    events = []
    for frame_idx in range(scores.shape[0]):
        if single_label_indices is not None:
            selected_idx = int(single_label_indices[frame_idx])
            raw_labels = []
            if 0 <= selected_idx < len(class_names):
                if (include_background or selected_idx != 0) and not (
                    ignore_index >= 0 and selected_idx == ignore_index
                ):
                    raw_labels = [class_names[selected_idx]]
        else:
            raw_labels = choose_frame_labels(
                score_row=scores[frame_idx],
                class_names=class_names,
                threshold=threshold,
                multi_label=multi_label,
                include_background=include_background,
                ignore_index=ignore_index,
            )
        mapped_labels = remap_and_filter_labels(
            raw_labels,
            task_model=task_model,
            allowed_step_labels=allowed_step_labels,
            ignored_step_names=ignored_step_names,
            unknown_counter=unknown_counter,
        )
        dense_event = DenseTaskEvent(
            has_step=bool(mapped_labels),
            labels=mapped_labels,
            time=float(frame_idx) / float(fps),
        )
        new_events = fuser.observe_action(fuser_topic, dense_event)
        for evt in new_events:
            evt.model_id = inference_config.task_model_id
            evt.frame_id = int(frame_idx)
        events.extend(new_events)

    events.sort(key=lambda evt: float(evt.event["time"]))
    events = postprocess_detection_events(
        events,
        fps=float(fps),
        num_frames=int(scores.shape[0]),
        model_id=inference_config.task_model_id,
        min_segment_duration=float(min_segment_duration),
        merge_gap=float(merge_gap),
        enforce_label_order=bool(enforce_label_order),
        order_backtrack_tolerance=int(order_backtrack_tolerance),
        label_order=inference_config.step_event_labels,
    )
    return events


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CMeRT checkpoints with repo-aligned multitags metrics."
    )
    parser.add_argument("--config-file", required=True, help="CMeRT yaml config path")
    parser.add_argument("--checkpoint", required=True, help="CMeRT checkpoint path (.pth)")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--phase", default="test", choices=["train", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-sessions", type=int, default=0, help="0 means all sessions")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--include-background", action="store_true")

    parser.add_argument(
        "--multitags-collab-src",
        type=Path,
        default=DEFAULT_MULTITAGS_COLLAB_SRC,
        help="Path to multitags-collab/src",
    )
    parser.add_argument("--inference-config-name", default="ba_inference_v1.yaml")
    parser.add_argument("--task-model-id", default="")
    parser.add_argument("--action-llm-base-url", default="http://127.0.0.1:8000")

    parser.add_argument("--annotation-file", required=True, help="CSV list of annotation json files")
    parser.add_argument("--video-url-map", default="", help="CSV list of video_url_to_path.json files")
    parser.add_argument("--session-index-csv", required=True, help="session_id to video_path mapping CSV")
    parser.add_argument("--video-root", required=True, help="Video dataset root path")
    parser.add_argument(
        "--video-list",
        default="",
        help="Optional txt file with one video path per line (absolute or relative to --video-root).",
    )
    parser.add_argument("--annotation-assumed-fps", type=float, default=30.0)
    parser.add_argument(
        "--only-required",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Match repo default: evaluate only required steps.",
    )
    parser.add_argument("--time-thresholds", default="1.0,3.0,5.0")
    parser.add_argument("--min-restart-margin", type=float, default=1.0)
    parser.add_argument(
        "--single-label-smoothing-window",
        type=int,
        default=1,
        help="Centered majority-vote window in frames for single-label argmax predictions.",
    )
    parser.add_argument(
        "--single-label-switch-margin",
        type=float,
        default=0.0,
        help=(
            "Single-label class switches require new_prob - previous_prob >= this margin. "
            "0 disables the gate."
        ),
    )
    parser.add_argument(
        "--min-segment-duration",
        type=float,
        default=0.0,
        help="Drop predicted sparse segments shorter than this duration in seconds.",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=0.0,
        help="Merge same-label predicted sparse segments separated by at most this many seconds.",
    )
    parser.add_argument(
        "--enforce-label-order",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Drop predicted segments that move backward in inference_config.step_event_labels order.",
    )
    parser.add_argument(
        "--order-backtrack-tolerance",
        type=int,
        default=0,
        help="Allowed backward label-order steps when --enforce-label-order is enabled.",
    )

    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cfg-opts", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    os.chdir(REPO_ROOT)
    config_file = Path(args.config_file).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    session_index_csv = Path(args.session_index_csv).resolve()
    video_root = Path(args.video_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not config_file.exists():
        raise FileNotFoundError(config_file)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not session_index_csv.exists():
        raise FileNotFoundError(session_index_csv)
    if not video_root.exists():
        raise FileNotFoundError(video_root)

    annotation_files = [Path(p).resolve() for p in parse_csv_list(args.annotation_file)]
    if not annotation_files:
        raise ValueError("No annotation files provided")
    for ann_file in annotation_files:
        if not ann_file.exists():
            raise FileNotFoundError(ann_file)
    video_url_map_files = [Path(p).resolve() for p in parse_csv_list(args.video_url_map)]
    for map_file in video_url_map_files:
        if not map_file.exists():
            raise FileNotFoundError(map_file)
    aligned_video_maps = align_video_url_maps(annotation_files, video_url_map_files)

    add_multitags_src(args.multitags_collab_src)
    from multitags_collab.action_detection.types import (  # noqa: E402
        ActionEventsForVideo,
        AnnotationConfig,
        DatasetConfig,
        InferenceConfig,
        VideoSpec,
    )

    if "ACTION_LLM_SERVICE_URL" not in os.environ:
        os.environ["ACTION_LLM_SERVICE_URL"] = args.action_llm_base_url

    overrides = {"mode": "video"}
    if args.task_model_id:
        overrides["task_model_id"] = args.task_model_id
    inference_config = InferenceConfig.from_file(args.inference_config_name, **overrides)
    task_model = load_multitags_task_model(inference_config.task_model_id)
    LOGGER.info("Inference config task_model_id=%s", inference_config.task_model_id)

    cfg = build_cfg_from_args(args)
    device = setup_environment(cfg)
    LOGGER.info("Using device: %s", device)

    model = build_model(cfg, device)
    checkpointer = setup_checkpointer(cfg, phase="test")
    checkpointer.load(model)

    pred_scores = collect_cmert_scores(cfg, model, device, phase=args.phase)
    LOGGER.info("Collected predictions for %d sessions", len(pred_scores))
    if args.max_sessions and args.max_sessions > 0:
        keep = set(sorted(pred_scores.keys())[: args.max_sessions])
        pred_scores = {k: v for k, v in pred_scores.items() if k in keep}
        LOGGER.info("Trimmed to first %d sessions", len(pred_scores))

    session_to_video_uid = load_session_to_video_uid_map(session_index_csv, video_root)
    video_uid_allowlist: Optional[Set[str]] = None
    if args.video_list:
        video_list_file = Path(args.video_list).resolve()
        if not video_list_file.exists():
            raise FileNotFoundError(video_list_file)
        video_uid_allowlist = load_video_uid_allowlist(video_list_file, video_root)
        if not video_uid_allowlist:
            raise RuntimeError(f"--video-list is empty: {video_list_file}")
        LOGGER.info("Loaded %d video ids from --video-list", len(video_uid_allowlist))

    detection_dir = output_dir / "detections"
    detection_dir.mkdir(parents=True, exist_ok=True)

    missing_session_map = 0
    filtered_by_video_list = 0
    unknown_counter: Dict[str, int] = {}
    generated_video_uids: List[str] = []

    for session_id, score_array in tqdm(pred_scores.items(), desc="WriteDetections"):
        video_uid = session_to_video_uid.get(session_id)
        if not video_uid:
            missing_session_map += 1
            continue
        if video_uid_allowlist is not None and video_uid not in video_uid_allowlist:
            filtered_by_video_list += 1
            continue

        events = scores_to_detection_events(
            scores=score_array,
            fps=float(cfg.DATA.FPS),
            class_names=cfg.DATA.CLASS_NAMES,
            threshold=float(args.score_threshold),
            multi_label=bool(cfg.MODEL.MULTI_LABEL),
            include_background=bool(args.include_background),
            ignore_index=int(cfg.DATA.IGNORE_INDEX) if cfg.DATA.IGNORE_INDEX is not None else -1,
            task_model=task_model,
            inference_config=inference_config,
            min_restart_margin=float(args.min_restart_margin),
            single_label_smoothing_window=int(args.single_label_smoothing_window),
            single_label_switch_margin=float(args.single_label_switch_margin),
            min_segment_duration=float(args.min_segment_duration),
            merge_gap=float(args.merge_gap),
            enforce_label_order=bool(args.enforce_label_order),
            order_backtrack_tolerance=int(args.order_backtrack_tolerance),
            unknown_counter=unknown_counter,
        )

        rel_path = Path(video_uid)
        out_path = detection_dir / rel_path.with_suffix(".detections.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = ActionEventsForVideo(
            events=events,
            video_path=rel_path,
            assumed_fps=float(cfg.DATA.FPS),
        )
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(payload.model_dump_json(indent=4))
        generated_video_uids.append(video_uid)

    if missing_session_map:
        LOGGER.warning("Skipped %d sessions due to missing session_index mapping", missing_session_map)
    if video_uid_allowlist is not None:
        LOGGER.info(
            "Video-list filter kept %d sessions and skipped %d sessions",
            len(generated_video_uids),
            filtered_by_video_list,
        )
    if unknown_counter:
        top_unknown = sorted(unknown_counter.items(), key=lambda kv: kv[1], reverse=True)[:20]
        LOGGER.warning("Mapped labels not in task model (top 20): %s", top_unknown)

    unique_video_uids = sorted(set(generated_video_uids))
    if not unique_video_uids:
        raise RuntimeError("No detection files were produced; nothing to evaluate.")

    dataset_config = DatasetConfig(
        data_dir=video_root,
        video_specs=[VideoSpec(path=Path(uid)) for uid in unique_video_uids],
        annotation_config=AnnotationConfig(assumed_fps=float(args.annotation_assumed_fps)),
    )
    LOGGER.info("Prepared dataset_config for %d videos", len(dataset_config.video_specs))

    thresholds = parse_thresholds(args.time_thresholds)
    evaluate_repo_aligned_with_explicit_annotations(
        dataset_config=dataset_config,
        inference_config=inference_config,
        detection_dir=detection_dir,
        output_dir=output_dir,
        annotation_files=annotation_files,
        video_url_map_files=aligned_video_maps,
        annotation_assumed_fps=float(args.annotation_assumed_fps),
        only_required=bool(args.only_required),
        time_thresholds=thresholds,
    )

    meta = {
        "config_file": str(config_file),
        "checkpoint": str(checkpoint),
        "phase": args.phase,
        "num_sessions_predicted": len(pred_scores),
        "num_videos_evaluated": len(unique_video_uids),
        "score_threshold": float(args.score_threshold),
        "time_thresholds": thresholds,
        "only_required": bool(args.only_required),
        "multi_label_model": bool(cfg.MODEL.MULTI_LABEL),
        "min_restart_margin": float(args.min_restart_margin),
        "single_label_smoothing_window": int(args.single_label_smoothing_window),
        "single_label_switch_margin": float(args.single_label_switch_margin),
        "min_segment_duration": float(args.min_segment_duration),
        "merge_gap": float(args.merge_gap),
        "enforce_label_order": bool(args.enforce_label_order),
        "order_backtrack_tolerance": int(args.order_backtrack_tolerance),
    }
    with open(output_dir / "run_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    LOGGER.info("Finished. Outputs written to: %s", output_dir)


if __name__ == "__main__":
    main()
