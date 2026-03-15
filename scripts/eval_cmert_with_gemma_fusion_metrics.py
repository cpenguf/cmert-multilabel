#!/usr/bin/env python3
"""Evaluate CMeRT checkpoints with Gemma-style fusion metrics.

This script:
1) runs CMeRT stream inference to get per-frame class probabilities;
2) converts them to dense conversation JSON files (Gemma-compatible format);
3) applies ActivityFusion-like smoothing to produce sparse start/end events;
4) builds ground-truth conversations from Label Studio annotations;
5) computes the same fusion metrics used in local_video_inference_eval_with_fusion.py.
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
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm


LOGGER = logging.getLogger("cmert_fusion_eval")
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))

from rekognition_online_action_detection.datasets import build_dataset  # noqa: E402
from rekognition_online_action_detection.models import build_model  # noqa: E402
from rekognition_online_action_detection.utils.checkpointer import setup_checkpointer  # noqa: E402
from rekognition_online_action_detection.utils.env import setup_environment  # noqa: E402
from rekognition_online_action_detection.utils.parser import load_cfg  # noqa: E402


@dataclass
class SparseEvent:
    label: str
    phase: str
    time: float


class ActivityFusionSingleTopic:
    """Single-topic variant matching the behavior used in Gemma fusion eval."""

    def __init__(self, all_steps: Sequence[str], min_restart_margin: float = 1.0):
        self.all_steps = list(all_steps)
        self.min_restart_margin = float(min_restart_margin)
        self._last_emitted_by_label: Dict[str, Optional[SparseEvent]] = {
            label: None for label in self.all_steps
        }

    def observe_dense(self, labels: Sequence[str], timestamp: float) -> List[SparseEvent]:
        active = set(labels)
        new_events: List[SparseEvent] = []
        for label in self.all_steps:
            last_evt = self._last_emitted_by_label[label]
            is_active = label in active
            if is_active:
                if last_evt is None:
                    pass
                elif last_evt.phase == "start":
                    continue
                else:
                    margin = float(timestamp) - float(last_evt.time)
                    if margin < self.min_restart_margin:
                        continue
                evt = SparseEvent(label=label, phase="start", time=float(timestamp))
                self._last_emitted_by_label[label] = evt
                new_events.append(evt)
            else:
                if last_evt is None or last_evt.phase == "end":
                    continue
                evt = SparseEvent(label=label, phase="end", time=float(timestamp))
                self._last_emitted_by_label[label] = evt
                new_events.append(evt)
        return new_events


def parse_csv_list(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def score_to_prob(score: torch.Tensor, multi_label: bool = False, dim: int = -1) -> torch.Tensor:
    if multi_label:
        return score.sigmoid()
    return score.softmax(dim=dim)


def build_cfg_from_args(args: argparse.Namespace):
    original_argv = sys.argv[:]
    cfg_argv = [
        "cmert_fusion_eval",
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


def collect_cmert_scores(cfg, model: torch.nn.Module, device: torch.device, phase: str) -> Dict[str, np.ndarray]:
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


def load_labelstudio_annotations(
    annotation_files: Sequence[Path],
    video_url_map_files: Sequence[Optional[Path]],
) -> Dict[str, List[Dict[str, float]]]:
    annotations_by_video: Dict[str, List[Dict[str, float]]] = {}
    for annotation_file, map_file in zip(annotation_files, video_url_map_files):
        with open(annotation_file, "r", encoding="utf-8") as handle:
            tasks = json.load(handle)

        url_map: Dict[str, str] = {}
        if map_file is not None and map_file.exists():
            with open(map_file, "r", encoding="utf-8") as handle:
                url_map = json.load(handle)

        for task in tasks:
            data = task.get("data", {})
            video_url = data.get("video")
            if not video_url:
                continue
            video_uid = url_map.get(video_url, video_url)
            for annotation in task.get("annotations", []):
                for result in annotation.get("result", []):
                    value = result.get("value", {})
                    labels = value.get("labels", [])
                    if not labels:
                        continue
                    label = labels[0]
                    start = float(value.get("start", 0.0))
                    end = float(value.get("end", start))
                    annotations_by_video.setdefault(video_uid, []).append(
                        {"label": label, "start": start, "end": end}
                    )

    for events in annotations_by_video.values():
        events.sort(key=lambda item: item["start"])
    return annotations_by_video


def get_all_unique_labels(annotations_by_video: Dict[str, List[Dict[str, float]]]) -> List[str]:
    labels = set()
    for events in annotations_by_video.values():
        for evt in events:
            labels.add(evt["label"])
    return sorted(labels)


def build_output_path_from_video_uid(video_uid: str, output_dir: Path) -> Path:
    relative = Path(video_uid)
    out_name = "_".join(relative.with_suffix(".json").parts)
    return output_dir / out_name


def normalize_and_split_labels(text: str) -> List[str]:
    if not text:
        return []
    clean_text = text.replace("Minor step: ", "").strip().replace("\n", ",")
    if not clean_text:
        return []
    labels = [part.strip() for part in clean_text.split(",")]
    return [label for label in labels if label]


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


def scores_to_dense_history(
    video_uid: str,
    scores: np.ndarray,
    fps: float,
    class_names: Sequence[str],
    threshold: float,
    multi_label: bool,
    include_background: bool,
    ignore_index: int,
) -> Dict:
    conversation = []
    for frame_idx in range(scores.shape[0]):
        labels = choose_frame_labels(
            score_row=scores[frame_idx],
            class_names=class_names,
            threshold=threshold,
            multi_label=multi_label,
            include_background=include_background,
            ignore_index=ignore_index,
        )
        content = ", ".join(labels)
        conversation.append(
            {
                "role": "assistant",
                "content": content,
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


def apply_fusion_smoothing(
    dense_history: Dict,
    all_steps: Sequence[str],
    min_restart_margin: float,
) -> Dict:
    fuser = ActivityFusionSingleTopic(
        all_steps=all_steps,
        min_restart_margin=min_restart_margin,
    )

    msgs = sorted(
        dense_history.get("conversation", []),
        key=lambda m: float(m.get("time", 0.0)),
    )

    sparse_msgs: List[Dict] = []
    for msg in msgs:
        if msg.get("role") != "assistant":
            continue
        timestamp = float(msg.get("time", 0.0))
        raw_content = msg.get("content", "")
        candidates = normalize_and_split_labels(raw_content)
        current_labels = [lbl for lbl in candidates if lbl in all_steps]
        new_events = fuser.observe_dense(current_labels, timestamp)
        for evt in new_events:
            sparse_msgs.append(
                {
                    "role": "assistant",
                    "content": evt.label,
                    "phase": evt.phase,
                    "time": evt.time,
                    "fps": -1.0,
                    "cost": -1.0,
                }
            )

    sparse_history = dict(dense_history)
    sparse_history["conversation"] = sparse_msgs
    return sparse_history


def conversation_from_events(events: List[Dict], time_offset: float, se_mode: str) -> List[Dict]:
    conversation = []
    first_entry = True
    for event in events:
        label_time = float(event["time"]) + float(time_offset)
        if first_entry:
            conversation.append(
                {
                    "role": "user",
                    "content": "Tell me the labels of the actions you see in this video",
                    "time": label_time,
                }
            )
            first_entry = False

        phase = event["phase"]
        if se_mode == "gt_end_model_start":
            if phase == "start":
                continue
        else:
            if phase == "end":
                continue
        conversation.append(
            {
                "role": "assistant",
                "content": event["label"],
                "time": label_time,
            }
        )
    return conversation


def make_ground_truth_conversations_local(
    output_dir: Path,
    annotations_by_video: Dict[str, List[Dict[str, float]]],
    se_mode: str,
    time_offset: float,
    video_uids: Optional[Sequence[str]] = None,
) -> Path:
    data = []
    missing_gt = 0
    if video_uids is None:
        candidate_uids: List[str] = []
        for dense_file in output_dir.glob("*.json"):
            if dense_file.name.startswith("sparse_"):
                continue
            if dense_file.name == "metrics.json" or dense_file.name.startswith("metrics_"):
                continue
            with open(dense_file, "r", encoding="utf-8") as handle:
                dense_history = json.load(handle)
            video_uid = dense_history.get("video_path")
            if not video_uid:
                LOGGER.warning("Skipping non-dense json without video_path: %s", dense_file)
                continue
            candidate_uids.append(str(video_uid))
    else:
        candidate_uids = list(video_uids)

    for video_uid in candidate_uids:
        raw_events = annotations_by_video.get(video_uid)
        if not raw_events:
            missing_gt += 1
            LOGGER.info("No annotation found for %s; skipping GT conversation", video_uid)
            continue

        events = []
        for item in raw_events:
            events.append({"label": item["label"], "phase": "start", "time": item["start"]})
            events.append({"label": item["label"], "phase": "end", "time": item["end"]})

        conversation = conversation_from_events(events, time_offset=time_offset, se_mode=se_mode)
        data.append({"video_uid": video_uid, "conversation": conversation})

    gt_dir = output_dir / "ground_truth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_path = gt_dir / "gt_conversations.json"
    with open(gt_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=4)
    LOGGER.info(
        "Built GT conversations for %d/%d videos (missing annotations for %d).",
        len(data),
        len(candidate_uids),
        missing_gt,
    )
    return gt_path


def predictions_from_conversation(conversation: List[Dict]) -> List[Dict]:
    predictions = []
    for item in conversation:
        if item.get("role") != "assistant":
            continue
        if "phase" in item and item["phase"] != "start":
            continue
        labels = normalize_and_split_labels(item.get("content", ""))
        current_time = float(item.get("time", 0.0))
        for label in labels:
            predictions.append({"content": label, "time": current_time})
    return predictions


def ground_truth_for_video(ground_truth_labels: List[Dict], video_uid: str) -> List[Dict]:
    ground_truth = []
    for annotation in ground_truth_labels:
        if video_uid != annotation["video_uid"]:
            continue
        for item in annotation.get("conversation", []):
            if item.get("role") == "assistant":
                ground_truth.append(
                    {
                        "content": item.get("content", ""),
                        "time": float(item.get("time", 0.0)),
                    }
                )
    return ground_truth


def evaluate_predictions(
    ground_truth: List[Dict],
    predictions: List[Dict],
    time_threshold: float,
) -> Dict[str, float]:
    total_gt = len(ground_truth)
    total_pred = len(predictions)
    correct_content = 0
    correct_timing = 0
    correct_both = 0
    matched_predictions = set()

    for gt in ground_truth:
        min_time_diff = float("inf")
        for pred in predictions:
            time_diff = abs(pred["time"] - gt["time"])
            if time_diff < min_time_diff:
                min_time_diff = time_diff
        if min_time_diff <= time_threshold:
            correct_timing += 1

        best_match = None
        min_content_time_diff = float("inf")
        for idx, pred in enumerate(predictions):
            if idx in matched_predictions:
                continue
            if pred["content"] != gt["content"]:
                continue
            time_diff = abs(pred["time"] - gt["time"])
            if time_diff < min_content_time_diff:
                min_content_time_diff = time_diff
                best_match = idx
        if best_match is not None:
            matched_predictions.add(best_match)
            correct_content += 1
            if min_content_time_diff <= time_threshold:
                correct_both += 1

    precision = correct_content / total_pred if total_pred else 0.0
    recall = correct_content / total_gt if total_gt else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    temporal_recall = correct_timing / total_gt if total_gt else 0.0
    complete_accuracy = correct_both / total_gt if total_gt else 0.0

    return {
        "total_ground_truth": total_gt,
        "total_predictions": total_pred,
        "correct_content": correct_content,
        "correct_timing": correct_timing,
        "correct_both": correct_both,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "temporal_recall": temporal_recall,
        "complete_accuracy": complete_accuracy,
    }


def evaluate_predictions_by_label(
    ground_truth: List[Dict],
    predictions: List[Dict],
    time_threshold: float,
) -> Dict[str, Dict[str, float]]:
    gt_by_label = {}
    pred_by_label = {}
    for item in ground_truth:
        gt_by_label.setdefault(item["content"], []).append(item)
    for item in predictions:
        pred_by_label.setdefault(item["content"], []).append(item)

    all_labels = set(gt_by_label.keys()) | set(pred_by_label.keys())
    return {
        label: evaluate_predictions(
            gt_by_label.get(label, []),
            pred_by_label.get(label, []),
            time_threshold,
        )
        for label in all_labels
    }


def aggregate_metrics(metric_rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not metric_rows:
        return {}
    totals = {
        "total_ground_truth": 0,
        "total_predictions": 0,
        "correct_content": 0,
        "correct_timing": 0,
        "correct_both": 0,
    }
    for row in metric_rows:
        for key in totals:
            totals[key] += row.get(key, 0)

    total_gt = totals["total_ground_truth"]
    total_pred = totals["total_predictions"]
    precision = totals["correct_content"] / total_pred if total_pred else 0.0
    recall = totals["correct_content"] / total_gt if total_gt else 0.0
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)
    temporal_recall = totals["correct_timing"] / total_gt if total_gt else 0.0
    complete_accuracy = totals["correct_both"] / total_gt if total_gt else 0.0
    return {
        **totals,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "temporal_recall": temporal_recall,
        "complete_accuracy": complete_accuracy,
    }


def evaluate_prediction_dir(
    prediction_dir: Path,
    ground_truth_file: Path,
    time_threshold: float,
    sparse_files: Optional[Sequence[Path]] = None,
) -> Path:
    with open(ground_truth_file, "r", encoding="utf-8") as handle:
        ground_truth = json.load(handle)

    metric_rows = []
    metrics_by_video: Dict[str, Dict] = {}
    metrics_by_collection: Dict[str, List[Dict[str, float]]] = {}
    per_label_metric_rows: Dict[str, List[Dict]] = {}
    per_label_collection_rows: Dict[str, Dict[str, List[Dict]]] = {}

    if sparse_files is None:
        sparse_iterable = sorted(prediction_dir.glob("sparse_*.json"))
    else:
        sparse_iterable = list(sparse_files)

    for sparse_file in sparse_iterable:
        with open(sparse_file, "r", encoding="utf-8") as handle:
            sparse_history = json.load(handle)
        video_uid = sparse_history["video_path"]
        predictions = predictions_from_conversation(sparse_history.get("conversation", []))
        gt_labels = ground_truth_for_video(ground_truth, video_uid)
        if not gt_labels:
            LOGGER.info("No GT for %s; skipping", video_uid)
            continue

        overall_metrics = evaluate_predictions(gt_labels, predictions, time_threshold)
        metric_rows.append(overall_metrics)
        by_label_metrics = evaluate_predictions_by_label(gt_labels, predictions, time_threshold)
        metrics_by_video[video_uid] = {
            "overall": overall_metrics,
            "by_label": by_label_metrics,
        }

        for label, metrics in by_label_metrics.items():
            per_label_metric_rows.setdefault(label, []).append(metrics)

        collection = video_uid.split("/", 1)[0] if "/" in video_uid else "unknown"
        metrics_by_collection.setdefault(collection, []).append(overall_metrics)
        per_label_collection_rows.setdefault(collection, {})
        for label, metrics in by_label_metrics.items():
            per_label_collection_rows[collection].setdefault(label, []).append(metrics)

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

    metrics_path = prediction_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics_by_video, handle, indent=4)
    return metrics_path


def resolve_video_map_files(
    annotation_files: Sequence[Path],
    raw_video_url_map: Optional[str],
) -> List[Optional[Path]]:
    if not raw_video_url_map:
        return [None] * len(annotation_files)

    map_files = [Path(p).resolve() for p in parse_csv_list(raw_video_url_map)]
    for map_file in map_files:
        if not map_file.exists():
            raise FileNotFoundError(map_file)

    if len(map_files) == 1 and len(annotation_files) > 1:
        return map_files * len(annotation_files)
    if len(map_files) != len(annotation_files):
        raise ValueError(
            "Number of --video-url-map files must be 1 or match --annotation-file count"
        )
    return map_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CMeRT checkpoints using Gemma fusion metrics logic."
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
    parser.add_argument(
        "--video-list",
        default="",
        help="Optional txt file with one video path per line (absolute or relative to --video-root).",
    )

    parser.add_argument("--output-dir", required=True, help="Directory to write dense/sparse/metrics outputs")
    parser.add_argument("--time-threshold", type=float, default=1.0)
    parser.add_argument("--min-restart-margin", type=float, default=1.0)
    parser.add_argument("--gt-time-offset", type=float, default=0.5)
    parser.add_argument("--se-mode", choices=["start", "gt_end_model_start"], default="start")
    parser.add_argument("--save-score-dir", default="", help="Optional folder to dump per-session score npy")
    parser.add_argument("--cfg-opts", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    os.chdir(REPO_ROOT)

    config_file = Path(args.config_file)
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not config_file.exists():
        raise FileNotFoundError(config_file)

    annotation_files = [Path(p).resolve() for p in parse_csv_list(args.annotation_file)]
    if not annotation_files:
        raise ValueError("No annotation files provided")
    for ann_file in annotation_files:
        if not ann_file.exists():
            raise FileNotFoundError(ann_file)
    video_url_map_files = resolve_video_map_files(annotation_files, args.video_url_map)

    annotations_by_video = load_labelstudio_annotations(annotation_files, video_url_map_files)
    all_steps = get_all_unique_labels(annotations_by_video)
    LOGGER.info("Loaded %d GT videos and %d unique labels", len(annotations_by_video), len(all_steps))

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

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    save_score_dir: Optional[Path] = None
    if args.save_score_dir:
        save_score_dir = Path(args.save_score_dir).resolve()
        save_score_dir.mkdir(parents=True, exist_ok=True)

    session_index_csv = Path(args.session_index_csv).resolve()
    if not session_index_csv.exists():
        raise FileNotFoundError(session_index_csv)
    video_root = Path(args.video_root).resolve() if args.video_root else None
    session_to_video_uid = load_session_to_video_uid_map(session_index_csv, video_root)
    video_uid_allowlist: Optional[Set[str]] = None
    if args.video_list:
        video_list_file = Path(args.video_list).resolve()
        if not video_list_file.exists():
            raise FileNotFoundError(video_list_file)
        video_uid_allowlist = load_video_uid_allowlist(video_list_file, video_root)
        if not video_uid_allowlist:
            raise RuntimeError(f"--video-list is empty: {video_list_file}")
        LOGGER.info(
            "Loaded %d video ids from --video-list: %s",
            len(video_uid_allowlist),
            video_list_file,
        )

    generated_dense_paths: List[Path] = []
    generated_video_uids: List[str] = []
    missing_session_map = 0
    filtered_by_video_list = 0
    for session_id, score_array in tqdm(pred_scores.items(), desc="WriteDense"):
        if save_score_dir is not None:
            np.save(save_score_dir / f"{session_id}.npy", score_array.astype(np.float32))

        video_uid = session_to_video_uid.get(session_id)
        if not video_uid:
            missing_session_map += 1
            LOGGER.warning("Missing session->video mapping for %s; skipping", session_id)
            continue
        if video_uid_allowlist is not None and video_uid not in video_uid_allowlist:
            filtered_by_video_list += 1
            continue

        dense_history = scores_to_dense_history(
            video_uid=video_uid,
            scores=score_array,
            fps=float(cfg.DATA.FPS),
            class_names=cfg.DATA.CLASS_NAMES,
            threshold=float(args.score_threshold),
            multi_label=bool(cfg.MODEL.MULTI_LABEL),
            include_background=bool(args.include_background),
            ignore_index=int(cfg.DATA.IGNORE_INDEX) if cfg.DATA.IGNORE_INDEX is not None else -1,
        )
        dense_path = build_output_path_from_video_uid(video_uid, output_dir)
        with open(dense_path, "w", encoding="utf-8") as handle:
            json.dump(dense_history, handle, indent=4)
        generated_dense_paths.append(dense_path)
        generated_video_uids.append(video_uid)

    if missing_session_map:
        LOGGER.warning("Skipped %d sessions due to missing session_index mapping", missing_session_map)
    if video_uid_allowlist is not None:
        LOGGER.info(
            "Video-list filter kept %d sessions and skipped %d sessions",
            len(generated_dense_paths),
            filtered_by_video_list,
        )

    if not generated_dense_paths:
        raise RuntimeError("No dense prediction files were produced; nothing to evaluate.")

    generated_sparse_paths: List[Path] = []
    for dense_file in generated_dense_paths:
        with open(dense_file, "r", encoding="utf-8") as handle:
            dense_history = json.load(handle)
        sparse_history = apply_fusion_smoothing(
            dense_history=dense_history,
            all_steps=all_steps,
            min_restart_margin=float(args.min_restart_margin),
        )
        sparse_path = output_dir / f"sparse_{dense_file.name}"
        with open(sparse_path, "w", encoding="utf-8") as handle:
            json.dump(sparse_history, handle, indent=4)
        generated_sparse_paths.append(sparse_path)

    gt_path = make_ground_truth_conversations_local(
        output_dir=output_dir,
        annotations_by_video=annotations_by_video,
        se_mode=args.se_mode,
        time_offset=float(args.gt_time_offset),
        video_uids=generated_video_uids,
    )
    LOGGER.info("Ground-truth conversations: %s", gt_path)
    with open(gt_path, "r", encoding="utf-8") as handle:
        gt_rows = json.load(handle)
    if len(gt_rows) == 0:
        raise RuntimeError(
            "No ground-truth conversations were created. "
            "Check --video-root and --video-url-map alignment with session_index.csv."
        )

    metrics_path = evaluate_prediction_dir(
        prediction_dir=output_dir,
        ground_truth_file=gt_path,
        time_threshold=float(args.time_threshold),
        sparse_files=generated_sparse_paths,
    )
    LOGGER.info("Fusion metrics written to: %s", metrics_path)


if __name__ == "__main__":
    main()
