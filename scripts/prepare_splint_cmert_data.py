#!/usr/bin/env python3
"""Prepare Splint LabelStudio annotations for CMeRT single-label training."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np


DEFAULT_CLASS_NAMES = [
    "Background",
    "GATHERING SUPPLIES",
    "POSITIONING",
    "MEASUREMENT",
    "LAYOUT PADDING",
    "LAYOUT PLASTER",
    "DIP PLASTER IN WATER",
    "PUT PLASTER ON PADDING",
    "APPLY SPLINT",
    "PAD BETWEEN FINGERS",
    "MOLDING",
    "ACE WRAP",
    "CHECK CAPILLIARY",
]


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_dataset_root = repo_root.parent / "data" / "Splint-mayo-collect-04"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--dataset-root", type=Path, default=default_dataset_root)
    parser.add_argument("--dataset-key", default="Splint")
    parser.add_argument("--collect-name", default="mayo-collect-04")
    parser.add_argument("--target-fps", type=float, default=4.0)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view-filename", default="oak_d_pro1_color.mp4")
    parser.add_argument("--update-global-data-info", action="store_true", default=True)
    parser.add_argument("--no-update-global-data-info", dest="update_global_data_info", action="store_false")
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_video_path(dataset_root: Path, collect_name: str, video_url: str, video_url_map: Dict[str, str]) -> Path:
    mapped = video_url_map.get(video_url, "")
    candidates: List[Path] = []
    if mapped:
        mapped_path = Path(mapped)
        if mapped_path.is_absolute():
            candidates.append(mapped_path)
        else:
            mapped_s = mapped_path.as_posix()
            if mapped_s.startswith(f"{collect_name}/"):
                mapped_s = mapped_s[len(collect_name) + 1 :]
            candidates.append(dataset_root / mapped_s)

    marker = f"/{collect_name}/"
    if marker in video_url:
        candidates.append(dataset_root / video_url.split(marker, 1)[1])

    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not resolve video path for {video_url}; tried {candidates}")


def read_last_clip_time(csv_path: Path) -> float:
    last = 0.0
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw = (row.get("clip_time") or "").strip()
            if not raw:
                continue
            try:
                last = float(raw)
            except ValueError:
                continue
    return float(last)


def extract_intervals(item: dict) -> List[dict]:
    intervals: List[dict] = []
    results = item.get("annotations", [{}])[0].get("result", [])
    for result in results:
        value = result.get("value", {})
        labels = value.get("labels") or value.get("timelinelabels") or []
        if not labels:
            continue
        start = float(value.get("start", value.get("ranges", [{}])[0].get("start", 0.0)))
        end = float(value.get("end", value.get("ranges", [{}])[0].get("end", 0.0)))
        if end < start:
            start, end = end, start
        if end <= start:
            continue
        intervals.append(
            {
                "label": labels[0],
                "start": start,
                "end": end,
                "duration": end - start,
                "ann_id": result.get("id", ""),
            }
        )
    return intervals


def detect_overlap_pairs(video_rel: str, intervals: Sequence[dict], eps: float = 1e-6) -> List[dict]:
    rows: List[dict] = []
    ordered = sorted(intervals, key=lambda x: (x["start"], x["end"], x["label"]))
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if b["start"] >= a["end"] - eps:
                break
            overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
            if overlap > eps:
                rows.append(
                    {
                        "video": video_rel,
                        "label_a": a["label"],
                        "start_a": a["start"],
                        "end_a": a["end"],
                        "duration_a": a["duration"],
                        "label_b": b["label"],
                        "start_b": b["start"],
                        "end_b": b["end"],
                        "duration_b": b["duration"],
                        "overlap_s": overlap,
                    }
                )
    return rows


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_target(
    intervals: Sequence[dict],
    *,
    class_to_idx: Dict[str, int],
    num_frames: int,
    fps: float,
) -> tuple[np.ndarray, Counter]:
    target = np.zeros((num_frames, len(class_to_idx)), dtype=np.float32)
    winner_counter: Counter = Counter()

    for frame_idx in range(num_frames):
        t = frame_idx / fps
        active = [it for it in intervals if it["start"] <= t < it["end"] and it["label"] in class_to_idx]
        if not active:
            target[frame_idx, 0] = 1.0
            winner_counter["Background"] += 1
            continue
        # Overlap policy: choose the active annotation whose full event duration is longest.
        # Ties are deterministic: earlier start, then label name.
        winner = sorted(active, key=lambda it: (-it["duration"], it["start"], it["label"]))[0]
        target[frame_idx, class_to_idx[winner["label"]]] = 1.0
        winner_counter[winner["label"]] += 1
    return target, winner_counter


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    dataset_root = args.dataset_root.resolve()
    out_root = repo_root / "data" / args.dataset_key
    target_dir = out_root / "target_perframe_singlelabel"
    report_dir = out_root / "reports"
    annotations_path = dataset_root / "annotations" / "annotations.json"
    video_url_map_path = dataset_root / "annotations" / "video_url_to_path.json"

    if not annotations_path.exists():
        raise FileNotFoundError(annotations_path)
    if not video_url_map_path.exists():
        raise FileNotFoundError(video_url_map_path)

    annotations = load_json(annotations_path)
    video_url_map = load_json(video_url_map_path)
    class_names = list(DEFAULT_CLASS_NAMES)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    target_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    sessions: List[dict] = []
    overlap_rows: List[dict] = []
    unknown_labels: Counter = Counter()
    frame_label_counts: Counter = Counter()
    annotation_label_counts: Counter = Counter()

    for item in annotations:
        video_url = item.get("data", {}).get("video", "")
        if not video_url or args.view_filename not in video_url:
            continue
        video_path = resolve_video_path(dataset_root, args.collect_name, video_url, video_url_map)
        if video_path.name != args.view_filename:
            continue

        video_id = video_path.parent.name
        session_id = f"{args.collect_name}__{video_id}"
        video_rel = video_path.relative_to(dataset_root).as_posix()
        intervals = extract_intervals(item)
        for interval in intervals:
            annotation_label_counts[interval["label"]] += 1
            if interval["label"] not in class_to_idx:
                unknown_labels[interval["label"]] += 1

        csv_path = Path(str(video_path) + ".csv")
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing timestamp CSV for {video_path}: {csv_path}")
        last_clip_time = read_last_clip_time(csv_path)
        max_ann_end = max((it["end"] for it in intervals), default=0.0)
        duration_s = max(last_clip_time, max_ann_end)
        num_frames = max(1, int(math.floor(duration_s * args.target_fps)) + 1)

        target, winners = make_target(
            intervals,
            class_to_idx=class_to_idx,
            num_frames=num_frames,
            fps=float(args.target_fps),
        )
        if not np.allclose(target.sum(axis=1), 1.0):
            raise RuntimeError(f"Target is not single-label one-hot for {session_id}")
        np.save(target_dir / f"{session_id}.npy", target)
        frame_label_counts.update(winners)

        overlap_rows.extend(detect_overlap_pairs(video_rel, intervals))
        sessions.append(
            {
                "session_id": session_id,
                "collect": args.collect_name,
                "video_path": str(video_path),
                "video_rel": video_rel,
                "num_frames": num_frames,
                "num_classes": len(class_names),
                "num_segments": len(intervals),
            }
        )

    if unknown_labels:
        raise ValueError(f"Unknown labels not in Splint class list: {dict(unknown_labels)}")
    if not sessions:
        raise RuntimeError("No annotated Splint sessions were found.")

    sessions.sort(key=lambda row: row["session_id"])
    rng = random.Random(args.seed)
    shuffled = list(sessions)
    rng.shuffle(shuffled)
    num_train = int(len(shuffled) * args.train_ratio)
    train_ids = {row["session_id"] for row in shuffled[:num_train]}
    test_ids = {row["session_id"] for row in shuffled[num_train:]}

    for row in sessions:
        row["split"] = "train" if row["session_id"] in train_ids else "test"

    session_index_rows = [
        {
            "session_id": row["session_id"],
            "collect": row["collect"],
            "video_path": row["video_path"],
            "split": row["split"],
            "num_frames": row["num_frames"],
            "num_classes": row["num_classes"],
            "num_segments": row["num_segments"],
        }
        for row in sessions
    ]
    write_csv(
        out_root / "session_index.csv",
        session_index_rows,
        ["session_id", "collect", "video_path", "split", "num_frames", "num_classes", "num_segments"],
    )

    train_session_set = [row["session_id"] for row in sessions if row["split"] == "train"]
    test_session_set = [row["session_id"] for row in sessions if row["split"] == "test"]
    data_info = {
        args.dataset_key: {
            "data_root": f"data/{args.dataset_key}",
            "class_names": class_names,
            "num_classes": len(class_names),
            "ignore_index": -100,
            "metrics": "AP",
            "fps": int(args.target_fps) if float(args.target_fps).is_integer() else args.target_fps,
            "train_session_set": train_session_set,
            "test_session_set": test_session_set,
            "val_session_set": [],
        }
    }
    entry_path = out_root / f"data_info_entry.{args.dataset_key}.json"
    entry_path.write_text(json.dumps(data_info, indent=2) + "\n", encoding="utf-8")

    if args.update_global_data_info:
        global_path = repo_root / "data" / "data_info.json"
        global_info = load_json(global_path) if global_path.exists() else {}
        global_info[args.dataset_key] = data_info[args.dataset_key]
        global_path.write_text(json.dumps(global_info), encoding="utf-8")

    write_csv(
        report_dir / "overlap_pairs.csv",
        overlap_rows,
        [
            "video",
            "label_a",
            "start_a",
            "end_a",
            "duration_a",
            "label_b",
            "start_b",
            "end_b",
            "duration_b",
            "overlap_s",
        ],
    )
    write_csv(
        report_dir / "label_counts.csv",
        [{"label": label, "annotation_count": annotation_label_counts[label], "frame_count": frame_label_counts[label]} for label in class_names],
        ["label", "annotation_count", "frame_count"],
    )

    summary = {
        "dataset_root": str(dataset_root),
        "output_root": str(out_root),
        "target_dir": str(target_dir),
        "target_fps": args.target_fps,
        "num_sessions": len(sessions),
        "num_train": len(train_session_set),
        "num_test": len(test_session_set),
        "num_classes": len(class_names),
        "num_overlap_pairs": len(overlap_rows),
        "num_videos_with_overlap": len({row["video"] for row in overlap_rows}),
        "overlap_policy": "single label: active annotation with longest full event duration wins; ties by earlier start then label",
        "view_filename": args.view_filename,
        "seed": args.seed,
        "train_ratio": args.train_ratio,
    }
    (out_root / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
