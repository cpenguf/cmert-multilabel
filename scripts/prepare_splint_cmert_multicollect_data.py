#!/usr/bin/env python3
"""Prepare combined Splint CMeRT targets/session index for multiple collects."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from prepare_splint_cmert_data import (
    DEFAULT_CLASS_NAMES,
    detect_overlap_pairs,
    extract_intervals,
    load_json,
    make_target,
    read_last_clip_time,
    resolve_video_path,
    write_csv,
)


def parse_collect_spec(raw: str) -> Tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(
            "Collect spec must be COLLECT_NAME=/path/to/dataset_root"
        )
    name, path = raw.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise argparse.ArgumentTypeError(
            "Collect spec must be COLLECT_NAME=/path/to/dataset_root"
        )
    return name, Path(path)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    project_root = repo_root.parents[0]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--dataset-key", default="Splint")
    parser.add_argument(
        "--collect",
        action="append",
        type=parse_collect_spec,
        default=[
            (
                "mayo-collect-04",
                project_root / "data/Splint-mayo-collect-04",
            ),
            (
                "mayo-collect-05",
                project_root / "data/Splint-mayo-collect-05",
            ),
        ],
        help="Repeatable COLLECT_NAME=/path/to/dataset_root.",
    )
    parser.add_argument("--target-fps", type=float, default=4.0)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view-filename", default="oak_d_pro1_color.mp4")
    parser.add_argument(
        "--preserve-existing-splits",
        action="store_true",
        default=True,
        help="Keep split labels from an existing session_index.csv when present.",
    )
    parser.add_argument(
        "--no-preserve-existing-splits",
        dest="preserve_existing_splits",
        action="store_false",
    )
    parser.add_argument(
        "--overwrite-existing-targets",
        action="store_true",
        help="Overwrite .npy targets that already exist.",
    )
    parser.add_argument("--update-global-data-info", action="store_true", default=True)
    parser.add_argument(
        "--no-update-global-data-info",
        dest="update_global_data_info",
        action="store_false",
    )
    return parser.parse_args()


def read_existing_splits(session_index_csv: Path) -> Dict[str, str]:
    if not session_index_csv.exists():
        return {}
    out: Dict[str, str] = {}
    with session_index_csv.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            session_id = (row.get("session_id") or "").strip()
            split = (row.get("split") or "").strip()
            if session_id and split:
                out[session_id] = split
    return out


def collect_sessions(
    *,
    dataset_root: Path,
    collect_name: str,
    view_filename: str,
    target_fps: float,
    target_dir: Path,
    class_to_idx: Dict[str, int],
    overwrite_existing_targets: bool,
) -> tuple[List[dict], List[dict], Counter, Counter]:
    annotations_path = dataset_root / "annotations" / "annotations.json"
    video_url_map_path = dataset_root / "annotations" / "video_url_to_path.json"
    if not annotations_path.exists():
        raise FileNotFoundError(annotations_path)
    if not video_url_map_path.exists():
        raise FileNotFoundError(video_url_map_path)

    annotations = load_json(annotations_path)
    video_url_map = load_json(video_url_map_path)
    sessions: List[dict] = []
    overlap_rows: List[dict] = []
    frame_label_counts: Counter = Counter()
    annotation_label_counts: Counter = Counter()
    unknown_labels: Counter = Counter()

    for item in annotations:
        video_url = item.get("data", {}).get("video", "")
        if not video_url or view_filename not in video_url:
            continue

        video_path = resolve_video_path(dataset_root, collect_name, video_url, video_url_map)
        if video_path.name != view_filename:
            continue

        video_id = video_path.parent.name
        session_id = f"{collect_name}__{video_id}"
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
        num_frames = max(1, int(math.floor(duration_s * target_fps)) + 1)

        target_path = target_dir / f"{session_id}.npy"
        target, winners = make_target(
            intervals,
            class_to_idx=class_to_idx,
            num_frames=num_frames,
            fps=float(target_fps),
        )
        if not np.allclose(target.sum(axis=1), 1.0):
            raise RuntimeError(f"Target is not single-label one-hot for {session_id}")
        if target_path.exists() and not overwrite_existing_targets:
            existing = np.load(target_path, mmap_mode="r")
            if tuple(existing.shape) != tuple(target.shape):
                raise RuntimeError(
                    f"Existing target shape mismatch for {session_id}: "
                    f"{existing.shape} vs {target.shape}. Use --overwrite-existing-targets."
                )
        else:
            np.save(target_path, target)
        frame_label_counts.update(winners)

        overlap_rows.extend(detect_overlap_pairs(video_rel, intervals))
        sessions.append(
            {
                "session_id": session_id,
                "collect": collect_name,
                "video_path": str(video_path),
                "video_rel": video_rel,
                "num_frames": num_frames,
                "num_classes": len(class_to_idx),
                "num_segments": len(intervals),
            }
        )

    if unknown_labels:
        raise ValueError(f"Unknown labels in {collect_name}: {dict(unknown_labels)}")
    if not sessions:
        raise RuntimeError(f"No annotated sessions found for {collect_name}")
    sessions.sort(key=lambda row: row["session_id"])
    return sessions, overlap_rows, annotation_label_counts, frame_label_counts


def assign_splits(
    sessions: List[dict],
    *,
    existing_splits: Dict[str, str],
    preserve_existing_splits: bool,
    train_ratio: float,
    seed: int,
) -> None:
    missing = [
        row
        for row in sessions
        if not (preserve_existing_splits and row["session_id"] in existing_splits)
    ]
    rng = random.Random(seed)
    shuffled = list(missing)
    rng.shuffle(shuffled)
    num_train = int(len(shuffled) * train_ratio)
    train_ids = {row["session_id"] for row in shuffled[:num_train]}

    for row in sessions:
        if preserve_existing_splits and row["session_id"] in existing_splits:
            row["split"] = existing_splits[row["session_id"]]
        else:
            row["split"] = "train" if row["session_id"] in train_ids else "test"


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    out_root = repo_root / "data" / args.dataset_key
    target_dir = out_root / "target_perframe_singlelabel"
    report_dir = out_root / "reports"
    target_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    class_names = list(DEFAULT_CLASS_NAMES)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    existing_splits = read_existing_splits(out_root / "session_index.csv")

    all_sessions: List[dict] = []
    all_overlap_rows: List[dict] = []
    annotation_label_counts: Counter = Counter()
    frame_label_counts: Counter = Counter()

    for collect_name, dataset_root in args.collect:
        sessions, overlap_rows, ann_counts, frame_counts = collect_sessions(
            dataset_root=dataset_root.resolve(),
            collect_name=collect_name,
            view_filename=args.view_filename,
            target_fps=float(args.target_fps),
            target_dir=target_dir,
            class_to_idx=class_to_idx,
            overwrite_existing_targets=bool(args.overwrite_existing_targets),
        )
        all_sessions.extend(sessions)
        for row in overlap_rows:
            row["collect"] = collect_name
        all_overlap_rows.extend(overlap_rows)
        annotation_label_counts.update(ann_counts)
        frame_label_counts.update(frame_counts)

    seen = set()
    duplicates = []
    for row in all_sessions:
        if row["session_id"] in seen:
            duplicates.append(row["session_id"])
        seen.add(row["session_id"])
    if duplicates:
        raise RuntimeError(f"Duplicate session IDs: {duplicates[:20]}")

    all_sessions.sort(key=lambda row: row["session_id"])
    assign_splits(
        all_sessions,
        existing_splits=existing_splits,
        preserve_existing_splits=bool(args.preserve_existing_splits),
        train_ratio=float(args.train_ratio),
        seed=int(args.seed),
    )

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
        for row in all_sessions
    ]
    write_csv(
        out_root / "session_index.csv",
        session_index_rows,
        ["session_id", "collect", "video_path", "split", "num_frames", "num_classes", "num_segments"],
    )

    train_session_set = [row["session_id"] for row in all_sessions if row["split"] == "train"]
    test_session_set = [row["session_id"] for row in all_sessions if row["split"] == "test"]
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
    (out_root / f"data_info_entry.{args.dataset_key}.json").write_text(
        json.dumps(data_info, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.update_global_data_info:
        global_path = repo_root / "data" / "data_info.json"
        global_info = load_json(global_path) if global_path.exists() else {}
        global_info[args.dataset_key] = data_info[args.dataset_key]
        global_path.write_text(json.dumps(global_info), encoding="utf-8")

    write_csv(
        report_dir / "overlap_pairs.csv",
        all_overlap_rows,
        [
            "collect",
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
        [
            {
                "label": label,
                "annotation_count": annotation_label_counts[label],
                "frame_count": frame_label_counts[label],
            }
            for label in class_names
        ],
        ["label", "annotation_count", "frame_count"],
    )

    collect_counts = Counter(row["collect"] for row in all_sessions)
    split_counts = Counter(row["split"] for row in all_sessions)
    summary = {
        "dataset_key": args.dataset_key,
        "output_root": str(out_root),
        "target_dir": str(target_dir),
        "target_fps": args.target_fps,
        "collects": {name: str(path.resolve()) for name, path in args.collect},
        "num_sessions": len(all_sessions),
        "num_sessions_by_collect": dict(sorted(collect_counts.items())),
        "num_sessions_by_split": dict(sorted(split_counts.items())),
        "num_train": len(train_session_set),
        "num_test": len(test_session_set),
        "num_classes": len(class_names),
        "num_overlap_pairs": len(all_overlap_rows),
        "num_videos_with_overlap": len({(row["collect"], row["video"]) for row in all_overlap_rows}),
        "overlap_policy": "single label: active annotation with longest full event duration wins; ties by earlier start then label",
        "view_filename": args.view_filename,
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "preserve_existing_splits": args.preserve_existing_splits,
        "overwrite_existing_targets": args.overwrite_existing_targets,
    }
    (out_root / "prepare_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
