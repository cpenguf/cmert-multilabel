#!/usr/bin/env python3
"""
Build a class-balanced BloodAnalysis data_info JSON by oversampling train sessions.

The output keeps the same dataset metadata and split membership, but expands
`train_session_set` with repeated session IDs based on rare-class presence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--source-data-info", type=Path, default=None)
    parser.add_argument("--dataset-name", type=str, default="BloodAnalysis")
    parser.add_argument("--target-perframe-dir", type=Path, default=None)
    parser.add_argument("--output-data-info", type=Path, default=None)
    parser.add_argument("--background-index", type=int, default=0)
    parser.add_argument("--rare-threshold-high", type=int, default=80)
    parser.add_argument("--rare-threshold-medium", type=int, default=200)
    parser.add_argument("--boost-high", type=int, default=4)
    parser.add_argument("--boost-medium", type=int, default=2)
    parser.add_argument("--max-repeat", type=int, default=4)
    return parser.parse_args()


def _load_train_targets(
    target_dir: Path,
    train_sessions: List[str],
    num_classes: int,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    class_counts = np.zeros(num_classes, dtype=np.int64)
    session_class_counts: Dict[str, np.ndarray] = {}
    session_active_classes: Dict[str, np.ndarray] = {}

    missing = []
    for sid in train_sessions:
        path = target_dir / f"{sid}.npy"
        if not path.exists():
            missing.append(sid)
            continue
        y = np.load(path, mmap_mode="r")
        if y.ndim != 2 or y.shape[1] != num_classes:
            raise ValueError(f"Unexpected target shape for {path}: {y.shape}, expected [T, {num_classes}]")
        b = (y > 0.5).astype(np.int64)
        counts = b.sum(axis=0)
        active = np.where(counts > 0)[0]
        class_counts += counts
        session_class_counts[sid] = counts
        session_active_classes[sid] = active

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} target files in {target_dir}; first few: {missing[:5]}"
        )

    return class_counts, session_class_counts, session_active_classes


def _build_class_boosts(
    class_counts: np.ndarray,
    background_index: int,
    rare_threshold_high: int,
    rare_threshold_medium: int,
    boost_high: int,
    boost_medium: int,
) -> np.ndarray:
    boosts = np.ones_like(class_counts, dtype=np.int64)
    for c in range(len(class_counts)):
        if c == background_index:
            continue
        cnt = int(class_counts[c])
        if cnt < rare_threshold_high:
            boosts[c] = int(boost_high)
        elif cnt < rare_threshold_medium:
            boosts[c] = int(boost_medium)
        else:
            boosts[c] = 1
    return boosts


def _expand_train_sessions(
    train_sessions: List[str],
    session_active_classes: Dict[str, np.ndarray],
    class_boosts: np.ndarray,
    background_index: int,
    max_repeat: int,
) -> Tuple[List[str], Dict[str, int]]:
    expanded: List[str] = []
    repeats: Dict[str, int] = {}
    for sid in train_sessions:
        active = session_active_classes.get(sid, np.array([], dtype=np.int64))
        fg_active = [int(c) for c in active.tolist() if int(c) != background_index]
        if not fg_active:
            r = 1
        else:
            r = max(int(class_boosts[c]) for c in fg_active)
        r = max(1, min(int(max_repeat), int(r)))
        repeats[sid] = r
        expanded.extend([sid] * r)
    return expanded, repeats


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()

    source_data_info = args.source_data_info or (repo_root / "data" / "data_info.json")
    target_perframe_dir = args.target_perframe_dir or (
        repo_root / "data" / args.dataset_name / "target_perframe_singlelabel"
    )
    output_data_info = args.output_data_info or (
        repo_root / "data" / args.dataset_name / "data_info.bloodanalysis_singlelabel_balanced.json"
    )

    data_info_all = json.loads(source_data_info.read_text())
    if args.dataset_name not in data_info_all:
        raise KeyError(f"Dataset {args.dataset_name} not found in {source_data_info}")

    base_entry = data_info_all[args.dataset_name]
    class_names = list(base_entry["class_names"])
    num_classes = int(base_entry["num_classes"])
    if num_classes != len(class_names):
        raise ValueError(
            f"num_classes mismatch for {args.dataset_name}: {num_classes} vs len(class_names)={len(class_names)}"
        )
    train_sessions = list(base_entry["train_session_set"])
    test_sessions = list(base_entry["test_session_set"])
    val_sessions = list(base_entry.get("val_session_set", []))

    (
        train_class_counts,
        _session_class_counts,
        session_active_classes,
    ) = _load_train_targets(target_perframe_dir, train_sessions, num_classes)

    class_boosts = _build_class_boosts(
        class_counts=train_class_counts,
        background_index=args.background_index,
        rare_threshold_high=args.rare_threshold_high,
        rare_threshold_medium=args.rare_threshold_medium,
        boost_high=args.boost_high,
        boost_medium=args.boost_medium,
    )

    expanded_train_sessions, session_repeats = _expand_train_sessions(
        train_sessions=train_sessions,
        session_active_classes=session_active_classes,
        class_boosts=class_boosts,
        background_index=args.background_index,
        max_repeat=args.max_repeat,
    )

    balanced_entry = dict(base_entry)
    balanced_entry["train_session_set"] = expanded_train_sessions

    # Add reproducibility metadata (ignored by parser/model code).
    balanced_entry["balance_meta"] = {
        "source_data_info": str(source_data_info),
        "target_perframe_dir": str(target_perframe_dir),
        "background_index": int(args.background_index),
        "rare_threshold_high": int(args.rare_threshold_high),
        "rare_threshold_medium": int(args.rare_threshold_medium),
        "boost_high": int(args.boost_high),
        "boost_medium": int(args.boost_medium),
        "max_repeat": int(args.max_repeat),
        "train_sessions_unique": int(len(train_sessions)),
        "train_sessions_effective": int(len(expanded_train_sessions)),
        "test_sessions": int(len(test_sessions)),
        "val_sessions": int(len(val_sessions)),
        "class_boosts": {
            class_names[i]: int(class_boosts[i]) for i in range(num_classes)
        },
        "session_repeats": session_repeats,
    }

    output_data = {args.dataset_name: balanced_entry}
    output_data_info.parent.mkdir(parents=True, exist_ok=True)
    output_data_info.write_text(json.dumps(output_data, indent=2))

    print(f"dataset={args.dataset_name}")
    print(f"source_data_info={source_data_info}")
    print(f"target_perframe_dir={target_perframe_dir}")
    print(f"output_data_info={output_data_info}")
    print(f"train_sessions_unique={len(train_sessions)}")
    print(f"train_sessions_effective={len(expanded_train_sessions)}")
    print("class_boosts:")
    for i, name in enumerate(class_names):
        print(
            f"  {i:2d} {name}: count={int(train_class_counts[i])} boost={int(class_boosts[i])}"
        )


if __name__ == "__main__":
    main()
