#!/usr/bin/env python3
"""
Build a dataset data_info JSON with a train-session subset.

This keeps class metadata and val/test splits unchanged, and only subsamples
`train_session_set` at the session (video) level.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repo_root,
        help="Repo root for default path resolution.",
    )
    parser.add_argument(
        "--source-data-info",
        type=Path,
        default=None,
        help="Source data_info JSON. Defaults to <repo-root>/data/data_info.json.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="BloodDraw",
        help="Dataset entry key inside data_info JSON.",
    )
    parser.add_argument(
        "--train-pct",
        type=float,
        required=True,
        help="Target percentage of unique train sessions to keep, e.g. 2, 4, 6, 10.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--min-train-sessions",
        type=int,
        default=1,
        help="Lower bound for sampled train sessions.",
    )
    parser.add_argument(
        "--output-data-info",
        type=Path,
        required=True,
        help="Output data_info JSON path.",
    )
    return parser.parse_args()


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _pct_tag(train_pct: float) -> str:
    pct = str(train_pct).strip()
    pct = pct.replace(".", "p")
    pct = pct.replace("%", "")
    return pct


def main() -> None:
    args = parse_args()
    if args.train_pct <= 0 or args.train_pct > 100:
        raise ValueError(f"--train-pct must be in (0, 100], got {args.train_pct}")
    if args.min_train_sessions < 1:
        raise ValueError(f"--min-train-sessions must be >= 1, got {args.min_train_sessions}")

    repo_root = args.repo_root.resolve()
    source_data_info = args.source_data_info or (repo_root / "data" / "data_info.json")
    source_data_info = source_data_info.resolve()
    output_data_info = args.output_data_info.resolve()

    data_info_all = json.loads(source_data_info.read_text())
    if args.dataset_name not in data_info_all:
        raise KeyError(f"Dataset {args.dataset_name} not found in {source_data_info}")

    base_entry = dict(data_info_all[args.dataset_name])
    train_sessions = list(base_entry.get("train_session_set", []))
    if len(train_sessions) == 0:
        raise ValueError(f"Dataset {args.dataset_name} has empty train_session_set")

    unique_train_sessions = _dedupe_keep_order(train_sessions)
    total_unique = len(unique_train_sessions)
    keep = max(args.min_train_sessions, int(round(total_unique * args.train_pct / 100.0)))
    keep = min(total_unique, keep)

    rng = random.Random(args.seed)
    sampled = set(rng.sample(unique_train_sessions, keep))
    sampled_ordered = [sid for sid in unique_train_sessions if sid in sampled]

    subset_entry = dict(base_entry)
    subset_entry["train_session_set"] = sampled_ordered
    subset_entry["subset_meta"] = {
        "source_data_info": str(source_data_info),
        "dataset_name": args.dataset_name,
        "train_pct": float(args.train_pct),
        "train_pct_tag": _pct_tag(args.train_pct),
        "seed": int(args.seed),
        "total_train_sessions_unique": int(total_unique),
        "sampled_train_sessions_unique": int(len(sampled_ordered)),
    }

    output_data = {args.dataset_name: subset_entry}
    output_data_info.parent.mkdir(parents=True, exist_ok=True)
    output_data_info.write_text(json.dumps(output_data, indent=2))

    print(f"dataset={args.dataset_name}")
    print(f"source_data_info={source_data_info}")
    print(f"output_data_info={output_data_info}")
    print(f"train_pct={args.train_pct}")
    print(f"seed={args.seed}")
    print(f"train_sessions_unique_total={total_unique}")
    print(f"train_sessions_unique_sampled={len(sampled_ordered)}")


if __name__ == "__main__":
    main()
