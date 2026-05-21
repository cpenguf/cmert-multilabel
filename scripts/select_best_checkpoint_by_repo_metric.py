#!/usr/bin/env python3
"""Select a CMeRT checkpoint using repo-aligned evaluation metrics.

This is intentionally external to ``main.py`` because repo-aligned complete
accuracy requires the multitags event conversion/evaluation stack, annotation
JSON files, and video URL mapping. The script runs an existing eval launcher
once per checkpoint, reads ``eval_results.csv``, and copies the best checkpoint
to a stable filename.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


DEFAULT_ACTION_LABELS = (
    "Mean (AP is mAP)",
    "ALL",
    "All",
    "All Actions",
    "all",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved CMeRT checkpoints and copy the best one by a repo-aligned metric."
    )
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--checkpoint-glob", default="epoch-*.pth")
    parser.add_argument(
        "--eval-script",
        required=True,
        type=Path,
        help="Existing shell/python launcher for repo-aligned evaluation. It must honor CHECKPOINT, RUN_TAG, OUTPUT_BASE_DIR, and SPLIT_PHASE env vars.",
    )
    parser.add_argument(
        "--phase",
        default="val",
        help="Phase passed to the eval launcher through SPLIT_PHASE. Use val for validation selection.",
    )
    parser.add_argument("--metric-column", default="complete_accuracy_start_1.0s")
    parser.add_argument(
        "--action-label",
        default="Mean (AP is mAP)",
        help="Row in eval_results.csv to monitor. Defaults to the overall mean row.",
    )
    parser.add_argument("--metric-mode", default="max", choices=("max", "min"))
    parser.add_argument(
        "--selection-output-dir",
        type=Path,
        default=None,
        help="Directory for per-checkpoint eval outputs and selector summary. Defaults to <checkpoint-dir>/repo_metric_selection.",
    )
    parser.add_argument("--run-tag-prefix", default="val_select_")
    parser.add_argument("--eval-results-relpath", default="eval_results.csv")
    parser.add_argument("--best-filename", default="best_complete_accuracy_start_1p0s.pth")
    parser.add_argument(
        "--replace-best",
        action="store_true",
        help="Also overwrite <checkpoint-dir>/best.pth with the selected checkpoint.",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Skip eval command when the expected eval_results.csv already exists.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--extra-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Additional environment variables passed to the eval launcher. May be repeated.",
    )
    return parser.parse_args()


def epoch_sort_key(path: Path) -> Tuple[int, str]:
    match = re.search(r"epoch[-_]?(\d+)", path.stem)
    if match:
        return int(match.group(1)), path.name
    return sys.maxsize, path.name


def find_checkpoints(checkpoint_dir: Path, pattern: str) -> List[Path]:
    checkpoints = sorted(checkpoint_dir.glob(pattern), key=epoch_sort_key)
    checkpoints = [p for p in checkpoints if p.is_file()]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints matched {checkpoint_dir / pattern}")
    return checkpoints


def parse_extra_env(items: Iterable[str]) -> Dict[str, str]:
    env = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--extra-env must be KEY=VALUE, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--extra-env has empty key: {item}")
        env[key] = value
    return env


def command_for_eval_script(eval_script: Path) -> List[str]:
    if eval_script.suffix == ".sh":
        return ["bash", str(eval_script)]
    return [str(eval_script)]


def read_metric(csv_path: Path, metric_column: str, action_label: str) -> Tuple[float, str]:
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty eval results: {csv_path}")
    if metric_column not in rows[0]:
        raise KeyError(
            f"Metric column {metric_column!r} not found in {csv_path}. "
            f"Available columns: {list(rows[0].keys())}"
        )

    selected: Optional[Dict[str, str]] = None
    if action_label:
        for row in rows:
            if row.get("Action Label") == action_label:
                selected = row
                break
    if selected is None:
        for fallback_label in DEFAULT_ACTION_LABELS:
            for row in rows:
                if row.get("Action Label") == fallback_label:
                    selected = row
                    break
            if selected is not None:
                break
    if selected is None:
        selected = rows[-1]

    raw_value = selected.get(metric_column, "")
    if raw_value is None or str(raw_value).strip() == "":
        raise ValueError(f"Metric {metric_column!r} is empty for row {selected.get('Action Label')!r}")
    return float(raw_value), str(selected.get("Action Label", ""))


def is_better(value: float, best_value: Optional[float], mode: str) -> bool:
    if best_value is None:
        return True
    if mode == "min":
        return value < best_value
    return value > best_value


def main() -> None:
    args = parse_args()
    checkpoint_dir = args.checkpoint_dir.resolve()
    eval_script = args.eval_script.resolve()
    selection_output_dir = (
        args.selection_output_dir.resolve()
        if args.selection_output_dir is not None
        else checkpoint_dir / "repo_metric_selection"
    )
    eval_output_base = selection_output_dir / "eval_outputs"
    logs_dir = selection_output_dir / "logs"
    summary_csv = selection_output_dir / "selection_summary.csv"
    summary_json = selection_output_dir / "selection_summary.json"

    if not checkpoint_dir.exists():
        raise FileNotFoundError(checkpoint_dir)
    if not eval_script.exists():
        raise FileNotFoundError(eval_script)

    checkpoints = find_checkpoints(checkpoint_dir, args.checkpoint_glob)
    extra_env = parse_extra_env(args.extra_env)

    if args.dry_run:
        print("Dry run. Would evaluate checkpoints:")
        for checkpoint in checkpoints:
            print(f"  {checkpoint}")
        return

    selection_output_dir.mkdir(parents=True, exist_ok=True)
    eval_output_base.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    best_value: Optional[float] = None
    best_checkpoint: Optional[Path] = None
    best_row: Optional[Dict[str, object]] = None

    base_cmd = command_for_eval_script(eval_script)
    for checkpoint in checkpoints:
        run_tag = f"{args.run_tag_prefix}{checkpoint.stem}"
        output_dir = eval_output_base / run_tag
        eval_results = output_dir / args.eval_results_relpath
        log_file = logs_dir / f"{run_tag}.log"

        env = os.environ.copy()
        env.update(extra_env)
        env["CHECKPOINT"] = str(checkpoint)
        env["CHECKPOINT_LOG"] = str(checkpoint_dir / "log.txt")
        env["SPLIT_PHASE"] = args.phase
        env["RUN_TAG"] = run_tag
        env["OUTPUT_BASE_DIR"] = str(eval_output_base)
        env["OUTPUT_DIR"] = str(output_dir)
        env["LOG_FILE"] = str(log_file)

        if args.reuse_existing and eval_results.exists():
            print(f"[reuse] {checkpoint.name}: {eval_results}")
        else:
            print(f"[eval] {checkpoint.name}")
            subprocess.run(base_cmd, env=env, check=True)

        metric_value, selected_label = read_metric(
            eval_results,
            metric_column=args.metric_column,
            action_label=args.action_label,
        )
        row = {
            "checkpoint": str(checkpoint),
            "checkpoint_name": checkpoint.name,
            "phase": args.phase,
            "metric_column": args.metric_column,
            "action_label": selected_label,
            "metric_value": metric_value,
            "output_dir": str(output_dir),
            "eval_results": str(eval_results),
        }
        summary_rows.append(row)
        print(f"[metric] {checkpoint.name}: {args.metric_column}={metric_value:.6f} ({selected_label})")

        if is_better(metric_value, best_value, args.metric_mode):
            best_value = metric_value
            best_checkpoint = checkpoint
            best_row = row

    assert best_checkpoint is not None and best_row is not None and best_value is not None

    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "best": best_row,
                "metric_mode": args.metric_mode,
                "all": summary_rows,
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    best_dest = checkpoint_dir / args.best_filename
    shutil.copy2(best_checkpoint, best_dest)
    print(f"[best] copied {best_checkpoint} -> {best_dest}")
    if args.replace_best:
        replace_dest = checkpoint_dir / "best.pth"
        shutil.copy2(best_checkpoint, replace_dest)
        print(f"[best] replaced {replace_dest}")

    print(f"[summary] {summary_csv}")
    print(f"[summary] {summary_json}")


if __name__ == "__main__":
    main()
