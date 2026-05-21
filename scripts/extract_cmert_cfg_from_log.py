#!/usr/bin/env python3
"""Extract effective run parameters from a CMeRT checkpoint log.txt.

Outputs shell-friendly KEY=VALUE lines, one per line, for easy sourcing
inside SLURM scripts.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


# Order matters for readability in downstream shell logs.
PATTERNS = (
    ("RUN_SEED", r"'SEED':\s*([0-9]+)"),
    ("RUN_FPS", r"'FPS':\s*([0-9]+(?:\.[0-9]+)?)"),
    ("RUN_BATCH_SIZE", r"'BATCH_SIZE':\s*([0-9]+)"),
    ("RUN_NUM_WORKERS", r"'NUM_WORKERS':\s*([0-9]+)"),
    ("RUN_LR", r"'BASE_LR':\s*([0-9eE.+-]+)"),
    ("RUN_LONG_SECONDS", r"'LONG_MEMORY_SECONDS':\s*([0-9]+(?:\.[0-9]+)?)"),
    ("RUN_LONG_SAMPLE_RATE", r"'LONG_MEMORY_SAMPLE_RATE':\s*([0-9]+)"),
    ("RUN_LONG_MEMORY_USE_PE", r"'LONG_MEMORY_USE_PE':\s*(True|False)"),
    ("RUN_LONG_MEMORY_INCLUDE_WORK", r"'LONG_MEMORY_INCLUDE_WORK':\s*(True|False)"),
    ("RUN_WORK_SECONDS", r"'WORK_MEMORY_SECONDS':\s*([0-9]+(?:\.[0-9]+)?)"),
    ("RUN_WORK_SAMPLE_RATE", r"'WORK_MEMORY_SAMPLE_RATE':\s*([0-9]+)"),
    ("RUN_CONTEXT_SECONDS", r"'CONTEXT_SECONDS':\s*([0-9]+(?:\.[0-9]+)?)"),
    ("RUN_CONTEXT_SAMPLE_RATE", r"'CONTEXT_MEMORY_SAMPLE_RATE':\s*([0-9]+)"),
    ("RUN_ANTICIPATION_SECONDS", r"'ANTICIPATION_SECONDS':\s*([0-9]+(?:\.[0-9]+)?)"),
    ("RUN_FUTURE_SECONDS", r"'FUTURE_SECONDS':\s*([0-9]+(?:\.[0-9]+)?)"),
    ("RUN_FUTURE_SAMPLE_RATE", r"'FUTURE_SAMPLE_RATE':\s*([0-9]+)"),
    ("RUN_FUT_MODULE", r"'FUT_MODULE':\s*(\[\[[^\n]*?\]\])"),
    ("RUN_MODALITY", r"'MODALITY':\s*'([^']+)'"),
    ("RUN_VISUAL_FEATURE", r"'VISUAL_FEATURE':\s*'([^']+)'"),
    ("RUN_MOTION_FEATURE", r"'MOTION_FEATURE':\s*'([^']+)'"),
    ("RUN_OBJECT_FEATURE", r"'OBJECT_FEATURE':\s*'([^']+)'"),
    ("RUN_DATA_NAME", r"'DATA_NAME':\s*'([^']+)'"),
    ("RUN_DATA_INFO", r"'DATA_INFO':\s*'([^']+)'"),
    ("RUN_TARGET_PERFRAME", r"'TARGET_PERFRAME':\s*'([^']+)'"),
    ("RUN_NUM_CLASSES", r"'NUM_CLASSES':\s*([0-9]+)"),
    ("RUN_MULTI_LABEL", r"'MULTI_LABEL':\s*(True|False)"),
    ("RUN_OUTPUT_DIR", r"'OUTPUT_DIR':\s*'([^']+)'"),
    ("RUN_SESSION", r"'SESSION':\s*'([^']+)'"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CMeRT cfg values from checkpoint log.txt")
    parser.add_argument("--log-file", required=True, help="Path to checkpoint log.txt")
    args = parser.parse_args()

    log_path = Path(args.log_file)
    if not log_path.is_file():
        raise FileNotFoundError(f"log file not found: {log_path}")

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    if "CfgNode(" not in text:
        raise RuntimeError(f"CfgNode block not found in: {log_path}")

    for key, pattern in PATTERNS:
        match = re.search(pattern, text, flags=re.S)
        if match:
            value = match.group(1).strip()
            print(f"{key}={value}")


if __name__ == "__main__":
    main()
