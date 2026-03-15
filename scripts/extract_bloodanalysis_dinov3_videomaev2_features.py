#!/usr/bin/env python3
"""
BloodAnalysis wrapper for two-stream DINOv3 + VideoMAEv2 extraction.

This reuses:
  scripts/extract_blooddraw_dinov3_videomaev2_features.py

and injects BloodAnalysis defaults for:
  - session index
  - target_perframe
  - video root
  - feature output roots
"""

from __future__ import annotations

import sys
from pathlib import Path

from extract_blooddraw_dinov3_videomaev2_features import main as _base_main


def _has_flag(argv: list[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(f"{flag}=") for arg in argv)


def _get_flag_value(argv: list[str], flag: str, default: str) -> str:
    for idx, arg in enumerate(argv):
        if arg == flag and idx + 1 < len(argv):
            return argv[idx + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    return default


def _with_bloodanalysis_defaults(argv: list[str]) -> list[str]:
    repo_root = Path(__file__).resolve().parents[1]
    default_video_root = (
        Path("/orange/yonghui.wu/chengpeng/red/PARADIAM/data")
        / "Blood-Analysis-Dataset-v0-1_2026-02-06"
        / "blood-analysis-dataset"
    )
    default_local_weights = repo_root / "models" / "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"

    out = list(argv)
    if not _has_flag(out, "--repo-root"):
        out.extend(["--repo-root", str(repo_root)])
    if not _has_flag(out, "--session-index-csv"):
        out.extend(["--session-index-csv", str(repo_root / "data/BloodAnalysis/session_index.csv")])
    if not _has_flag(out, "--target-perframe-dir"):
        out.extend(["--target-perframe-dir", str(repo_root / "data/BloodAnalysis/target_perframe")])
    if not _has_flag(out, "--video-root"):
        out.extend(["--video-root", str(default_video_root)])

    # For BloodAnalysis we use a single explicit video path per session from session_index.csv.
    if not _has_flag(out, "--view"):
        out.extend(["--view", "pro1"])
    if not _has_flag(out, "--single-view-output-layout"):
        out.extend(["--single-view-output-layout", "plain"])

    spatial_backend = _get_flag_value(out, "--spatial-backend", "hf")
    if spatial_backend == "local_dinov3":
        local_arch = _get_flag_value(out, "--local-dinov3-arch", "dinov3_vith16plus")
        local_weights = Path(_get_flag_value(out, "--local-dinov3-weights", str(default_local_weights)))
        spatial_tag = f"local-{local_arch}-{local_weights.stem}"
    else:
        spatial_model_name = _get_flag_value(out, "--spatial-model-name", "facebook/dinov3-vitb16-pretrain-lvd1689m")
        spatial_tag = spatial_model_name.replace("/", "--")
    temporal_model_name = _get_flag_value(out, "--temporal-model-name", "OpenGVLab/VideoMAEv2-Base")
    temporal_tag = temporal_model_name.replace("/", "--")

    if not _has_flag(out, "--out-dir"):
        out.extend(
            [
                "--out-dir",
                str(repo_root / "data/BloodAnalysis/features/dinov3" / spatial_tag / "rgb_bloodanalysis_dinov3"),
            ]
        )
    if not _has_flag(out, "--motion-out-dir"):
        out.extend(
            [
                "--motion-out-dir",
                str(
                    repo_root
                    / "data/BloodAnalysis/features/videomaev2"
                    / temporal_tag
                    / "flow_bloodanalysis_videomaev2"
                ),
            ]
        )
    return out


def main() -> None:
    sys.argv = [sys.argv[0]] + _with_bloodanalysis_defaults(sys.argv[1:])
    _base_main()


if __name__ == "__main__":
    main()
