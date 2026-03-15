#!/usr/bin/env python3
"""
Extract per-frame RVM features for BloodDraw sessions.

This script is CMeRT-compatible and writes one .npy per session with shape [T, D]:
- T == number of frames in target_perframe/<session>.npy
- D == RVM embedding dim for the selected variant

Input checkpoints are official DeepMind RVM .npz checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import math
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    default_video_root = (
        Path("/orange/yonghui.wu/chengpeng/red/PARADIAM/data")
        / "Blood-Draw-Annotation-v0-8_2025_09-23-25"
        / "blood-draw-dataset"
    )

    parser = argparse.ArgumentParser(description="Extract RVM features for BloodDraw sessions.")
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="https://storage.googleapis.com/representations4d/checkpoints/pretrain_rvm_large16_256_202497301.npz",
        help="Local path or URL to official RVM .npz checkpoint.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        choices=["small", "base", "large", "huge"],
        default="large",
        help="RVM variant matching the checkpoint.",
    )
    parser.add_argument(
        "--pooling",
        type=str,
        choices=["cls", "mean_patch", "mean_all"],
        default="cls",
        help="How to reduce token outputs to one vector per frame.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=1, help="Kept for API parity; RVM is extracted sequentially.")
    parser.add_argument("--target-fps", type=float, default=4.0)
    parser.add_argument("--resize", type=int, default=256, help="Resize short side to this value before center crop.")
    parser.add_argument("--center-crop", type=int, default=256, help="Center crop size.")

    parser.add_argument("--session-index-csv", type=Path, default=repo_root / "data/BloodDraw/session_index.csv")
    parser.add_argument("--target-perframe-dir", type=Path, default=repo_root / "data/BloodDraw/target_perframe")
    parser.add_argument("--video-root", type=Path, default=default_video_root)
    parser.add_argument("--split", type=str, default="all", choices=["all", "train", "test", "validation"])

    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output dir for RGB features. Default: "
            "data/BloodDraw/features/rvm/rvm-<variant>_pool-<pooling>/rgb_blooddraw_rvm_<tag>"
        ),
    )
    parser.add_argument("--copy-to-motion", action="store_true")
    parser.add_argument(
        "--motion-out-dir",
        type=Path,
        default=None,
        help=(
            "Output dir for motion features when --copy-to-motion is set. Default: "
            "data/BloodDraw/features/rvm/rvm-<variant>_pool-<pooling>/flow_blooddraw_rvm_<tag>"
        ),
    )

    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument(
        "--sessions",
        type=str,
        default="",
        help="Comma-separated explicit session IDs. If set, split/sharding apply on this subset.",
    )
    parser.add_argument("--max-sessions", type=int, default=0, help="0 means no limit.")
    parser.add_argument("--checkpoint-cache-dir", type=Path, default=repo_root / "cache" / "rvm_checkpoints")
    parser.add_argument("--metadata-json", type=Path, default=None, help="Optional output metadata JSON.")
    args = parser.parse_args()

    variant_tag = {
        "small": "s",
        "base": "b",
        "large": "l",
        "huge": "h",
    }[args.variant]
    model_tag = f"rvm-{args.variant}_pool-{args.pooling}"
    default_root = repo_root / "data/BloodDraw/features/rvm" / model_tag
    if args.out_dir is None:
        args.out_dir = default_root / f"rgb_blooddraw_rvm_{variant_tag}"
    if args.motion_out_dir is None:
        args.motion_out_dir = default_root / f"flow_blooddraw_rvm_{variant_tag}"
    return args


def setup_logger() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def read_session_index(path: Path) -> Dict[str, Dict[str, str]]:
    rows: Dict[str, Dict[str, str]] = {}
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            session_id = row["session_id"].strip()
            rows[session_id] = row
    return rows


def resolve_video_path(
    session_id: str,
    session_row: Optional[Dict[str, str]],
    video_root: Path,
) -> Path:
    if session_row is not None:
        p = Path(session_row["video_path"])
        if p.exists():
            return p

    collect, video_id = session_id.split("__", 1)
    candidate1 = video_root / collect / "videos" / video_id / "oak_d_pro3_color.mp4"
    candidate2 = video_root / collect / "videos" / video_id / "oak_d_pro1_color.mp4"
    if candidate1.exists():
        return candidate1
    if candidate2.exists():
        return candidate2
    raise FileNotFoundError(f"Missing video for session {session_id}: {candidate1} / {candidate2}")


def split_filter(
    sessions: Sequence[str],
    session_rows: Dict[str, Dict[str, str]],
    split: str,
) -> List[str]:
    if split == "all":
        return list(sessions)
    out = []
    for s in sessions:
        row = session_rows.get(s)
        if row is None:
            continue
        if row.get("split", "").strip() == split:
            out.append(s)
    return out


def shard_filter(sessions: Sequence[str], num_shards: int, shard_index: int) -> List[str]:
    if num_shards <= 1:
        return list(sessions)
    return [s for i, s in enumerate(sessions) if i % num_shards == shard_index]


def make_target_indices(num_target_frames: int, target_fps: float, video_fps: float, num_video_frames: int) -> np.ndarray:
    target_times = np.arange(num_target_frames, dtype=np.float64) / float(target_fps)
    indices = np.rint(target_times * float(video_fps)).astype(np.int64)
    return np.clip(indices, 0, max(0, num_video_frames - 1))


def maybe_download_checkpoint(checkpoint_arg: str, checkpoint_cache_dir: Path) -> Path:
    def _download_with_cli(url: str, dst: Path) -> None:
        if shutil.which("curl"):
            subprocess.run(
                ["curl", "-L", "--retry", "3", "--retry-delay", "2", "-k", url, "-o", str(dst)],
                check=True,
            )
            return
        if shutil.which("wget"):
            subprocess.run(
                ["wget", "--tries=3", "--no-check-certificate", "-O", str(dst), url],
                check=True,
            )
            return
        raise RuntimeError("No curl/wget found for SSL fallback download.")

    if checkpoint_arg.startswith("http://") or checkpoint_arg.startswith("https://"):
        checkpoint_cache_dir.mkdir(parents=True, exist_ok=True)
        out_path = checkpoint_cache_dir / Path(checkpoint_arg).name
        if out_path.exists() and out_path.stat().st_size > 0:
            logging.info("Using cached checkpoint: %s", out_path)
            return out_path
        if out_path.exists() and out_path.stat().st_size == 0:
            logging.warning("Removing empty cached checkpoint: %s", out_path)
            out_path.unlink(missing_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        logging.info("Downloading checkpoint: %s -> %s", checkpoint_arg, out_path)
        try:
            urllib.request.urlretrieve(checkpoint_arg, tmp_path)  # noqa: S310
        except Exception as exc:  # noqa: BLE001
            logging.warning("urlretrieve failed (%s). Trying SSL-fallback downloader.", exc)
            tmp_path.unlink(missing_ok=True)
            _download_with_cli(checkpoint_arg, tmp_path)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded checkpoint is empty: {tmp_path}")
        tmp_path.replace(out_path)
        return out_path
    out_path = Path(checkpoint_arg)
    if not out_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {out_path}")
    return out_path


# ------------------------------
# RVM model (PyTorch inference implementation from official RVM Colab)
# ------------------------------

VIT_SIZES = {
    "mu": (32, 1, 128, 2),
    "Ti": (192, 12, 768, 3),
    "S": (384, 12, 1536, 6),
    "M": (512, 12, 2048, 8),
    "B": (768, 12, 3072, 12),
    "L": (1024, 24, 4096, 16),
    "H": (1280, 32, 5120, 16),
    "g": (1408, 40, 6144, 16),
    "G": (1664, 48, 8192, 16),
    "e": (1792, 56, 15360, 16),
}

RVM_VARIANT_TO_VIT = {
    "small": "S",
    "base": "B",
    "large": "L",
    "huge": "H",
}


@dataclasses.dataclass(frozen=True)
class ViTSpec:
    hidden_size: int
    num_layers: int
    mlp_size: int
    num_heads: int
    patch_size: Optional[int] = None

    @classmethod
    def from_variant_string(cls, variant_str: str) -> "ViTSpec":
        m = re.match(r"^([Vv][Ii][Tt][-_])?(?P<name>[a-zA-Z]{1,2})(/(?P<patch>\d+))?$", variant_str)
        if m is None:
            raise ValueError(f"Invalid variant string: {variant_str!r}")
        name = m.groupdict()["name"]
        if name not in VIT_SIZES:
            raise ValueError(f"Unsupported ViT variant: {name}")
        spec = cls(*VIT_SIZES[name])
        patch_size = m.groupdict()["patch"]
        if patch_size is not None:
            spec = dataclasses.replace(spec, patch_size=int(patch_size))
        return spec


class PatchEmbedding(nn.Module):
    def __init__(self, patch_size: Tuple[int, int] = (16, 16), num_features: int = 1024):
        super().__init__()
        self.patch_size = patch_size
        self.num_features = num_features
        self.Conv_0 = nn.Conv2d(in_channels=3, out_channels=num_features, kernel_size=patch_size, stride=patch_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, C]
        x = x.permute(0, 3, 1, 2)
        return self.Conv_0(x).permute(0, 2, 3, 1)


def get_mae_sinusoid_encoding_table(n_position: int, d_hid: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    def get_position_angle_vec(position: int) -> List[float]:
        return [position / math.pow(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.tensor(sinusoid_table, dtype=dtype)[None, ...]


class SincosPosEmb(nn.Module):
    def __init__(self, base_token_shape: Optional[Tuple[int, int]] = None):
        super().__init__()
        self.base_token_shape = base_token_shape

    def forward(self, tokens_shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
        d = tokens_shape[-1]
        if self.base_token_shape is not None:
            h, w = self.base_token_shape
        else:
            h, w = tokens_shape[-3], tokens_shape[-2]

        posenc = get_mae_sinusoid_encoding_table(h * w, d)  # [1, h*w, d]
        posenc = posenc.view(1, h, w, d)  # [1, h, w, d]

        *b, tokens_h, tokens_w, _ = tokens_shape
        for _ in range(len(b) - 1):
            posenc = posenc.expand(*b, -1, -1, -1)

        if tokens_h != h or tokens_w != w:
            posenc = posenc.view(-1, h, w, d)
            posenc = F.interpolate(
                posenc.permute(0, 3, 1, 2),
                size=(tokens_h, tokens_w),
                mode="bicubic",
                align_corners=False,
            ).permute(0, 2, 3, 1)
            posenc = posenc.view(*b, tokens_h, tokens_w, d)

        return posenc.to(device)


class Tokenizer(nn.Module):
    def __init__(self, patch_embedding: nn.Module, posenc: nn.Module):
        super().__init__()
        self.patch_embedding = patch_embedding
        self.posenc = posenc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embedding(x)
        posenc = self.posenc(tokens.shape, tokens.device)
        tokens += posenc
        return tokens


class TransformerMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_size: Optional[int] = None):
        super().__init__()
        self.hidden_size = 4 * input_dim if hidden_size is None else hidden_size
        self.dense_in = nn.Linear(input_dim, self.hidden_size)
        self.dense_out = nn.Linear(self.hidden_size, input_dim)
        nn.init.xavier_uniform_(self.dense_in.weight)
        nn.init.zeros_(self.dense_in.bias)
        nn.init.xavier_uniform_(self.dense_out.weight)
        nn.init.zeros_(self.dense_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.dense_in(x))
        return self.dense_out(h)


class ImprovedMultiHeadDotProductAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        qk_features: Optional[int] = None,
        v_features: Optional[int] = None,
        out_features: Optional[int] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.qk_features = qk_features or embed_dim
        self.v_features = v_features or self.qk_features
        self.out_features = out_features or embed_dim

        self.head_dim_qk = self.qk_features // self.num_heads
        self.head_dim_v = self.v_features // self.num_heads

        self.query = nn.Linear(embed_dim, self.qk_features)
        self.key = nn.Linear(embed_dim, self.qk_features)
        self.value = nn.Linear(embed_dim, self.v_features)
        self.out = nn.Linear(self.v_features, self.out_features)

    def forward(
        self,
        inputs_q: torch.Tensor,
        inputs_k: Optional[torch.Tensor] = None,
        inputs_v: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len_q, _ = inputs_q.shape
        if inputs_k is None:
            inputs_k = inputs_q
        if inputs_v is None:
            inputs_v = inputs_k

        seq_len_k = inputs_k.shape[1]
        query = self.query(inputs_q).view(batch_size, seq_len_q, self.num_heads, self.head_dim_qk)
        key = self.key(inputs_k).view(batch_size, seq_len_k, self.num_heads, self.head_dim_qk)
        value = self.value(inputs_v).view(batch_size, seq_len_k, self.num_heads, self.head_dim_v)

        query_scaled = query / math.sqrt(self.head_dim_qk)
        attn_weights = torch.einsum("bqhd,bkhd->bhqk", query_scaled, key)
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float("-inf"))
        attn_weights = F.softmax(attn_weights, dim=-1)

        x = torch.einsum("bhqk,bkhd->bqhd", attn_weights, value)
        x = x.reshape(batch_size, seq_len_q, self.num_heads * self.head_dim_v)
        return self.out(x)


class PreNormBlock(nn.Module):
    def __init__(self, attention_norm: nn.Module, mlp_norm: nn.Module, attention: nn.Module, mlp: nn.Module):
        super().__init__()
        self.attention_norm = attention_norm
        self.mlp_norm = mlp_norm
        self.attention = attention
        self.mlp = mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.attention_norm(x)
        x = x + self.attention(norm_x)
        norm_x = self.mlp_norm(x)
        x = x + self.mlp(norm_x)
        return x


class Transformer(nn.Module):
    def __init__(self, num_layers: int, hidden_size: int, num_heads: int, mlp_size: int, qk_features=None, v_features=None):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                PreNormBlock(
                    attention_norm=nn.LayerNorm(hidden_size, eps=1e-6, dtype=torch.float32),
                    mlp_norm=nn.LayerNorm(hidden_size, eps=1e-6, dtype=torch.float32),
                    attention=ImprovedMultiHeadDotProductAttention(
                        embed_dim=hidden_size,
                        num_heads=num_heads,
                        qk_features=qk_features or hidden_size,
                        v_features=v_features or hidden_size,
                    ),
                    mlp=TransformerMLP(input_dim=hidden_size, hidden_size=mlp_size),
                )
                for _ in range(num_layers)
            ]
        )
        self.LayerNorm_0 = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.LayerNorm_0(x)

    @classmethod
    def from_variant_str(cls, variant_str: str, **kwargs):
        spec = ViTSpec.from_variant_string(variant_str)
        all_kwargs = dict(
            num_layers=spec.num_layers,
            hidden_size=spec.hidden_size,
            mlp_size=spec.mlp_size,
            num_heads=spec.num_heads,
        )
        all_kwargs.update(kwargs)
        return cls(**all_kwargs)


class CrossAttentionBlock(nn.Module):
    def __init__(self, num_heads: int, num_feats: int, mlp_dim: int, dtype=torch.float32):
        super().__init__()
        self.attention_norm = nn.LayerNorm(num_feats, eps=1e-6, dtype=dtype)
        self.mlp_norm = nn.LayerNorm(num_feats, eps=1e-6, dtype=dtype)
        self.ca_attention_norm = nn.LayerNorm(num_feats, eps=1e-6, dtype=dtype)
        self.attention = ImprovedMultiHeadDotProductAttention(embed_dim=num_feats, num_heads=num_heads)
        self.ca_attention = ImprovedMultiHeadDotProductAttention(embed_dim=num_feats, num_heads=num_heads)
        self.mlp = TransformerMLP(input_dim=num_feats, hidden_size=mlp_dim)

    def forward(self, x: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        x = x + self.ca_attention(inputs_q=self.ca_attention_norm(x), inputs_k=x_kv, inputs_v=x_kv)
        x = x + self.mlp(self.mlp_norm(x))
        x = x + self.attention(self.attention_norm(x))
        return x


class CrossAttentionTransformer(nn.Module):
    def __init__(self, num_layers: int, num_heads: int, num_feats: int, mlp_dim: int, dtype=torch.float32):
        super().__init__()
        self.xa_blocks = nn.ModuleList(
            [CrossAttentionBlock(num_heads, num_feats, mlp_dim, dtype=dtype) for _ in range(num_layers)]
        )
        self.output_norm = nn.LayerNorm(num_feats, eps=1e-6, dtype=dtype)

    def forward(self, inputs: torch.Tensor, inputs_kv: torch.Tensor) -> torch.Tensor:
        x = inputs
        for block in self.xa_blocks:
            x = block(x, inputs_kv)
        return self.output_norm(x)


class RandomStateInit(nn.Module):
    def forward(self, inputs: torch.Tensor, batch_shape: Tuple[int, ...]) -> torch.Tensor:
        shape = inputs.shape[-2:]
        return 0 * torch.randn(batch_shape + shape, dtype=inputs.dtype, device=inputs.device)


def layer_norm_no_bias(num_feats: int, eps: float) -> nn.Module:
    try:
        return nn.LayerNorm(num_feats, eps=eps, bias=False)  # torch >= 2.1
    except TypeError:
        return nn.LayerNorm(num_feats, eps=eps)  # fallback


class GatedTransformerCore(nn.Module):
    def __init__(self, transformer: nn.Module, initializer: nn.Module, token_dim: int, state_layer_norm: nn.Module):
        super().__init__()
        self.transformer = transformer
        self.initializer = initializer
        self.token_dim = token_dim
        self.state_layer_norm = state_layer_norm
        self.input_update = nn.Linear(token_dim, token_dim, bias=False)
        self.input_reset = nn.Linear(token_dim, token_dim, bias=False)
        self.state_update = nn.Linear(token_dim, token_dim, bias=False)
        self.state_reset = nn.Linear(token_dim, token_dim, bias=False)

    def forward(self, inputs: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        update_gate = torch.sigmoid(self.input_update(inputs) + self.state_update(state))
        reset_gate = torch.sigmoid(self.input_reset(inputs) + self.state_reset(state))
        h = self.transformer(inputs, inputs_kv=reset_gate * self.state_layer_norm(state))
        output = (1 - update_gate) * state + update_gate * h
        state = output
        return output, state


class VideoSiamMAE(nn.Module):
    def __init__(self, tokenizer: nn.Module, encoder: nn.Module, rnn_core: nn.Module, latent_emb_dim: int):
        super().__init__()
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.rnn_core = rnn_core
        self.latent_emb_dim = latent_emb_dim
        self.cls_token = nn.Parameter(torch.randn(1, 1, latent_emb_dim) * 0.02)

    def forward(self, frame: torch.Tensor, state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        frame_tokens = self.tokenizer(frame)
        frame_tokens = frame_tokens.view(frame_tokens.shape[0], -1, frame_tokens.shape[-1])
        cls_token = self.cls_token.expand(frame_tokens.shape[0], -1, -1)
        frame_tokens = torch.cat([cls_token, frame_tokens], dim=-2)
        encoded_frame_tokens = self.encoder(frame_tokens)
        if state is None:
            state = self.rnn_core.initializer(encoded_frame_tokens, batch_shape=(frame_tokens.shape[0],))
        features, state = self.rnn_core(encoded_frame_tokens, state)
        return features, state


def build_rvm_model(variant: str) -> Tuple[nn.Module, int]:
    vit_variant = RVM_VARIANT_TO_VIT[variant]
    spec = ViTSpec.from_variant_string(vit_variant)
    hidden = spec.hidden_size
    mlp = spec.mlp_size
    heads = spec.num_heads

    model = VideoSiamMAE(
        tokenizer=Tokenizer(
            patch_embedding=PatchEmbedding(patch_size=(16, 16), num_features=hidden),
            posenc=SincosPosEmb(base_token_shape=(16, 16)),
        ),
        encoder=Transformer.from_variant_str(variant_str=vit_variant),
        rnn_core=GatedTransformerCore(
            transformer=CrossAttentionTransformer(
                num_layers=4,
                num_heads=heads,
                num_feats=hidden,
                mlp_dim=mlp,
                dtype=torch.float32,
            ),
            initializer=RandomStateInit(),
            token_dim=hidden,
            state_layer_norm=layer_norm_no_bias(hidden, eps=1e-4),
        ),
        latent_emb_dim=hidden,
    )
    return model, hidden


def recover_tree(flat_dict: Dict[str, np.ndarray]) -> Dict[str, object]:
    tree: Dict[str, object] = {}
    for k, v in flat_dict.items():
        parts = k.split("/")
        node = tree
        for part in parts[:-1]:
            if part not in node:
                node[part] = {}
            node = node[part]  # type: ignore[assignment]
        node[parts[-1]] = v
    return tree


def flatten_flax_params(params: Dict[str, object], parent_key: str = "") -> Dict[str, np.ndarray]:
    items: Dict[str, np.ndarray] = {}
    for k, v in params.items():
        new_key = f"{parent_key}.{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_flax_params(v, new_key))
        else:
            items[new_key] = np.array(v)
    return items


def flax_to_torch(flat_flax: Dict[str, np.ndarray], torch_model: nn.Module) -> Tuple[int, int]:
    loaded = 0
    missing = 0
    for name, param in torch_model.named_parameters():
        name_fixed = name.replace("layers.", "layers_").replace("blocks.", "blocks_")
        flax_key = None

        if name == "cls_token":
            flax_key = "cls_token"
        elif name.endswith("weight"):
            flax_key = name_fixed.replace("weight", "kernel")
            if flax_key not in flat_flax:
                flax_key = name_fixed.replace("weight", "scale")
        elif name.endswith("bias"):
            flax_key = name_fixed

        if flax_key is None or flax_key not in flat_flax:
            missing += 1
            continue

        array = np.array(flat_flax[flax_key])
        tensor = torch.tensor(array)

        if param.ndim == 4:
            # Flax conv: [H, W, in, out] -> Torch: [out, in, H, W]
            if tensor.ndim == 5 and tensor.shape[0] == 1:
                tensor = tensor[0]
            tensor = tensor.permute(3, 2, 0, 1)
        elif param.ndim == 2:
            if tensor.ndim == 2:
                tensor = tensor.T
            elif tensor.ndim == 3:
                if param.shape[0] == tensor.shape[-1] * tensor.shape[-2]:
                    tensor = tensor.reshape(tensor.shape[0], -1).T
                else:
                    tensor = tensor.reshape(-1, tensor.shape[-1]).T
            else:
                raise ValueError(f"Unexpected kernel shape {tensor.shape} for {name}")

        tensor = tensor.reshape(param.shape)
        with torch.no_grad():
            param.copy_(tensor.to(dtype=param.dtype))
        loaded += 1
    return loaded, missing


def load_rvm_checkpoint(model: nn.Module, checkpoint_path: Path) -> Tuple[int, int]:
    restored_params = recover_tree(dict(np.load(checkpoint_path, allow_pickle=False)))
    flat_flax = flatten_flax_params(restored_params)
    return flax_to_torch(flat_flax, model)


def preprocess_frame_rgb(rgb: np.ndarray, resize: int, center_crop: int) -> np.ndarray:
    # Resize shorter side then center crop to square size.
    h, w = rgb.shape[:2]
    if h < 2 or w < 2:
        raise RuntimeError(f"Invalid frame size: {rgb.shape}")

    if h < w:
        new_h = resize
        new_w = int(round(w * (resize / h)))
    else:
        new_w = resize
        new_h = int(round(h * (resize / w)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    y0 = max(0, (new_h - center_crop) // 2)
    x0 = max(0, (new_w - center_crop) // 2)
    y1 = y0 + center_crop
    x1 = x0 + center_crop
    cropped = resized[y0:y1, x0:x1]
    if cropped.shape[0] != center_crop or cropped.shape[1] != center_crop:
        padded = np.zeros((center_crop, center_crop, 3), dtype=cropped.dtype)
        padded[: cropped.shape[0], : cropped.shape[1]] = cropped
        cropped = padded
    return cropped.astype(np.float32) / 255.0


def pooled_feature(tokens: torch.Tensor, pooling: str) -> torch.Tensor:
    # tokens: [1, N+1, D], token 0 is CLS.
    if pooling == "cls":
        return tokens[:, 0, :]
    if pooling == "mean_patch":
        return tokens[:, 1:, :].mean(dim=1)
    if pooling == "mean_all":
        return tokens.mean(dim=1)
    raise ValueError(f"Unknown pooling: {pooling}")


def extract_session_features(
    video_path: Path,
    num_target_frames: int,
    target_fps: float,
    model: nn.Module,
    device: torch.device,
    resize: int,
    center_crop: int,
    pooling: str,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(video_fps) or video_fps <= 0:
        video_fps = target_fps

    num_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if num_video_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has invalid frame count: {video_path}")

    frame_indices = make_target_indices(num_target_frames, target_fps, video_fps, num_video_frames)

    # Recurrent model is evaluated on unique sampled frames; duplicate target indices reuse cached features.
    unique_indices = np.unique(frame_indices)
    unique_feats: Dict[int, np.ndarray] = {}

    current_video_idx = 0
    state: Optional[torch.Tensor] = None

    with torch.no_grad():
        for needed in unique_indices:
            while current_video_idx <= int(needed):
                ret, frame_bgr = cap.read()
                if not ret:
                    cap.release()
                    raise RuntimeError(
                        f"Decode failed at frame {current_video_idx} / needed {needed} for video {video_path}"
                    )
                if current_video_idx == int(needed):
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                current_video_idx += 1

            inp = preprocess_frame_rgb(rgb, resize=resize, center_crop=center_crop)
            tensor = torch.from_numpy(inp).unsqueeze(0).to(device=device, dtype=torch.float32)
            tokens, state = model(tensor, state)
            vec = pooled_feature(tokens, pooling=pooling).squeeze(0).detach().float().cpu().numpy()
            unique_feats[int(needed)] = vec

    cap.release()

    ordered = np.stack([unique_feats[int(idx)] for idx in frame_indices], axis=0).astype(np.float32)
    if ordered.shape[0] != num_target_frames:
        raise RuntimeError(f"Feature length mismatch for {video_path}: got {ordered.shape[0]}, expected {num_target_frames}")
    return ordered


def main() -> None:
    args = parse_args()
    setup_logger()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.copy_to_motion:
        args.motion_out_dir.mkdir(parents=True, exist_ok=True)

    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be in [0, num_shards)")

    session_rows: Dict[str, Dict[str, str]] = {}
    if args.session_index_csv.exists():
        session_rows = read_session_index(args.session_index_csv)
    else:
        logging.warning("session_index.csv not found: %s (continuing with fallback video lookup)", args.session_index_csv)

    if args.sessions.strip():
        sessions = [s.strip() for s in args.sessions.split(",") if s.strip()]
    else:
        sessions = sorted([p.stem for p in args.target_perframe_dir.glob("*.npy")])

    if not sessions:
        raise RuntimeError(f"No sessions found from {args.target_perframe_dir}")

    sessions = split_filter(sessions, session_rows, args.split)
    sessions = shard_filter(sessions, args.num_shards, args.shard_index)
    if args.max_sessions > 0:
        sessions = sessions[: args.max_sessions]

    logging.info("Sessions selected: %d", len(sessions))
    if len(sessions) == 0:
        logging.info("No sessions to process. Exiting.")
        return

    if args.dry_run:
        num_ok = 0
        num_fail = 0
        failed_sessions: List[str] = []
        for idx, session_id in enumerate(sessions, start=1):
            try:
                target_path = args.target_perframe_dir / f"{session_id}.npy"
                if not target_path.exists():
                    raise FileNotFoundError(f"Missing target file: {target_path}")
                row = session_rows.get(session_id)
                video_path = resolve_video_path(session_id, row, args.video_root)
                logging.info("[dry-run] %s -> %s", session_id, video_path)
                num_ok += 1
            except Exception as exc:  # noqa: BLE001
                logging.error("[dry-run] failed %s: %s", session_id, exc)
                failed_sessions.append(session_id)
                num_fail += 1

            if idx % args.log_every == 0:
                logging.info("Dry-run progress %d/%d | ok=%d fail=%d", idx, len(sessions), num_ok, num_fail)

        summary = {
            "checkpoint": str(args.checkpoint),
            "variant": args.variant,
            "pooling": args.pooling,
            "device": None,
            "target_fps": args.target_fps,
            "split": args.split,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "sessions_total": len(sessions),
            "sessions_ok": num_ok,
            "sessions_skipped": 0,
            "sessions_failed": num_fail,
            "feature_dim": None,
            "out_dir": str(args.out_dir),
            "motion_out_dir": str(args.motion_out_dir) if args.copy_to_motion else None,
            "failed_sessions": failed_sessions,
            "dry_run": True,
        }
        logging.info("Summary: %s", json.dumps(summary, indent=2))
        if args.metadata_json is not None:
            args.metadata_json.parent.mkdir(parents=True, exist_ok=True)
            with args.metadata_json.open("w") as f:
                json.dump(summary, f, indent=2)
        if num_fail > 0:
            raise SystemExit(2)
        return

    checkpoint_path = maybe_download_checkpoint(args.checkpoint, args.checkpoint_cache_dir)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, expected_dim = build_rvm_model(args.variant)
    loaded, missing = load_rvm_checkpoint(model, checkpoint_path)
    model = model.to(device)
    model.eval()
    logging.info(
        "RVM loaded | variant=%s expected_dim=%d loaded_params=%d missing_params=%d",
        args.variant,
        expected_dim,
        loaded,
        missing,
    )

    dim_seen = None
    num_ok = 0
    num_skip = 0
    num_fail = 0
    failed_sessions: List[str] = []

    for idx, session_id in enumerate(sessions, start=1):
        out_path = args.out_dir / f"{session_id}.npy"
        motion_path = args.motion_out_dir / f"{session_id}.npy"

        if out_path.exists() and not args.overwrite:
            if args.copy_to_motion and not motion_path.exists():
                arr = np.load(out_path, mmap_mode="r")
                np.save(motion_path, arr.astype(np.float32))
            num_skip += 1
            continue

        target_path = args.target_perframe_dir / f"{session_id}.npy"
        if not target_path.exists():
            logging.error("Missing target file for %s: %s", session_id, target_path)
            failed_sessions.append(session_id)
            num_fail += 1
            continue

        try:
            target = np.load(target_path, mmap_mode="r")
            target_len = int(target.shape[0])
            row = session_rows.get(session_id)
            video_path = resolve_video_path(session_id, row, args.video_root)

            feats = extract_session_features(
                video_path=video_path,
                num_target_frames=target_len,
                target_fps=args.target_fps,
                model=model,
                device=device,
                resize=args.resize,
                center_crop=args.center_crop,
                pooling=args.pooling,
            )

            if dim_seen is None:
                dim_seen = int(feats.shape[1])
                logging.info("Detected feature dim: %d", dim_seen)
            elif int(feats.shape[1]) != dim_seen:
                raise RuntimeError(f"Inconsistent dim for {session_id}: got {feats.shape[1]} vs expected {dim_seen}")

            np.save(out_path, feats.astype(np.float32))
            if args.copy_to_motion:
                np.save(motion_path, feats.astype(np.float32))
            num_ok += 1
        except Exception as exc:  # noqa: BLE001
            logging.exception("Failed session %s: %s", session_id, exc)
            failed_sessions.append(session_id)
            num_fail += 1

        if idx % args.log_every == 0:
            logging.info(
                "Progress %d/%d | ok=%d skip=%d fail=%d",
                idx,
                len(sessions),
                num_ok,
                num_skip,
                num_fail,
            )

    summary = {
        "checkpoint": str(checkpoint_path),
        "variant": args.variant,
        "pooling": args.pooling,
        "device": str(device),
        "target_fps": args.target_fps,
        "split": args.split,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "sessions_total": len(sessions),
        "sessions_ok": num_ok,
        "sessions_skipped": num_skip,
        "sessions_failed": num_fail,
        "feature_dim": dim_seen,
        "out_dir": str(args.out_dir),
        "motion_out_dir": str(args.motion_out_dir) if args.copy_to_motion else None,
        "failed_sessions": failed_sessions,
    }
    logging.info("Summary: %s", json.dumps(summary, indent=2))

    if args.metadata_json is not None:
        args.metadata_json.parent.mkdir(parents=True, exist_ok=True)
        with args.metadata_json.open("w") as f:
            json.dump(summary, f, indent=2)

    if num_fail > 0:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
