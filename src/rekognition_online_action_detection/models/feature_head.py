# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

__all__ = ['build_feature_head']

from pathlib import Path

import torch
import torch.nn as nn

from rekognition_online_action_detection.utils.registry import Registry

FEATURE_HEADS = Registry()
FEATURE_SIZES = {
    'rgb_anet_resnet50': 2048,
    'flow_anet_resnet50': 2048,
    'rgb_kinetics_bninception': 1024,
    'flow_kinetics_bninception': 1024,
    'flow_nv_kinetics_bninception': 1024,
    'rgb_kinetics_resnet50': 2048,
    'flow_kinetics_resnet50': 2048,
    'obj_ek55_fasterrcnn': 352,
    'rgb_i3d': 1024,
    'rgb_resnet152_audio': 2176,
    'vitg14_rgb_fps24_len6_pos4_stride6_h224_w224': 1536,
    'vitg14_rgb_fps24_len6_pos4_stride6_h336_w336': 1536,
    'vitg14_rgb_fps24_len6_pos4_stride6_h448_w448': 1536,
    'vitg14_rgb_fps24_len6_pos4_stride6_h448_w448_half': 1536,
    'vitg14_rgb_fps24_len6_pos4_stride6_h224_w224_half_crop': 1536,
    # BloodDraw custom feature aliases
    'rgb_blooddraw_vision_1024': 1024,
    'flow_blooddraw_vision_1024': 1024,
    'rgb_blooddraw_siglip2': 1152,
    'flow_blooddraw_siglip2': 1152,
    'rgb_blooddraw_rvm_s': 384,
    'flow_blooddraw_rvm_s': 384,
    'rgb_blooddraw_rvm_b': 768,
    'flow_blooddraw_rvm_b': 768,
    'rgb_blooddraw_rvm_l': 1024,
    'flow_blooddraw_rvm_l': 1024,
    'rgb_blooddraw_rvm_h': 1280,
    'flow_blooddraw_rvm_h': 1280,
    'rgb_blooddraw_vision_1536': 1536,
    'flow_blooddraw_vision_1536': 1536,
    'rgb_blooddraw_vision_2048': 2048,
    'flow_blooddraw_vision_2048': 2048,
}

def _infer_feature_size_from_directory(cfg, feature_name: str):
    feature_path = Path(str(feature_name))
    if not feature_path.is_absolute():
        feature_path = Path(str(cfg.DATA.DATA_ROOT)) / feature_path

    if not feature_path.exists() or not feature_path.is_dir():
        return None

    sample = None
    for p in feature_path.glob('*.npy'):
        sample = p
        break
    if sample is None:
        return None

    import numpy as np

    arr = np.load(sample, mmap_mode='r')
    if arr.ndim < 2:
        return None
    return int(arr.shape[-1])


def _resolve_feature_size(feature_name: str, cfg=None) -> int:
    # Support either alias keys (e.g., rgb_blooddraw_siglip2) or
    # nested dataset paths (e.g., features/siglip2/<model>/rgb_blooddraw_siglip2).
    if feature_name in FEATURE_SIZES:
        return FEATURE_SIZES[feature_name]
    tail = str(feature_name).replace('\\', '/').rstrip('/').split('/')[-1]
    if tail in FEATURE_SIZES:
        return FEATURE_SIZES[tail]
    if cfg is not None:
        inferred = _infer_feature_size_from_directory(cfg, feature_name)
        if inferred is not None:
            FEATURE_SIZES[feature_name] = inferred
            FEATURE_SIZES[tail] = inferred
            return inferred
    raise KeyError(f'Unknown feature spec: {feature_name}')


@FEATURE_HEADS.register('THUMOS_TESTRA')
@FEATURE_HEADS.register('EK100_TESTRA')
@FEATURE_HEADS.register('CrossTask_TESTRA')
class BaseFeatureHead(nn.Module):

    def __init__(self, cfg):
        super(BaseFeatureHead, self).__init__()

        if cfg.INPUT.MODALITY in ['visual', 'motion', 'object',
                                  'visual+motion', 'visual+motion+object']:
            self.with_visual = 'visual' in cfg.INPUT.MODALITY
            self.with_motion = 'motion' in cfg.INPUT.MODALITY
            self.with_object = 'object' in cfg.INPUT.MODALITY
        else:
            raise RuntimeError('Unknown modality of {}'.format(cfg.INPUT.MODALITY))

        if self.with_visual and self.with_motion and self.with_object:
            visual_size = _resolve_feature_size(cfg.INPUT.VISUAL_FEATURE, cfg)
            motion_size = _resolve_feature_size(cfg.INPUT.MOTION_FEATURE, cfg)
            object_size = _resolve_feature_size(cfg.INPUT.OBJECT_FEATURE, cfg)
            fusion_size = visual_size + motion_size + object_size
        elif self.with_visual and self.with_motion:
            visual_size = _resolve_feature_size(cfg.INPUT.VISUAL_FEATURE, cfg)
            motion_size = _resolve_feature_size(cfg.INPUT.MOTION_FEATURE, cfg)
            fusion_size = visual_size + motion_size
        elif self.with_visual:
            fusion_size = _resolve_feature_size(cfg.INPUT.VISUAL_FEATURE, cfg)
        elif self.with_motion:
            fusion_size = _resolve_feature_size(cfg.INPUT.MOTION_FEATURE, cfg)
        elif self.with_object:
            fusion_size = _resolve_feature_size(cfg.INPUT.OBJECT_FEATURE, cfg)

        self.d_model = fusion_size

        if cfg.MODEL.FEATURE_HEAD.LINEAR_ENABLED:
            if cfg.MODEL.FEATURE_HEAD.LINEAR_OUT_FEATURES != -1:
                self.d_model = cfg.MODEL.FEATURE_HEAD.LINEAR_OUT_FEATURES
            self.input_linear = nn.Sequential(
                nn.Linear(fusion_size, self.d_model),
                nn.ReLU(inplace=True),
            )
        else:
            self.input_linear = nn.Identity()
        if cfg.MODEL.FEATURE_HEAD.DROPOUT > 0:
            self.dropout = nn.Dropout(cfg.MODEL.FEATURE_HEAD.DROPOUT)
        else:
            self.dropout = None

    def forward(self, visual_input, motion_input, object_input):
        if self.with_visual and self.with_motion and self.with_object:
            fusion_input = torch.cat((visual_input, motion_input,
                                      object_input), dim=-1)
        elif self.with_visual and self.with_motion:
            fusion_input = torch.cat((visual_input, motion_input), dim=-1)
        elif self.with_visual:
            fusion_input = visual_input
        elif self.with_motion:
            fusion_input = motion_input
        elif self.with_object:
            fusion_input = object_input
        if self.dropout is not None:
            fusion_input = self.dropout(fusion_input)
        fusion_input = self.input_linear(fusion_input)
        return fusion_input

@FEATURE_HEADS.register('THUMOS')
@FEATURE_HEADS.register('EK100')
@FEATURE_HEADS.register('CrossTask')
@FEATURE_HEADS.register('BloodDraw')
@FEATURE_HEADS.register('BloodAnalysis')
class BaseFeatureHead_mat(nn.Module):

    def __init__(self, cfg):
        from rekognition_online_action_detection.models.feature_head import FEATURE_SIZES
        super(BaseFeatureHead_mat, self).__init__()

        MODALITY = cfg.INPUT.MODALITY
        if cfg.INPUT.MODALITY == 'visual+motion':
            MODALITY = 'twostream'
        if MODALITY in ['visual', 'motion', 'twostream']:
            self.with_visual = 'motion' not in MODALITY
            self.with_motion = 'visual' not in MODALITY
        else:
            raise RuntimeError('Unknown modality of {}'.format(cfg.INPUT.MODALITY))

        if self.with_visual and self.with_motion:
            visual_size = _resolve_feature_size(cfg.INPUT.VISUAL_FEATURE, cfg)
            motion_size = _resolve_feature_size(cfg.INPUT.MOTION_FEATURE, cfg)
            fusion_size = visual_size + motion_size
        elif self.with_visual:
            visual_size = _resolve_feature_size(cfg.INPUT.VISUAL_FEATURE, cfg)
            fusion_size = visual_size
        elif self.with_motion:
            motion_size = _resolve_feature_size(cfg.INPUT.MOTION_FEATURE, cfg)
            fusion_size = motion_size

        self.d_model = fusion_size

        if cfg.MODEL.FEATURE_HEAD.LINEAR_ENABLED:
            if cfg.MODEL.FEATURE_HEAD.LINEAR_OUT_FEATURES != -1:
                self.d_model = cfg.MODEL.FEATURE_HEAD.LINEAR_OUT_FEATURES
            if self.with_motion:
                self.motion_linear = nn.Sequential(
                    nn.Linear(motion_size, self.d_model),
                    nn.LayerNorm(self.d_model),
                    nn.ReLU(inplace=True)
                )
            if self.with_visual:
                self.visual_linear = nn.Sequential(
                    nn.Linear(visual_size, self.d_model),
                    nn.LayerNorm(self.d_model),
                    nn.ReLU(inplace=True)
                )
            if self.with_motion and self.with_visual:
                self.input_linear = nn.Sequential(
                    nn.Linear(2 * self.d_model, self.d_model),
                    nn.LayerNorm(self.d_model),
                    nn.ReLU(inplace=True)
                )
        else:
            if self.with_motion:
                self.motion_linear = nn.Identity()
            if self.with_visual:
                self.visual_linear = nn.Identity()
            if self.with_motion and self.with_visual:
                self.input_linear = nn.Identity()

    def forward(self, visual_input, motion_input):
        if self.with_visual and self.with_motion:
            visual_input = self.visual_linear(visual_input)
            motion_input  = self.motion_linear(motion_input)
            fusion_input = torch.cat((visual_input, motion_input), dim=-1)
            fusion_input = self.input_linear(fusion_input)
        elif self.with_visual:
            fusion_input = self.visual_linear(visual_input)
        elif self.with_motion:
            fusion_input = self.motion_linear(motion_input)

        return fusion_input


def build_feature_head(cfg):
    feature_head = FEATURE_HEADS[cfg.DATA.DATA_NAME]
    return feature_head(cfg)
