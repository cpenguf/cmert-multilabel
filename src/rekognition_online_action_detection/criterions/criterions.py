# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

__all__ = ['build_criterion']

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import os.path as osp
from functools import partial

from rekognition_online_action_detection.utils.registry import Registry

CRITERIONS = Registry()


def _reduce_sample_loss(output, reduction='mean', valid=None, sample_weight=None):
    if valid is None:
        valid = torch.ones(output.shape[0], dtype=torch.bool, device=output.device)
    if valid.sum().item() == 0:
        return torch.mean(torch.zeros_like(output))

    output = output[valid]
    if sample_weight is not None:
        sample_weight = sample_weight.to(device=output.device, dtype=output.dtype).reshape(-1)
        if sample_weight.numel() != valid.numel():
            raise ValueError(
                f'sample_weight length ({sample_weight.numel()}) must match '
                f'number of samples ({valid.numel()})'
            )
        sample_weight = sample_weight[valid]
        output = output * sample_weight
        if reduction == 'mean':
            return output.sum() / sample_weight.sum().clamp(min=1e-8)
        elif reduction == 'sum':
            return output.sum()
        else:
            return output

    if reduction == 'mean':
        return torch.mean(output)
    elif reduction == 'sum':
        return torch.sum(output)
    else:
        return output


@CRITERIONS.register('MCE')
class MultipCrossEntropyLoss(nn.Module):

    def __init__(self, reduction='mean', ignore_index=-100):
        super(MultipCrossEntropyLoss, self).__init__()

        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, input, target, sample_weight=None):
        logsoftmax = nn.LogSoftmax(dim=1).to(input.device)

        if self.ignore_index >= 0:
            notice_index = [i for i in range(target.shape[-1]) if i != self.ignore_index]
            output = torch.sum(-target[:, notice_index] * logsoftmax(input[:, notice_index]), dim=1)
            valid = target[:, self.ignore_index] != 1
            return _reduce_sample_loss(output, self.reduction, valid, sample_weight)
        else:
            output = torch.sum(-target * logsoftmax(input), dim=1)
            return _reduce_sample_loss(output, self.reduction, sample_weight=sample_weight)


@CRITERIONS.register('MCE_EQL')
class MultipCrossEntropyEqualizedLoss(nn.Module):

    def __init__(self, gamma=0.95, lambda_=3e-3, reduction='mean', ignore_index=-100,
                 anno_path='external/rulstm/RULSTM/data/ek55/'):
        super(MultipCrossEntropyEqualizedLoss, self).__init__()

        # get label distribution
        segment_list = pd.read_csv(osp.join(anno_path, 'training.csv'),
                                   names=['id', 'video', 'start_f', 'end_f', 'verb', 'noun', 'action'],
                                   skipinitialspace=True)
        freq_info = np.zeros((max(segment_list['action']) + 1,))
        assert ignore_index == 0
        for segment in segment_list.iterrows():
            freq_info[segment[1]['action']] += 1.
        freq_info = freq_info / freq_info.sum()
        self.freq_info = torch.FloatTensor(freq_info)

        self.gamma = gamma
        self.lambda_ = lambda_
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, input, target, sample_weight=None):
        logsoftmax = nn.LogSoftmax(dim=1).to(input.device)


        bg_target = target[:, self.ignore_index]
        notice_index = [i for i in range(target.shape[-1]) if i != self.ignore_index]
        input = input[:, notice_index]
        target = target[:, notice_index]

        weight = input.new_zeros(len(notice_index))
        weight[self.freq_info < self.lambda_] = 1.
        weight = weight.view(1, -1).repeat(input.shape[0], 1)
        
        eql_w = 1 - (torch.rand_like(target) < self.gamma) * weight * (1 - target)
        input = torch.log(eql_w + 1e-8) + input

        output = torch.sum(-target * logsoftmax(input), dim=1)
        valid = bg_target != 1
        return _reduce_sample_loss(output, self.reduction, valid, sample_weight)


@CRITERIONS.register('BCE')
class BinaryCrossEntropyWithLogitsLoss(nn.Module):

    def __init__(self, reduction='mean', ignore_index=-100):
        super(BinaryCrossEntropyWithLogitsLoss, self).__init__()
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, input, target, sample_weight=None):
        # Optionally ignore one class and samples tagged as that ignore class.
        if isinstance(self.ignore_index, int) and self.ignore_index >= 0 and self.ignore_index < target.shape[-1]:
            notice_index = [i for i in range(target.shape[-1]) if i != self.ignore_index]
            valid = target[:, self.ignore_index] != 1
            input = input[:, notice_index]
            target = target[:, notice_index]
        else:
            valid = torch.ones(input.shape[0], dtype=torch.bool, device=input.device)

        output = F.binary_cross_entropy_with_logits(input, target, reduction='none')
        output = output.mean(dim=1)
        return _reduce_sample_loss(output, self.reduction, valid, sample_weight)


@CRITERIONS.register('FocalBCE')
class FocalBinaryCrossEntropyLoss(nn.Module):
    """Focal loss for multi-label classification (binary per class).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: focusing parameter (default 2.0). Higher values down-weight easy examples more.
        alpha: balancing factor (default 0.25). Set to -1 to disable.
        reduction: 'mean' | 'sum' | 'none'.
        ignore_index: class index to ignore.
    """

    def __init__(
            self,
            gamma=2.0,
            alpha=0.25,
            class_weights=None,
            normalize_class_weights=True,
            reduction='mean',
            ignore_index=-100):
        super(FocalBinaryCrossEntropyLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.normalize_class_weights = normalize_class_weights
        self.reduction = reduction
        self.ignore_index = ignore_index
        if class_weights is None:
            self.register_buffer('class_weights', None)
        else:
            weights = torch.as_tensor(class_weights, dtype=torch.float32)
            self.register_buffer('class_weights', weights)

    def forward(self, input, target, sample_weight=None):
        if isinstance(self.ignore_index, int) and self.ignore_index >= 0 and self.ignore_index < target.shape[-1]:
            notice_index = [i for i in range(target.shape[-1]) if i != self.ignore_index]
            valid = target[:, self.ignore_index] != 1
            input = input[:, notice_index]
            target = target[:, notice_index]
            class_weights = self.class_weights[notice_index] if self.class_weights is not None else None
        else:
            valid = torch.ones(input.shape[0], dtype=torch.bool, device=input.device)
            class_weights = self.class_weights

        bce_loss = F.binary_cross_entropy_with_logits(input, target, reduction='none')
        p = torch.sigmoid(input)
        p_t = p * target + (1 - p) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma

        if self.alpha >= 0:
            alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * bce_loss
        if class_weights is not None:
            if class_weights.numel() != loss.shape[1]:
                raise ValueError(
                    f'class_weights length ({class_weights.numel()}) must match '
                    f'number of active classes ({loss.shape[1]})'
                )
            weights = class_weights.to(device=loss.device, dtype=loss.dtype).view(1, -1)
            loss = loss * weights
            if self.normalize_class_weights:
                loss = loss / weights.mean().clamp(min=1e-8)

        output = loss.mean(dim=1)
        return _reduce_sample_loss(output, self.reduction, valid, sample_weight)


@CRITERIONS.register('ASL')
class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for multi-label classification.

    Reference: "Asymmetric Loss For Multi-Label Classification" (Ben-Baruch et al., ICCV 2021)

    Uses separate focusing parameters for positive (gamma_pos) and negative (gamma_neg)
    samples, with probability shifting (clip) to further down-weight easy negatives.

    Args:
        gamma_pos: focusing parameter for positive samples (default 0).
        gamma_neg: focusing parameter for negative samples (default 4).
        clip: probability margin for hard thresholding negatives (default 0.05).
        reduction: 'mean' | 'sum' | 'none'.
        ignore_index: class index to ignore.
    """

    def __init__(self, gamma_pos=0, gamma_neg=4, clip=0.05, reduction='mean', ignore_index=-100):
        super(AsymmetricLoss, self).__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.reduction = reduction
        self.ignore_index = ignore_index

    def forward(self, input, target, sample_weight=None):
        if isinstance(self.ignore_index, int) and self.ignore_index >= 0 and self.ignore_index < target.shape[-1]:
            notice_index = [i for i in range(target.shape[-1]) if i != self.ignore_index]
            valid = target[:, self.ignore_index] != 1
            input = input[:, notice_index]
            target = target[:, notice_index]
        else:
            valid = torch.ones(input.shape[0], dtype=torch.bool, device=input.device)

        p = torch.sigmoid(input)

        # Asymmetric probability shifting for negatives
        p_neg = p
        if self.clip > 0:
            p_neg = (p + self.clip).clamp(max=1.0)

        # Cross-entropy components
        los_pos = target * torch.log(p.clamp(min=1e-8))
        los_neg = (1 - target) * torch.log((1 - p_neg).clamp(min=1e-8))

        # Asymmetric focusing
        if self.gamma_pos > 0:
            los_pos = los_pos * ((1 - p) ** self.gamma_pos)
        if self.gamma_neg > 0:
            los_neg = los_neg * (p_neg ** self.gamma_neg)

        output = -(los_pos + los_neg).mean(dim=1)
        return _reduce_sample_loss(output, self.reduction, valid, sample_weight)


def build_criterion(cfg, device=None):
    criterion = {}
    for name, params in cfg.MODEL.CRITERIONS:
        if name in CRITERIONS:
            #params['cfg'] = cfg
            if 'ignore_index' not in params:
                params['ignore_index'] = cfg.DATA.IGNORE_INDEX
            criterion[name] = CRITERIONS[name](**params).to(device)
        else:
            raise RuntimeError('Unknown criterion: {}'.format(name))
    return criterion
