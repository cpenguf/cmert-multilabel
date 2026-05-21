# version 1, context sample rate is same as long term. now chage it to short-term sample rate
'''
Divide future into short-horizon(anticipation) and long-horizon(future)
--config_file configs/THUMOS/cmert_long256_work4_kinetics_1x.yaml
--test 1 --config_file configs/THUMOS/cmert_long256_work4_kinetics_1x.yaml MODEL.CHECKPOINT checkpoints/THUMOS/cmert_long256_work4_kinetics_1x/epoch-9.pth MODEL.LSTR.INFERENCE_MODE batch
'''
import sys

sys.path.append('./src')
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
from tqdm import tqdm
import torch.utils.data as data
import os.path as osp
from bisect import bisect_right
import pandas as pd
import numpy as np
import pickle as pkl
from collections import OrderedDict
import math
import copy
import os.path as osp
import argparse
import json

from rekognition_online_action_detection.utils.env import setup_environment
from rekognition_online_action_detection.utils.checkpointer import setup_checkpointer
from rekognition_online_action_detection.utils.logger import setup_logger
from rekognition_online_action_detection.utils.ema import build_ema
from rekognition_online_action_detection.utils.parser import load_cfg
from rekognition_online_action_detection.optimizers import build_optimizer
from rekognition_online_action_detection.optimizers import build_scheduler
from rekognition_online_action_detection.evaluation.postprocessing import postprocessing as default_pp
from rekognition_online_action_detection.criterions import build_criterion
from sklearn.metrics import average_precision_score
from rekognition_online_action_detection.utils.registry import Registry

from rekognition_online_action_detection.datasets import build_data_loader, build_dataset
# for models
from rekognition_online_action_detection.models import transformer as tr
from rekognition_online_action_detection.models import build_model
from rekognition_online_action_detection.evaluation import compute_result_new, compute_result


def score_to_prob(score, multi_label=False, dim=-1):
    if multi_label:
        return score.sigmoid()
    return score.softmax(dim=dim)


def summarize_multilabel_metrics(cfg, gt_targets, pred_scores):
    frame_res = compute_result['multilabel_perframe'](
        cfg,
        gt_targets,
        pred_scores,
    )
    seg_res = compute_result['multilabel_segment'](
        cfg,
        gt_targets,
        pred_scores,
    )
    frame_log = (
        '[multilabel frame] '
        f"subset_acc: {frame_res['subset_accuracy']:.3f}, "
        f"hamming_acc: {frame_res['hamming_accuracy']:.3f}, "
        f"micro_f1: {frame_res['micro_f1']:.3f}, "
        f"macro_f1: {frame_res['macro_f1']:.3f}"
    )
    seg_log = (
        '[multilabel segment] '
        f"micro_f1: {seg_res['micro_f1']:.3f}, "
        f"macro_f1: {seg_res['macro_f1']:.3f}, "
        f"iou: {cfg.MODEL.MULTI_LABEL_SEGMENT_IOU:.2f}"
    )
    return frame_res, seg_res, frame_log, seg_log


def sanitize_prediction_scores(pred_scores, logger, tag):
    scores = np.asarray(pred_scores, dtype=np.float32)
    if scores.size == 0:
        return scores
    nan_count = int(np.isnan(scores).sum())
    posinf_count = int(np.isposinf(scores).sum())
    neginf_count = int(np.isneginf(scores).sum())
    bad_count = nan_count + posinf_count + neginf_count
    if bad_count > 0:
        logger.warning(
            '[sanity] %s contains invalid values (nan=%d, +inf=%d, -inf=%d). '
            'Replacing with finite values and clipping to [0, 1].',
            tag, nan_count, posinf_count, neginf_count
        )
        scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    # These are post-probability scores (sigmoid/softmax), so clamp to valid range.
    scores = np.clip(scores, 0.0, 1.0)
    return scores


def build_boundary_sample_weights(target, cfg):
    if not cfg.SOLVER.BOUNDARY_LOSS.ENABLED:
        return None
    if target.ndim != 3:
        return None

    target = target.float()
    batch_size, num_frames, num_classes = target.shape
    if num_frames == 0:
        return None

    fps = float(cfg.DATA.FPS)
    start_window_sec = float(cfg.SOLVER.BOUNDARY_LOSS.START_WINDOW_SEC)
    start_weight = float(cfg.SOLVER.BOUNDARY_LOSS.START_WEIGHT)
    transition_weight = float(cfg.SOLVER.BOUNDARY_LOSS.TRANSITION_WEIGHT)
    radius = max(0, int(round(start_window_sec * fps)))

    fg_target = target.clone()
    ignore_index = cfg.DATA.IGNORE_INDEX
    if ignore_index is not None:
        ignore_index = int(ignore_index)
        if 0 <= ignore_index < num_classes:
            fg_target[..., ignore_index] = 0

    prev_fg = torch.zeros_like(fg_target)
    if num_frames > 1:
        prev_fg[:, 1:] = fg_target[:, :-1]
    start_mask = ((prev_fg <= 0.5) & (fg_target > 0.5)).any(dim=-1)

    transition_mask = torch.zeros(
        (batch_size, num_frames),
        dtype=torch.bool,
        device=target.device,
    )
    if num_frames > 1:
        transition_mask[:, 1:] = (target[:, 1:] != target[:, :-1]).any(dim=-1)

    if radius > 0:
        start_mask = F.max_pool1d(
            start_mask.float().unsqueeze(1),
            kernel_size=2 * radius + 1,
            stride=1,
            padding=radius,
        ).squeeze(1).bool()

    weights = torch.ones(
        (batch_size, num_frames),
        dtype=torch.float32,
        device=target.device,
    )
    if start_weight > 1.0:
        weights = torch.where(
            start_mask,
            torch.full_like(weights, start_weight),
            weights,
        )
    if transition_weight > 1.0:
        weights = torch.where(
            transition_mask,
            torch.maximum(weights, torch.full_like(weights, transition_weight)),
            weights,
        )
    return weights


def choose_validation_metric(cfg,
                             det_result,
                             ant_result,
                             fut_result,
                             frame_res,
                             seg_res,
                             losses_dict,
                             num_test_samples):
    metric_name = str(cfg.SOLVER.get('BEST_METRIC', 'auto'))
    mode = str(cfg.SOLVER.get('BEST_MODE', 'auto')).lower()
    metric_candidates = {
        'det_map': det_result['mean_AP'],
        'ant_map': ant_result['mean_AP'] if ant_result is not None else None,
        'fut_map': fut_result['mean_AP'] if fut_result is not None else None,
        'multilabel_frame_micro_f1': frame_res['micro_f1'] if frame_res is not None else None,
        'multilabel_frame_macro_f1': frame_res['macro_f1'] if frame_res is not None else None,
        'multilabel_frame_subset_accuracy': frame_res['subset_accuracy'] if frame_res is not None else None,
        'multilabel_frame_hamming_accuracy': frame_res['hamming_accuracy'] if frame_res is not None else None,
        'multilabel_segment_micro_f1': seg_res['micro_f1'] if seg_res is not None else None,
        'multilabel_segment_macro_f1': seg_res['macro_f1'] if seg_res is not None else None,
        'test_tot_loss': losses_dict['tot']['test'] / max(1, num_test_samples),
    }

    if metric_name == 'auto':
        if cfg.MODEL.MULTI_LABEL and seg_res is not None:
            metric_name = 'multilabel_segment_micro_f1'
        elif cfg.MODEL.MULTI_LABEL and frame_res is not None:
            metric_name = 'multilabel_frame_micro_f1'
        else:
            metric_name = 'det_map'

    metric_value = metric_candidates.get(metric_name, None)
    if metric_value is None:
        if cfg.MODEL.MULTI_LABEL and seg_res is not None:
            metric_name = 'multilabel_segment_micro_f1'
            metric_value = seg_res['micro_f1']
        elif cfg.MODEL.MULTI_LABEL and frame_res is not None:
            metric_name = 'multilabel_frame_micro_f1'
            metric_value = frame_res['micro_f1']
        else:
            metric_name = 'det_map'
            metric_value = det_result['mean_AP']

    if mode == 'auto':
        mode = 'min' if 'loss' in metric_name else 'max'
    if mode not in ('min', 'max'):
        mode = 'max'

    return metric_name, float(metric_value), mode


def do_perframe_det_train(cfg,
                          data_loaders,
                          model,
                          criterion,
                          optimizer,
                          scheduler,
                          ema,
                          device,
                          checkpointer,
                          logger):

    # Setup model on multiple GPUs
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    s1_w = cfg.SOLVER.get('S1_W', 0.2)
    s2_w = cfg.SOLVER.get('S2_W', 1.0)
    f_w = cfg.SOLVER.get('F_W', 0.5)
    grad_clip_max_norm = float(cfg.SOLVER.get('GRAD_CLIP_MAX_NORM', 0.0))
    loss_name = cfg.MODEL.CRITERIONS[0][0]
    multi_label = cfg.MODEL.MULTI_LABEL
    save_best_only = bool(cfg.SOLVER.get('SAVE_BEST_ONLY', False))
    save_start_epoch = int(cfg.SOLVER.get('SAVE_START_EPOCH', 8))
    best_filename = str(cfg.SOLVER.get('BEST_FILENAME', 'best.pth'))
    best_start_epoch = int(cfg.SOLVER.get('BEST_START_EPOCH', cfg.SOLVER.START_EPOCH))
    best_metric_name = None
    best_mode = None
    best_value = None
    best_epoch = None
    best_path = None

    if save_best_only and 'test' not in cfg.SOLVER.PHASES:
        logger.warning('SOLVER.SAVE_BEST_ONLY=True but no test phase is configured. Falling back to periodic checkpoint save.')
        save_best_only = False

    for epoch in range(cfg.SOLVER.START_EPOCH, cfg.SOLVER.START_EPOCH + cfg.SOLVER.NUM_EPOCHS):
        # Reset
        losses_dict = {}
        for l_name in ['tot', 'ant_cls', 'det_cls', 'fut_cls']:
            losses_dict[l_name] = {phase: 0.0 for phase in cfg.SOLVER.PHASES}
        pred_scores, ant_pred_scores, fut_pred_scores = [], [], []
        gt_targets, ant_gt_targets, fut_gt_targets  = [], [], []

        start = time.time()
        for phase in cfg.SOLVER.PHASES:
            training = phase == 'train'
            model.train(training)
            if not training:
                ema.apply_shadow()

            with torch.set_grad_enabled(training):
                pbar = tqdm(data_loaders[phase],
                            desc='{}ing epoch {}'.format(phase.capitalize(), epoch))
                for batch_idx, data in enumerate(pbar, start=1):
                    batch_size = data[0].shape[0]
                    det_target, ant_target, fut_target = data[-1]

                    scores, fut_scores = model(*[x.to(device) for x in data[:-1]])
                    det_target_device = det_target.to(device)
                    ant_target_device = ant_target.to(device)
                    fut_target_device = fut_target.to(device)
                    tot_target = det_target_device
                    if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                        tot_target = torch.cat((det_target_device, ant_target_device), dim=1)

                    tot_sample_weight = build_boundary_sample_weights(tot_target, cfg)
                    det_sample_weight = build_boundary_sample_weights(det_target_device, cfg)
                    ant_sample_weight = build_boundary_sample_weights(ant_target_device, cfg)
                    fut_sample_weight = (
                        build_boundary_sample_weights(fut_target_device, cfg)
                        if cfg.SOLVER.BOUNDARY_LOSS.APPLY_TO_FUTURE
                        else None
                    )

                    for i, detant_score in enumerate(scores):
                        if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                            det_score, ant_score = detant_score[:, :cfg.MODEL.LSTR.WORK_MEMORY_NUM_SAMPLES, :], \
                                                   detant_score[:, cfg.MODEL.LSTR.WORK_MEMORY_NUM_SAMPLES:, :]
                            det_score = det_score.reshape(-1, cfg.DATA.NUM_CLASSES)
                            ant_score = ant_score.reshape(-1, cfg.DATA.NUM_CLASSES)

                        detant_score = detant_score.reshape(-1, cfg.DATA.NUM_CLASSES)
                        if i == 0:
                            detant_loss = s1_w * criterion[loss_name](
                                detant_score,
                                tot_target.reshape(-1, cfg.DATA.NUM_CLASSES),
                                sample_weight=tot_sample_weight.reshape(-1) if tot_sample_weight is not None else None,
                            )
                            if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                                det_loss = s1_w * criterion[loss_name](
                                    det_score,
                                    det_target_device.reshape(-1, cfg.DATA.NUM_CLASSES),
                                    sample_weight=det_sample_weight.reshape(-1) if det_sample_weight is not None else None,
                                )
                                ant_loss = s1_w * criterion[loss_name](
                                    ant_score,
                                    ant_target_device.reshape(-1, cfg.DATA.NUM_CLASSES),
                                    sample_weight=ant_sample_weight.reshape(-1) if ant_sample_weight is not None else None,
                                )
                        else:
                            detant_loss += s2_w * criterion[loss_name](
                                detant_score,
                                tot_target.reshape(-1, cfg.DATA.NUM_CLASSES),
                                sample_weight=tot_sample_weight.reshape(-1) if tot_sample_weight is not None else None,
                            )
                            if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                                det_loss += s2_w * criterion[loss_name](
                                    det_score,
                                    det_target_device.reshape(-1, cfg.DATA.NUM_CLASSES),
                                    sample_weight=det_sample_weight.reshape(-1) if det_sample_weight is not None else None,
                                )
                                ant_loss += s2_w * criterion[loss_name](
                                    ant_score,
                                    ant_target_device.reshape(-1, cfg.DATA.NUM_CLASSES),
                                    sample_weight=ant_sample_weight.reshape(-1) if ant_sample_weight is not None else None,
                                )
                    fut_loss = torch.FloatTensor([0]).to(scores[0].device)[0]
                    for i, fut_score in enumerate(fut_scores):
                        fut_score = fut_score.reshape(-1, cfg.DATA.NUM_CLASSES)
                        if i == 0:
                            fut_loss = f_w * criterion[loss_name](
                                fut_score,
                                fut_target_device.reshape(-1, cfg.DATA.NUM_CLASSES),
                                sample_weight=fut_sample_weight.reshape(-1) if fut_sample_weight is not None else None,
                            )
                        else:
                            fut_loss += f_w * criterion[loss_name](
                                fut_score,
                                fut_target_device.reshape(-1, cfg.DATA.NUM_CLASSES),
                                sample_weight=fut_sample_weight.reshape(-1) if fut_sample_weight is not None else None,
                            )

                    loss = detant_loss + fut_loss
                    losses_dict['tot'][phase] += loss.item() * batch_size
                    losses_dict['fut_cls'][phase] += fut_loss.item() * batch_size
                    if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                        losses_dict['ant_cls'][phase] += ant_loss.item() * batch_size
                        losses_dict['det_cls'][phase] += det_loss.item() * batch_size

                    if training:
                        optimizer.zero_grad()
                        if loss.item() != 0:
                            loss.backward()
                            if grad_clip_max_norm > 0:
                                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_max_norm)
                            optimizer.step()
                            ema.update()
                            scheduler.step()
                    else:
                        # Prepare for evaluation
                        if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                            det_score = score_to_prob(det_score, multi_label=multi_label, dim=1).cpu().tolist()
                            det_target = det_target.reshape(-1, cfg.DATA.NUM_CLASSES).cpu().tolist()
                            pred_scores.extend(det_score)
                            gt_targets.extend(det_target)

                            ant_score = score_to_prob(ant_score, multi_label=multi_label, dim=1).cpu().tolist()
                            ant_target = ant_target.reshape(-1, cfg.DATA.NUM_CLASSES).cpu().tolist()
                            ant_pred_scores.extend(ant_score)
                            ant_gt_targets.extend(ant_target)
                        else:
                            det_score = score_to_prob(detant_score, multi_label=multi_label, dim=1).cpu().tolist()
                            det_target = tot_target.reshape(-1, cfg.DATA.NUM_CLASSES).cpu().tolist()
                            pred_scores.extend(det_score)
                            gt_targets.extend(det_target)

                        if len(fut_scores) > 0 :
                            fut_score = score_to_prob(fut_score, multi_label=multi_label, dim=1).cpu().tolist()
                            fut_target = fut_target.reshape(-1, cfg.DATA.NUM_CLASSES).cpu().tolist()
                            fut_pred_scores.extend(fut_score)
                            fut_gt_targets.extend(fut_target)
        end = time.time()

        # Output log for current epoch
        log = []
        log.append('Epoch {:2}'.format(epoch))
        train_log = '[train loss]'
        for k, v in losses_dict.items():
            train_log += ' {}: {:.3f},'.format(k, v['train'] / len(data_loaders['train'].dataset))
        log.append(train_log)

        det_result = None
        ant_result = None
        fut_result = None
        frame_res = None
        seg_res = None
        if 'test' in cfg.SOLVER.PHASES:
            pred_scores_eval = sanitize_prediction_scores(pred_scores, logger, 'det_pred_scores')
            ant_pred_scores_eval = sanitize_prediction_scores(ant_pred_scores, logger, 'ant_pred_scores')
            fut_pred_scores_eval = sanitize_prediction_scores(fut_pred_scores, logger, 'fut_pred_scores')

            # Compute result
            det_result = compute_result['perframe'](cfg, gt_targets, pred_scores_eval, )
            if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                ant_result = compute_result['perframe'](cfg, ant_gt_targets, ant_pred_scores_eval, )
            if len(fut_pred_scores_eval) > 0:
                fut_result = compute_result['perframe'](cfg, fut_gt_targets, fut_pred_scores_eval, )
            test_log = '[test loss]'
            for k, v in losses_dict.items():
                test_log += ' {}: {:.3f},'.format(k, v['test'] / len(data_loaders['test'].dataset))
            log.append(test_log)
            log.append('[mAP] det: {:.3f}， ant: {:.3f}, fut: {:.3f} '.format(det_result['mean_AP'],
                               ant_result['mean_AP'] if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0 else -1,
                                                    fut_result['mean_AP'] if len(fut_pred_scores_eval) > 0 else -1))
            if cfg.MODEL.MULTI_LABEL:
                frame_res, seg_res, frame_log, seg_log = summarize_multilabel_metrics(cfg, gt_targets, pred_scores_eval)
                log.append(frame_log)
                log.append(seg_log)

            current_metric_name, current_metric_value, current_mode = choose_validation_metric(
                cfg,
                det_result=det_result,
                ant_result=ant_result,
                fut_result=fut_result,
                frame_res=frame_res,
                seg_res=seg_res,
                losses_dict=losses_dict,
                num_test_samples=len(data_loaders['test'].dataset),
            )

            if best_value is None:
                improved = True
            elif current_mode == 'min':
                improved = current_metric_value < best_value
            else:
                improved = current_metric_value > best_value

            log.append(
                '[val] monitor: {} ({}) current: {:.5f}, best: {}'.format(
                    current_metric_name,
                    current_mode,
                    current_metric_value,
                    '{:.5f} (epoch {})'.format(best_value, best_epoch) if best_value is not None else 'None'
                )
            )

            if epoch >= best_start_epoch and improved:
                previous_best_path = best_path
                best_metric_name = current_metric_name
                best_mode = current_mode
                best_value = current_metric_value
                best_epoch = epoch
                if save_best_only:
                    best_path = checkpointer.save(
                        epoch,
                        model,
                        optimizer,
                        filename=best_filename,
                        extra_state={
                            'best_metric_name': best_metric_name,
                            'best_metric_mode': best_mode,
                            'best_metric_value': best_value,
                            'best_epoch': best_epoch,
                        },
                    )
                    if previous_best_path is not None and previous_best_path != best_path and osp.isfile(previous_best_path):
                        os.remove(previous_best_path)
                log.append('[checkpoint] updated best checkpoint: epoch {} ({:.5f})'.format(best_epoch, best_value))

        log.append('running time: {:.2f} sec'.format(end - start, ))
        logger.info(' | '.join(log))

        # Save periodic checkpoints only when best-only mode is disabled.
        if (not save_best_only) and epoch % cfg.SOLVER.SAVE_EVERY == 0 and epoch >= save_start_epoch:
            checkpointer.save(epoch, model, optimizer)

        if not training:
            ema.restore()

        # Shuffle dataset for next epoch
        data_loaders['train'].dataset.shuffle()

    if save_best_only:
        if best_epoch is None:
            logger.warning('Best-checkpoint mode was enabled but no validation improvement was recorded.')
        else:
            logger.info(
                'Best checkpoint summary: epoch=%s, metric=%s, mode=%s, value=%.5f, path=%s',
                best_epoch,
                best_metric_name,
                best_mode,
                best_value,
                best_path,
            )


def main(cfg):
    device = setup_environment(cfg)
    checkpointer = setup_checkpointer(cfg, phase='train')
    logger = setup_logger(cfg, phase='train')

    # Build data loaders
    data_loaders = {
        phase: build_data_loader(cfg, phase)
        for phase in cfg.SOLVER.PHASES
    }

    # Build model
    model = build_model(cfg, device)
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    logger.info('Number of parameters: {}. Model Size: {:.2f} MB'.format(sum(p.numel() for p in model.parameters()),
                                                                         param_size / 1024 ** 2))

    # Build criterion
    criterion = build_criterion(cfg, device)

    # Build optimizer
    optimizer = build_optimizer(cfg, model)

    # Build ema
    ema = build_ema(model, 0.999)

    # Load pretrained model and optimizer
    checkpointer.load(model, optimizer)

    # Build scheduler
    scheduler = build_scheduler(
        cfg, optimizer, len(data_loaders['train']))

    if cfg.SOLVER.get('SAVE_BEST_ONLY', False):
        logger.info(
            'Best-checkpoint mode enabled: monitor=%s, mode=%s, start_epoch=%s, filename=%s',
            cfg.SOLVER.get('BEST_METRIC', 'auto'),
            cfg.SOLVER.get('BEST_MODE', 'auto'),
            cfg.SOLVER.get('BEST_START_EPOCH', cfg.SOLVER.START_EPOCH),
            cfg.SOLVER.get('BEST_FILENAME', 'best.pth'),
        )
    if cfg.SOLVER.BOUNDARY_LOSS.ENABLED:
        logger.info(
            'Boundary-weighted loss enabled: start_window=%.3fs, start_weight=%.3f, '
            'transition_weight=%.3f, apply_to_future=%s',
            float(cfg.SOLVER.BOUNDARY_LOSS.START_WINDOW_SEC),
            float(cfg.SOLVER.BOUNDARY_LOSS.START_WEIGHT),
            float(cfg.SOLVER.BOUNDARY_LOSS.TRANSITION_WEIGHT),
            bool(cfg.SOLVER.BOUNDARY_LOSS.APPLY_TO_FUTURE),
        )

    do_perframe_det_train(
        cfg,
        data_loaders,
        model,
        criterion,
        optimizer,
        scheduler,
        ema,
        device,
        checkpointer,
        logger,
    )


######################################################

def do_perframe_det(cfg, model, device, logger):
    # Setup model to test mode
    model.eval()
    data_loader = torch.utils.data.DataLoader(
        dataset=build_dataset(cfg, phase='test', tag='StreamInference'),
        batch_size=cfg.DATA_LOADER.BATCH_SIZE,
        num_workers=cfg.DATA_LOADER.NUM_WORKERS,
        pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
    )

    # Collect detection scores and targets
    pred_scores = {}
    gt_targets = {}
    ant_scores = {}

    with torch.no_grad():
        pbar = tqdm(data_loader, desc='BatchInference')
        for batch_idx, data in enumerate(pbar, start=1):
            target, _, _ = data[-4]
            score = model(*[x.to(device) for x in data[:-4]])
            score = score_to_prob(score[0][-1], multi_label=cfg.MODEL.MULTI_LABEL, dim=-1).cpu().numpy()

            for bs, (session, query_indices, num_frames) in enumerate(zip(*data[-3:])):
                if session not in pred_scores:
                    if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                        ant_scores[session] = np.zeros((num_frames, cfg.DATA.NUM_CLASSES, cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES))
                    pred_scores[session] = np.zeros((num_frames, cfg.DATA.NUM_CLASSES))
                    gt_targets[session] = np.zeros((num_frames, cfg.DATA.NUM_CLASSES))

                if query_indices[0] in torch.arange(0, cfg.MODEL.LSTR.WORK_MEMORY_SAMPLE_RATE):
                    if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                        for t_a in range(0, cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES):
                            full_indices = torch.cat((query_indices, torch.arange(
                                query_indices[-1] + cfg.MODEL.LSTR.WORK_MEMORY_SAMPLE_RATE,
                                query_indices[-1] + t_a + 1 + cfg.MODEL.LSTR.WORK_MEMORY_SAMPLE_RATE)), dim=0)
                            ant_scores[session][full_indices, :, t_a] = score[bs][:full_indices.shape[0]]

                    pred_scores[session][query_indices] = score[bs][:query_indices.shape[0]]
                    gt_targets[session][query_indices] = target[bs]
                else:
                    if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
                        for t_a in range(0, cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES):
                            if query_indices[-1] + t_a + 1 < num_frames:
                                ant_scores[session][query_indices[-1] + t_a + 1, :, t_a] = score[bs][
                                    t_a - cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES]

                    pred_scores[session][query_indices[-1]] = score[bs][-1 - cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES]
                    gt_targets[session][query_indices[-1]] = target[bs][-1]

        if cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES > 0:
            maps_list = []
            for t_a in range(0, cfg.MODEL.LSTR.ANTICIPATION_NUM_SAMPLES):
                ant_scores_ta = sanitize_prediction_scores(
                    np.concatenate(list(ant_scores.values()), axis=0)[:, :, t_a],
                    logger,
                    f'ant_scores_t{t_a + 1}'
                )
                result = compute_result['perframe'](
                    cfg,
                    np.concatenate(list(gt_targets.values()), axis=0),
                    ant_scores_ta,
                )
                logger.info('Action anticipation ({:.2f}s) perframe m{}: {:.5f}'.format(
                    (t_a + 1) / cfg.DATA.FPS * cfg.MODEL.LSTR.ANTICIPATION_SAMPLE_RATE,
                    cfg.DATA.METRICS, result['mean_AP']
                ))
                maps_list.append(result['mean_AP'])
            logger.info('Action anticipation (mean) perframe m{}: {:.5f}'.format(
                cfg.DATA.METRICS, np.mean(maps_list)
            ))
        pred_scores_eval = sanitize_prediction_scores(
            np.concatenate(list(pred_scores.values()), axis=0),
            logger,
            'det_pred_scores',
        )
        result = compute_result['perframe'](
            cfg,
            np.concatenate(list(gt_targets.values()), axis=0),
            pred_scores_eval,
        )
        logger.info('Action detection perframe m{}: {:.5f}'.format(
            cfg.DATA.METRICS, result['mean_AP']))
        if cfg.MODEL.MULTI_LABEL:
            _, _, frame_log, seg_log = summarize_multilabel_metrics(
                cfg,
                np.concatenate(list(gt_targets.values()), axis=0),
                pred_scores_eval,
            )
            logger.info(frame_log)
            logger.info(seg_log)

        # import os.path as osp
        # pkl.dump({'cfg': cfg,
        #           'scores': pred_scores,
        #           'labels': gt_targets,
        #           }, open(osp.splitext(cfg.MODEL.CHECKPOINT)[0] + '.detection.pkl', 'wb'))



def infer(cfg):
    # Setup configurations
    device = setup_environment(cfg)
    checkpointer = setup_checkpointer(cfg, phase='test')
    logger = setup_logger(cfg, phase='test')

    # Build model
    model = build_model(cfg, device)

    # Load pretrained model
    checkpointer.load(model)

    do_perframe_det(
        cfg,
        model,
        device,
        logger,
    )


if __name__ == '__main__':
    cfg = load_cfg()
    if not cfg.TEST:
        main(cfg)
    else:
        infer(cfg)
