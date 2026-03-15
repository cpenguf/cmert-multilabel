# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from multiprocessing import Pool
from collections import OrderedDict

import numpy as np
from sklearn.metrics import average_precision_score


def calibrated_average_precision_score(y_true, y_score):
    """Compute calibrated average precision (cAP), which is particularly
    proposed for the TVSeries dataset.
    """
    y_true_sorted = y_true[np.argsort(-y_score)]
    tp = y_true_sorted.astype(float)
    fp = np.abs(y_true_sorted.astype(float) - 1)
    tps = np.cumsum(tp)
    fps = np.cumsum(fp)
    ratio = np.sum(tp == 0) / np.sum(tp)
    cprec = tps / (tps + fps / (ratio + np.finfo(float).eps) + np.finfo(float).eps)
    cap = np.sum(cprec[tp == 1]) / np.sum(tp)
    return cap


def perframe_average_precision(ground_truth,
                               prediction,
                               class_names,
                               ignore_index,
                               metrics,
                               postprocessing):
    """Compute (frame-level) average precision between ground truth and
    predictions data frames.
    """
    result = OrderedDict()
    ground_truth = np.array(ground_truth)
    prediction = np.array(prediction)

    # Postprocessing
    if postprocessing is not None:
        ground_truth, prediction = postprocessing(ground_truth, prediction)

    # Build metrics
    if metrics == 'AP':
        compute_score = average_precision_score
    elif metrics == 'cAP':
        compute_score = calibrated_average_precision_score
    else:
        raise RuntimeError('Unknown metrics: {}'.format(metrics))

    # Ignore backgroud class
    ignore_index = set([0, ignore_index])

    # Compute average precision
    result['per_class_AP'] = OrderedDict()
    for idx, class_name in enumerate(class_names):
        if idx not in ignore_index:
            if np.any(ground_truth[:, idx]):
                result['per_class_AP'][class_name] = compute_score(
                    ground_truth[:, idx], prediction[:, idx])
    result['mean_AP'] = np.mean(list(result['per_class_AP'].values()))

    return result


def get_stage_pred_scores(gt_targets, pred_scores, perc_s, perc_e):
    starts = []
    ends = []
    stage_gt_targets = []
    stage_pred_scores = []
    for i in range(len(gt_targets)):
        if gt_targets[i] == 0:
            stage_gt_targets.append(gt_targets[i])
            stage_pred_scores.append(pred_scores[i])
        else:
            if i == 0 or gt_targets[i - 1] == 0:
                starts.append(i)
            if i == len(gt_targets) - 1 or gt_targets[i + 1] == 0:
                ends.append(i)
    if len(starts) != len(ends):
        raise ValueError('starts and ends cannot pair!')

    action_lens = [ends[i] - starts[i] for i in range(len(starts))]
    stage_starts = [starts[i] + int(action_lens[i] * perc_s) for i in range(len(starts))]
    stage_ends = [max(stage_starts[i] + 1, starts[i] + int(action_lens[i] * perc_e)) for i in range(len(starts))]
    for i in range(len(starts)):
        stage_gt_targets.extend(gt_targets[stage_starts[i]: stage_ends[i]])
        stage_pred_scores.extend(pred_scores[stage_starts[i]: stage_ends[i]])
    return np.array(stage_gt_targets), np.array(stage_pred_scores)


def perstage_average_precision(ground_truth,
                               prediction,
                               class_names,
                               ignore_index,
                               metrics,
                               postprocessing):
    result = OrderedDict()
    ground_truth = np.array(ground_truth)
    prediction = np.array(prediction)

    # Postprocessing
    if postprocessing is not None:
        ground_truth, prediction = postprocessing(ground_truth, prediction)

    # Build metrics
    if metrics == 'AP':
        compute_score = average_precision_score
    elif metrics == 'cAP':
        compute_score = calibrated_average_precision_score
    else:
        raise RuntimeError('Unknown metrics: {}'.format(metrics))

    # Ignore backgroud class
    ignore_index = set([0, ignore_index])

    # Compute average precision
    for perc_s in range(10):
        perc_e = perc_s + 1
        stage_name = '{:2}%_{:3}%'.format(perc_s * 10, perc_e * 10)
        result[stage_name] = OrderedDict({'per_class_AP': OrderedDict()})
        for idx, class_name in enumerate(class_names):
            if idx not in ignore_index:
                stage_gt_targets, stage_pred_scores = get_stage_pred_scores(
                    (ground_truth[:, idx] == 1).astype(int),
                    prediction[:, idx],
                    perc_s / 10,
                    perc_e / 10,
                )
                result[stage_name]['per_class_AP'][class_name] = \
                    compute_score(stage_gt_targets, stage_pred_scores)
        result[stage_name]['mean_AP'] = \
            np.mean(list(result[stage_name]['per_class_AP'].values()))

    return result


def _safe_div(numerator, denominator):
    return float(numerator) / float(denominator) if denominator > 0 else 0.0


def _normalize_ignore_indices(ignore_index, num_classes):
    ignore_set = set()
    if isinstance(ignore_index, (list, tuple, set, np.ndarray)):
        for idx in ignore_index:
            if isinstance(idx, (int, np.integer)) and 0 <= int(idx) < num_classes:
                ignore_set.add(int(idx))
    elif isinstance(ignore_index, (int, np.integer)) and 0 <= int(ignore_index) < num_classes:
        ignore_set.add(int(ignore_index))
    return ignore_set


def multilabel_perframe_metrics(ground_truth,
                                prediction,
                                class_names,
                                ignore_index,
                                threshold=0.5,
                                include_background=False,
                                postprocessing=None):
    """Compute strict multi-label per-frame metrics.

    Metrics include subset accuracy (exact-set match), hamming accuracy,
    and micro/macro precision-recall-F1.
    """
    result = OrderedDict()
    ground_truth = np.array(ground_truth)
    prediction = np.array(prediction)

    if postprocessing is not None:
        ground_truth, prediction = postprocessing(ground_truth, prediction)

    if ground_truth.shape != prediction.shape:
        raise ValueError('Shape mismatch between ground truth and prediction: '
                         f'{ground_truth.shape} vs {prediction.shape}')
    if ground_truth.ndim != 2:
        raise ValueError(f'Expected [N, C] arrays, got shape {ground_truth.shape}')

    num_classes = ground_truth.shape[1]
    ignore_set = _normalize_ignore_indices(ignore_index, num_classes)

    # For compatibility with existing datasets, drop samples marked by ignore class.
    if isinstance(ignore_index, (int, np.integer)) and 0 <= int(ignore_index) < num_classes:
        valid_mask = ground_truth[:, int(ignore_index)] != 1
    else:
        valid_mask = np.ones(ground_truth.shape[0], dtype=bool)

    ground_truth = ground_truth[valid_mask]
    prediction = prediction[valid_mask]
    if ground_truth.shape[0] == 0:
        result['num_frames'] = 0
        result['subset_accuracy'] = 0.0
        result['hamming_accuracy'] = 0.0
        result['micro_precision'] = 0.0
        result['micro_recall'] = 0.0
        result['micro_f1'] = 0.0
        result['macro_f1'] = 0.0
        result['per_class'] = OrderedDict()
        return result

    if not include_background and num_classes > 0:
        ignore_set.add(0)

    kept_indices = [i for i in range(num_classes) if i not in ignore_set]
    if len(kept_indices) == 0:
        raise ValueError('No classes left after applying ignore/background filtering.')

    gt = (ground_truth[:, kept_indices] >= 0.5).astype(np.int32)
    pred = (prediction[:, kept_indices] >= threshold).astype(np.int32)

    tp = ((pred == 1) & (gt == 1)).sum(axis=0)
    fp = ((pred == 1) & (gt == 0)).sum(axis=0)
    fn = ((pred == 0) & (gt == 1)).sum(axis=0)
    tn = ((pred == 0) & (gt == 0)).sum(axis=0)

    per_class = OrderedDict()
    class_f1 = []
    for local_idx, cls_idx in enumerate(kept_indices):
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else f'class_{cls_idx}'
        precision = _safe_div(tp[local_idx], tp[local_idx] + fp[local_idx])
        recall = _safe_div(tp[local_idx], tp[local_idx] + fn[local_idx])
        f1 = _safe_div(2 * tp[local_idx], 2 * tp[local_idx] + fp[local_idx] + fn[local_idx])
        class_f1.append(f1)
        per_class[cls_name] = OrderedDict({
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': int(tp[local_idx]),
            'fp': int(fp[local_idx]),
            'fn': int(fn[local_idx]),
            'tn': int(tn[local_idx]),
            'support': int(gt[:, local_idx].sum()),
        })

    tp_sum, fp_sum, fn_sum = tp.sum(), fp.sum(), fn.sum()
    result['num_frames'] = int(gt.shape[0])
    result['subset_accuracy'] = float((pred == gt).all(axis=1).mean())
    result['hamming_accuracy'] = float((pred == gt).mean())
    result['micro_precision'] = _safe_div(tp_sum, tp_sum + fp_sum)
    result['micro_recall'] = _safe_div(tp_sum, tp_sum + fn_sum)
    result['micro_f1'] = _safe_div(2 * tp_sum, 2 * tp_sum + fp_sum + fn_sum)
    result['macro_f1'] = float(np.mean(class_f1)) if len(class_f1) > 0 else 0.0
    result['per_class'] = per_class
    return result


def _extract_segments(binary_sequence):
    segments = []
    in_segment = False
    start = 0
    for i, v in enumerate(binary_sequence):
        if v and not in_segment:
            in_segment = True
            start = i
        elif not v and in_segment:
            in_segment = False
            segments.append((start, i))
    if in_segment:
        segments.append((start, len(binary_sequence)))
    return segments


def _segment_iou(seg_a, seg_b):
    inter = max(0, min(seg_a[1], seg_b[1]) - max(seg_a[0], seg_b[0]))
    union = max(seg_a[1], seg_b[1]) - min(seg_a[0], seg_b[0])
    return _safe_div(inter, union)


def multilabel_segment_metrics(ground_truth,
                               prediction,
                               class_names,
                               ignore_index,
                               threshold=0.5,
                               iou_threshold=0.5,
                               include_background=False,
                               postprocessing=None):
    """Compute multi-label segment-style F1 by matching predicted/GT segments per class."""
    result = OrderedDict()
    ground_truth = np.array(ground_truth)
    prediction = np.array(prediction)

    if postprocessing is not None:
        ground_truth, prediction = postprocessing(ground_truth, prediction)

    if ground_truth.shape != prediction.shape:
        raise ValueError('Shape mismatch between ground truth and prediction: '
                         f'{ground_truth.shape} vs {prediction.shape}')
    if ground_truth.ndim != 2:
        raise ValueError(f'Expected [N, C] arrays, got shape {ground_truth.shape}')

    num_classes = ground_truth.shape[1]
    ignore_set = _normalize_ignore_indices(ignore_index, num_classes)

    if isinstance(ignore_index, (int, np.integer)) and 0 <= int(ignore_index) < num_classes:
        valid_mask = ground_truth[:, int(ignore_index)] != 1
    else:
        valid_mask = np.ones(ground_truth.shape[0], dtype=bool)
    ground_truth = ground_truth[valid_mask]
    prediction = prediction[valid_mask]

    if ground_truth.shape[0] == 0:
        result['num_frames'] = 0
        result['micro_precision'] = 0.0
        result['micro_recall'] = 0.0
        result['micro_f1'] = 0.0
        result['macro_f1'] = 0.0
        result['per_class'] = OrderedDict()
        return result

    if not include_background and num_classes > 0:
        ignore_set.add(0)
    kept_indices = [i for i in range(num_classes) if i not in ignore_set]
    if len(kept_indices) == 0:
        raise ValueError('No classes left after applying ignore/background filtering.')

    gt = (ground_truth[:, kept_indices] >= 0.5).astype(np.int32)
    pred = (prediction[:, kept_indices] >= threshold).astype(np.int32)

    per_class = OrderedDict()
    total_tp, total_fp, total_fn = 0, 0, 0
    class_f1 = []

    for local_idx, cls_idx in enumerate(kept_indices):
        cls_name = class_names[cls_idx] if cls_idx < len(class_names) else f'class_{cls_idx}'
        gt_segments = _extract_segments(gt[:, local_idx])
        pred_segments = _extract_segments(pred[:, local_idx])

        matched_gt = set()
        tp = 0
        for pseg in pred_segments:
            best_iou = 0.0
            best_j = -1
            for j, gseg in enumerate(gt_segments):
                if j in matched_gt:
                    continue
                iou = _segment_iou(pseg, gseg)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= iou_threshold and best_j >= 0:
                tp += 1
                matched_gt.add(best_j)

        fp = len(pred_segments) - tp
        fn = len(gt_segments) - tp
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
        class_f1.append(f1)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        per_class[cls_name] = OrderedDict({
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'num_gt_segments': int(len(gt_segments)),
            'num_pred_segments': int(len(pred_segments)),
        })

    result['num_frames'] = int(gt.shape[0])
    result['micro_precision'] = _safe_div(total_tp, total_tp + total_fp)
    result['micro_recall'] = _safe_div(total_tp, total_tp + total_fn)
    result['micro_f1'] = _safe_div(2 * total_tp, 2 * total_tp + total_fp + total_fn)
    result['macro_f1'] = float(np.mean(class_f1)) if len(class_f1) > 0 else 0.0
    result['per_class'] = per_class
    return result
