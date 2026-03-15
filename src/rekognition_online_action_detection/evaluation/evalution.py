# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from .postprocessing import postprocessing as default_pp
from .metrics import perframe_average_precision
from .metrics import perstage_average_precision
from .metrics import multilabel_perframe_metrics
from .metrics import multilabel_segment_metrics

from rekognition_online_action_detection.utils.registry import Registry

compute_result = Registry()


@compute_result.register('perframe')
def eval_perframe(cfg, ground_truth, prediction, **kwargs):
    class_names = kwargs.get('class_names', cfg.DATA.CLASS_NAMES)
    ignore_index = kwargs.get('ignore_index', cfg.DATA.IGNORE_INDEX)
    metrics = kwargs.get('metrics', cfg.DATA.METRICS)
    postprocessing = kwargs.get('postprocessing', default_pp(cfg.DATA.DATA_NAME))
    return perframe_average_precision(
        ground_truth=ground_truth,
        prediction=prediction,
        class_names=class_names,
        ignore_index=ignore_index,
        metrics=metrics,
        postprocessing=postprocessing,
    )


@compute_result.register('perstage')
def eval_perstage(cfg, ground_truth, prediction, **kwargs):
    class_names = kwargs.get('class_names', cfg.DATA.CLASS_NAMES)
    ignore_index = kwargs.get('ignore_index', cfg.DATA.IGNORE_INDEX)
    metrics = kwargs.get('metrics', cfg.DATA.METRICS)
    postprocessing = kwargs.get('postprocessing', default_pp(cfg.DATA.DATA_NAME))
    return perstage_average_precision(
        ground_truth=ground_truth,
        prediction=prediction,
        class_names=class_names,
        ignore_index=ignore_index,
        metrics=metrics,
        postprocessing=postprocessing,
    )


@compute_result.register('multilabel_perframe')
def eval_multilabel_perframe(cfg, ground_truth, prediction, **kwargs):
    class_names = kwargs.get('class_names', cfg.DATA.CLASS_NAMES)
    ignore_index = kwargs.get('ignore_index', cfg.DATA.IGNORE_INDEX)
    threshold = kwargs.get('threshold', cfg.MODEL.MULTI_LABEL_THRESHOLD)
    include_background = kwargs.get('include_background', cfg.MODEL.MULTI_LABEL_INCLUDE_BG)
    postprocessing = kwargs.get('postprocessing', default_pp(cfg.DATA.DATA_NAME))
    return multilabel_perframe_metrics(
        ground_truth=ground_truth,
        prediction=prediction,
        class_names=class_names,
        ignore_index=ignore_index,
        threshold=threshold,
        include_background=include_background,
        postprocessing=postprocessing,
    )


@compute_result.register('multilabel_segment')
def eval_multilabel_segment(cfg, ground_truth, prediction, **kwargs):
    class_names = kwargs.get('class_names', cfg.DATA.CLASS_NAMES)
    ignore_index = kwargs.get('ignore_index', cfg.DATA.IGNORE_INDEX)
    threshold = kwargs.get('threshold', cfg.MODEL.MULTI_LABEL_THRESHOLD)
    iou_threshold = kwargs.get('iou_threshold', cfg.MODEL.MULTI_LABEL_SEGMENT_IOU)
    include_background = kwargs.get('include_background', cfg.MODEL.MULTI_LABEL_INCLUDE_BG)
    postprocessing = kwargs.get('postprocessing', default_pp(cfg.DATA.DATA_NAME))
    return multilabel_segment_metrics(
        ground_truth=ground_truth,
        prediction=prediction,
        class_names=class_names,
        ignore_index=ignore_index,
        threshold=threshold,
        iou_threshold=iou_threshold,
        include_background=include_background,
        postprocessing=postprocessing,
    )
