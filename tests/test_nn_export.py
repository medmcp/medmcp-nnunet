"""On-device export (resampling + running argmax) against upstream's CPU export.

Runs the torch path on the CPU; on a GPU it is the same arithmetic.
"""
# pyright: basic

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from nnunetv2.inference.export_prediction import (
    convert_predicted_logits_to_segmentation_with_correct_shape,
)
from nnunetv2.utilities.label_handling.label_handling import LabelManager
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager

from medmcp_nnunet.tools._nn import export

LABELS = {"background": 0, "a": 1, "b": 2, "c": 3}


def predictor(spacing: list[float], fn: str, kwargs: dict[str, Any]) -> Any:
    """Just what export reads from a predictor."""
    cm = ConfigurationManager(
        {
            "architecture": {},
            "spacing": spacing,
            "resampling_fn_probabilities": fn,
            "resampling_fn_probabilities_kwargs": kwargs,
        }
    )
    pm = SimpleNamespace(transpose_forward=[0, 1, 2], transpose_backward=[0, 1, 2])
    lm = LabelManager(LABELS, None)
    return SimpleNamespace(
        configuration_manager=cm, plans_manager=pm, label_manager=lm, device=torch.device("cpu")
    )


LINEAR = {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None}


def smooth_logits(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    """Spatially smooth random logits (like a network's), fp16 as the predictor returns."""
    g = torch.Generator().manual_seed(seed)
    coarse = torch.randn((len(LABELS), *(max(2, s // 4) for s in shape)), generator=g)
    up = torch.nn.functional.interpolate(coarse[None], shape, mode="trilinear")[0]
    return (up * 4).half()


@pytest.mark.parametrize(
    ("net_spacing", "orig_spacing", "net_shape", "orig_shape"),
    [
        ([1.0, 1.0, 1.0], [3.0, 0.6, 0.6], (30, 40, 36), (10, 67, 60)),  # separate z
        ([1.0, 1.0, 1.0], [0.7, 0.8, 0.9], (28, 30, 32), (40, 38, 36)),  # trilinear
        ([3.0, 0.8, 0.8], [3.0, 0.5, 0.5], (12, 30, 30), (12, 48, 48)),  # aniso source
    ],
)
def test_resampled_labels_match_upstream(
    net_spacing: list[float],
    orig_spacing: list[float],
    net_shape: tuple[int, ...],
    orig_shape: tuple[int, ...],
) -> None:
    """Same labels as upstream except at near-ties (fp32 vs float64 interpolation)."""
    pred = predictor(net_spacing, "resample_data_or_seg_to_shape", LINEAR)
    assert export.gpu_export_unsupported(pred, False) is None
    logits = smooth_logits(net_shape)
    props = {"spacing": orig_spacing, "shape_after_cropping_and_before_resampling": orig_shape}
    ours = export._segment_on_device(pred, logits, props)
    ref = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits,
        pred.plans_manager,
        pred.configuration_manager,
        pred.label_manager,
        {
            **props,
            "shape_before_cropping": orig_shape,
            "bbox_used_for_cropping": [[0, s] for s in orig_shape],
        },
    )
    assert isinstance(ref, np.ndarray) and ours.shape == ref.shape
    assert (ours == ref).mean() > 0.999


def test_no_resampling_is_exact_argmax() -> None:
    """Same grid: exactly numpy's argmax, ties included."""
    pred = predictor([1.0, 1.0, 1.0], "resample_data_or_seg_to_shape", LINEAR)
    logits = smooth_logits((8, 9, 10))
    logits[1, :2] = logits[2, :2] = logits[:, :2].max(0).values + 1  # exact ties
    props = {"spacing": [1.0, 1.0, 1.0], "shape_after_cropping_and_before_resampling": (8, 9, 10)}
    ours = export._segment_on_device(pred, logits, props)
    np.testing.assert_array_equal(ours, logits.float().numpy().argmax(0))


@pytest.mark.parametrize(
    ("fn", "kwargs", "save_probabilities", "supported"),
    [
        ("resample_data_or_seg_to_shape", LINEAR, False, True),
        ("resample_data_or_seg_to_shape", {**LINEAR, "order": 3}, False, False),
        ("resample_data_or_seg_to_shape", {"is_seg": False}, False, False),  # default order 3
        ("resample_torch_fornnunet", {"is_seg": False}, False, True),
        ("resample_data_or_seg_to_shape", LINEAR, True, False),
    ],
)
def test_gpu_export_support(
    fn: str, kwargs: dict[str, Any], save_probabilities: bool, supported: bool
) -> None:
    """Only linear resampling without probabilities runs on the device."""
    pred = predictor([1.0, 1.0, 1.0], fn, kwargs)
    assert (export.gpu_export_unsupported(pred, save_probabilities) is None) == supported
