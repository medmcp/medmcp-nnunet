"""Write one case's segmentation, resampling and taking the argmax on the GPU.

Upstream export (``nnunetv2.inference.export_prediction``) resamples every logit
channel back to the original grid on the CPU (scipy/skimage, float64) before the
argmax, which dominates inference time for many-class models on images whose
spacing differs from the model's. When the model's ``resampling_fn_probabilities``
is linear (upstream's default ``resample_data_or_seg_to_shape`` with order 1, or
``resample_torch_fornnunet``), this module does the same resampling with nnU-Net's
own torch implementation on the GPU, one channel at a time with a running argmax,
so only the output grid's running maximum and label map live on the device.

Same coordinate mapping as upstream (align_corners=False, edge clamping; nearest
along the low-resolution axis when ``order_z == 0``), computed in fp32 instead of
float64 and rounded to fp16 like upstream's result array. Labels can therefore
differ from upstream's only where two classes' resampled logits tie to within that
rounding. Everything else -- region-based models, ``save_probabilities``, cubic
resampling, CPU devices, or ``MEDMCP_NNUNET_EXPORT=cpu`` -- uses upstream export.

Excluded from pyright: nnU-Net and torch ship no type stubs.
"""

import os
import time

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
from nnunetv2.configuration import ANISO_THRESHOLD
from nnunetv2.inference.export_prediction import export_prediction_from_logits
from nnunetv2.preprocessing.resampling.resample_torch import resample_torch_fornnunet
from nnunetv2.utilities.helpers import empty_cache

from medmcp_nnunet.tools._nn.predictor import is_oom

EXPORT_ENV = "MEDMCP_NNUNET_EXPORT"  # auto | gpu | cpu


def gpu_export_unsupported(predictor, save_probabilities: bool) -> str | None:
    """Why this model's export cannot run on the GPU, or None if it can."""
    if save_probabilities:
        return "save_probabilities needs upstream export"
    if predictor.label_manager.has_regions:
        return "region-based model"
    conf = predictor.configuration_manager.configuration
    name = conf.get("resampling_fn_probabilities")
    kwargs = conf.get("resampling_fn_probabilities_kwargs") or {}
    if name == "resample_data_or_seg_to_shape":
        # Upstream's defaults for this function are order=3, order_z=0.
        if kwargs.get("order", 3) != 1 or kwargs.get("order_z", 0) not in (0, 1):
            return f"resampling order {kwargs.get('order', 3)}/{kwargs.get('order_z', 0)}"
        return None
    if name == "resample_torch_fornnunet":
        return None
    return f"resampling function {name}"


def _resample_kwargs(predictor) -> dict:
    conf = predictor.configuration_manager.configuration
    kw = conf.get("resampling_fn_probabilities_kwargs") or {}
    if conf.get("resampling_fn_probabilities") == "resample_data_or_seg_to_shape":
        aniso = "nearest-exact" if kw.get("order_z", 0) == 0 else "linear"
    else:
        aniso = kw.get("aniso_axis_mode", "nearest-exact")
    return {
        "force_separate_z": kw.get("force_separate_z"),
        "separate_z_anisotropy_threshold": kw.get(
            "separate_z_anisotropy_threshold", ANISO_THRESHOLD
        ),
        "aniso_axis_mode": aniso,
    }


@torch.inference_mode()
def _segment_on_device(predictor, logits: torch.Tensor, props: dict) -> np.ndarray:
    """Resampled argmax of ``logits`` (C, *network grid) as a numpy label map."""
    pm, cm = predictor.plans_manager, predictor.configuration_manager
    dev = predictor.device
    spacing_t = [props["spacing"][i] for i in pm.transpose_forward]
    shape = [int(s) for s in props["shape_after_cropping_and_before_resampling"]]
    # Exactly as upstream (export_prediction.py, convert_predicted_logits_...).
    current = cm.spacing if len(cm.spacing) == len(shape) else [spacing_t[0], *cm.spacing]
    kwargs = _resample_kwargs(predictor)
    n = logits.shape[0]
    best = labels = None
    for c in range(n):
        ch = logits[c : c + 1].to(dev)
        r = resample_torch_fornnunet(
            ch, shape, current, spacing_t, is_seg=False, device=dev, mode="linear", **kwargs
        )[0].half()
        if best is None:
            best = r
            dtype = torch.uint8 if n < 256 else torch.int16
            labels = torch.zeros(r.shape, dtype=dtype, device=dev)
        else:
            # strict ">": ties keep the lower class, like numpy's argmax
            better = r > best
            best = torch.where(better, r, best)
            labels[better] = c
        del ch, r
    return labels.cpu().numpy()


def _write(predictor, seg: np.ndarray, props: dict, ofile: str) -> None:
    pm, lm = predictor.plans_manager, predictor.label_manager
    dtype = np.uint8 if len(lm.foreground_labels) < 255 else np.uint16
    full = np.zeros(props["shape_before_cropping"], dtype=dtype)
    full = insert_crop_into_image(
        full, seg.astype(dtype, copy=False), props["bbox_used_for_cropping"]
    )
    full = full.transpose(pm.transpose_backward)
    rw = pm.image_reader_writer_class()
    rw.write_seg(full, ofile + predictor.dataset_json["file_ending"], props)


def export_case(
    predictor,
    logits: torch.Tensor,
    props: dict,
    ofile: str,
    *,
    save_probabilities: bool = False,
    timings: bool = False,
) -> dict:
    """Write ``ofile + file_ending`` (and ``.npz``/``.pkl`` with probabilities).

    Returns ``{"export_device": "cuda" | "cpu"}``, plus per-phase seconds when
    ``timings`` (``resample_argmax``, ``write`` on the GPU path; ``export`` on CPU).
    """
    mode = os.environ.get(EXPORT_ENV, "auto")
    reason = gpu_export_unsupported(predictor, save_probabilities)
    if mode == "gpu" and reason is not None:
        raise ValueError(f"{EXPORT_ENV}=gpu, but this export cannot run on the GPU: {reason}")
    out: dict = {}
    if predictor.device.type == "cuda" and mode != "cpu" and reason is None:
        t0 = time.perf_counter()
        seg = None
        try:
            seg = _segment_on_device(predictor, logits, props)
        except Exception as exc:
            if not is_oom(exc) or mode == "gpu":
                raise
        if seg is not None:
            t1 = time.perf_counter()
            _write(predictor, seg, props, ofile)
            out["export_device"] = "cuda"
            if timings:
                out["resample_argmax"] = t1 - t0
                out["write"] = time.perf_counter() - t1
            return out
        # After the except block, whose traceback held the device tensors.
        empty_cache(predictor.device)
    t0 = time.perf_counter()
    export_prediction_from_logits(
        logits.cpu(),
        props,
        predictor.configuration_manager,
        predictor.plans_manager,
        predictor.dataset_json,
        ofile,
        save_probabilities,
    )
    out["export_device"] = "cpu"
    if timings:
        out["export"] = time.perf_counter() - t0
    return out
