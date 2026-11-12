"""Phase timings of nnU-Net inference: upstream predictor vs this stack's engine.

Times, per case: preprocessing, the sliding window (incl. the fold ensemble and the
copy of the logits off the GPU where the engine does that), resampling of the logits
to the original grid, argmax, and writing the segmentation. Also records peak VRAM
and whether upstream fell back to CPU result arrays.

Prints case indices and shapes only, never file names: benchmark inputs may be
patient data.

Example::

    CUDA_VISIBLE_DEVICES=2 uv run python scripts/bench/bench_predict.py \
        --model-dir <results>/<Dataset>/<trainer>__<plans>__<cfg> --folds 0 \
        --inputs <folder of *_0000.nii.gz> -n 8 --engine upstream --gpu-mem-gb 12 \
        --out-json bench.jsonl
"""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_PHASES = (
    "preprocess",
    "sliding_window",
    "to_cpu",
    "resample",
    "argmax",
    "resample_argmax",
    "export",
    "write",
)


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _cases(inputs: str, n: int, n_channels: int) -> list[list[str]]:
    files = sorted(str(p) for p in Path(inputs).glob("*_0000.*"))
    cases = []
    for f in files[:n]:
        stem = f.rsplit("_0000.", 1)
        ending = stem[1]
        cases.append([f"{stem[0]}_{c:04d}.{ending}" for c in range(n_channels)])
    return cases


def _upstream_export(logits: Any, props: dict, pred: Any, ofile: str | None) -> dict:
    """Upstream ``export_prediction_from_logits``, split into timed phases."""
    import numpy as np
    from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image

    pm, cm = pred.plans_manager, pred.configuration_manager
    lm = pm.get_label_manager(pred.dataset_json)
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    spacing_t = [props["spacing"][i] for i in pm.transpose_forward]
    shape = props["shape_after_cropping_and_before_resampling"]
    cur = cm.spacing if len(cm.spacing) == len(shape) else [spacing_t[0], *cm.spacing]
    logits = cm.resampling_fn_probabilities(logits, shape, cur, spacing_t)
    t["resample"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    seg = lm.convert_logits_to_segmentation(logits)
    if not isinstance(seg, np.ndarray):
        seg = seg.cpu().numpy()
    t["argmax"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    dtype = np.uint8 if len(lm.foreground_labels) < 255 else np.uint16
    full = np.zeros(props["shape_before_cropping"], dtype=dtype)
    full = insert_crop_into_image(full, seg, props["bbox_used_for_cropping"])
    full = full.transpose(pm.transpose_backward)
    if ofile is not None:
        rw = pm.image_reader_writer_class()
        rw.write_seg(full, ofile + pred.dataset_json["file_ending"], props)
    t["write"] = time.perf_counter() - t0
    return t


def main() -> None:
    """Run the benchmark."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--folds", nargs="+", default=["0"])
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--inputs", required=True, help="folder with <case>_0000.<ext> files")
    ap.add_argument("-n", type=int, default=8, help="number of cases")
    ap.add_argument("--engine", choices=["upstream", "fast"], default="upstream")
    ap.add_argument("--mirroring", choices=["on", "off"], default="on")
    ap.add_argument("--tile-step-size", type=float, default=0.5)
    ap.add_argument("--gpu-mem-gb", type=float, default=None, help="simulate a smaller GPU")
    ap.add_argument("--save-dir", default=None, help="write segmentations as case_XXX")
    ap.add_argument("--out-json", default=None, help="append one JSON line per case")
    ap.add_argument("--label", default="", help="free-text tag stored with each record")
    ap.add_argument(
        "--deterministic",
        action="store_true",
        help="deterministic cuDNN kernels, to compare engines without autotuning noise",
    )
    args = ap.parse_args()

    # As the predict runner does (read at CUDA initialization).
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.gpu_mem_gb is not None and device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 2**30 / total))

    if args.engine == "upstream":
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor as Predictor
    else:
        from medmcp_nnunet.tools._nn.predictor import FastPredictor as Predictor

    t0 = time.perf_counter()
    pred = Predictor(
        tile_step_size=args.tile_step_size,
        use_gaussian=True,
        use_mirroring=args.mirroring == "on",
        perform_everything_on_device=device.type == "cuda",
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    if args.deterministic:  # the predictor turned benchmark mode on
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    folds = tuple(f if f == "all" else int(f) for f in args.folds)
    pred.initialize_from_trained_model_folder(args.model_dir, folds, args.checkpoint)
    load_sec = time.perf_counter() - t0

    # Record upstream's CPU fallback: it calls the internal method with do_on_device=False.
    fallbacks: list[bool] = []
    if args.engine == "upstream":
        orig = pred._internal_predict_sliding_window_return_logits

        def spy(data: Any, slicers: Any, do_on_device: bool = True) -> Any:
            fallbacks.append(not do_on_device)
            return orig(data, slicers, do_on_device)

        pred._internal_predict_sliding_window_return_logits = spy

    n_ch = len(pred.dataset_json.get("channel_names", pred.dataset_json.get("modality", {})))
    cases = _cases(args.inputs, args.n, n_ch)
    pre = pred.configuration_manager.preprocessor_class(verbose=False)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
    out = open(args.out_json, "a") if args.out_json else None  # noqa: SIM115
    print(
        f"engine={args.engine} load={load_sec:.1f}s cases={len(cases)} "
        f"mirroring={pred.allowed_mirroring_axes if pred.use_mirroring else None}",
        file=sys.stderr,
    )
    for i, files in enumerate(cases):
        rec: dict[str, Any] = {"label": args.label, "engine": args.engine, "case": i}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        fallbacks.clear()
        t0 = time.perf_counter()
        data, _, props = pre.run_case(
            files, None, pred.plans_manager, pred.configuration_manager, pred.dataset_json
        )
        rec["preprocess"] = time.perf_counter() - t0
        rec["shape"] = list(data.shape)
        t0 = time.perf_counter()
        with contextlib.redirect_stdout(sys.stderr):
            logits = pred.predict_logits_from_preprocessed_data(torch.from_numpy(data))
        _sync()
        rec["logits_device"] = logits.device.type
        rec["sliding_window"] = time.perf_counter() - t0
        ofile = os.path.join(args.save_dir, f"case_{i:03d}") if args.save_dir else None
        if args.engine == "upstream":
            t0 = time.perf_counter()
            logits = logits.cpu()
            rec["to_cpu"] = time.perf_counter() - t0
            rec.update(_upstream_export(logits, props, pred, ofile))
            rec["cpu_fallback"] = any(fallbacks)
        else:
            from medmcp_nnunet.tools._nn.export import export_case

            rec["plan"] = pred.last_plan
            assert ofile is not None, "--engine fast needs --save-dir"
            rec.update(export_case(pred, logits, props, ofile, timings=True))
        _sync()
        rec["total"] = sum(v for k, v in rec.items() if k in _PHASES)
        if device.type == "cuda":
            rec["peak_vram_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        del logits
        line = json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rec.items()})
        print(line, file=sys.stderr)
        if out is not None:
            out.write(line + "\n")
            out.flush()
    if out is not None:
        out.close()


if __name__ == "__main__":
    main()
