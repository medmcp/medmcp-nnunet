# Benchmarks

Scripts behind the timing and agreement numbers in the pull requests. They need the
dev environment (`uv sync`) and a GPU; they are not part of the test suite. Benchmark
inputs may be patient data: the scripts print case indices and shapes, never file
names.

## Inference: `bench_predict.py`

Per case: preprocessing, sliding window (fold ensemble included), resampling, argmax
and writing, plus peak VRAM, for upstream `nnUNetPredictor` (`--engine upstream`,
upstream export split into its phases) or this stack's engine (`--engine fast`:
`FastPredictor` + `export_case`, as the predict worker runs them). `--gpu-mem-gb`
caps the process with `torch.cuda.set_per_process_memory_fraction` to imitate a
smaller GPU; `--deterministic` turns cuDNN autotuning off, so two engines can be
compared without its run-to-run noise.

```sh
CUDA_VISIBLE_DEVICES=0 uv run python scripts/bench/bench_predict.py \
    --model-dir <results>/<Dataset>/<trainer>__<plans>__<configuration> --folds 0 \
    --inputs <folder with <case>_0000.nii.gz> -n 8 --engine fast \
    --save-dir out/fast --out-json bench.jsonl --label mymodel
```

The model's trainer class must be importable (custom trainers via
`nnUNet_extTrainer`).

## Agreement: `compare_segs.py`

Fraction of differing voxels (all, and among voxels that are foreground on either
side) and the lowest per-label Dice between two folders of segmentations with the
same file names:

```sh
uv run python scripts/bench/compare_segs.py out/upstream out/fast
```

## Training throughput

Epoch times come from nnU-Net's own training log. To reproduce the `/dev/shm`
comparison, run the job entrypoint in the image with and without a larger shared
memory (the core's flags, one GPU):

```sh
docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges \
    --pids-limit 5120 --device nvidia.com/gpu=0 [--shm-size 16g] \
    -v <nnunet_dir>:<nnunet_dir> <image> medmcp-nnunet-job train \
    --nnunet-dir <nnunet_dir> --dataset <id> --configuration 3d_fullres --fold 0 \
    --trainer nnUNetTrainerBenchmark_5epochs --num-epochs 2 [--num-workers 0]
```

`--num-workers 0` reproduces the stack's earlier behaviour under docker's default
64 MB `/dev/shm` for 3D batches; `nnUNetTrainerBenchmark_5epochs_noDataLoading`
gives the GPU-bound upper limit.
