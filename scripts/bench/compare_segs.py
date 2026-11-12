"""Agreement between two folders of segmentations with the same file names.

Reports, per pair and in total: the fraction of voxels with different labels, the
fraction of foreground voxels (either side) that differ, and the Dice of each
label. Used to check the stack's inference engine against upstream nnU-Net.

Example::

    uv run python scripts/bench/compare_segs.py out_upstream/run out_fast/run
"""

import argparse
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk  # noqa: N813 -- SimpleITK's documented alias


def main() -> None:
    """Compare the folders."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--json", action="store_true", help="one JSON line instead of text")
    args = ap.parse_args()
    names = sorted(p.name for p in Path(args.reference).glob("*.nii.gz"))
    diff = fg_diff = fg = total = 0
    inter: dict[int, int] = {}
    sums: dict[int, int] = {}
    worst_dice = 1.0
    for name in names:
        a = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(args.reference) / name)))
        b = sitk.GetArrayFromImage(sitk.ReadImage(str(Path(args.candidate) / name)))
        assert a.shape == b.shape, name
        ne = a != b
        diff += int(ne.sum())
        total += a.size
        either = (a > 0) | (b > 0)
        fg += int(either.sum())
        fg_diff += int((ne & either).sum())
        for lab in np.union1d(np.unique(a), np.unique(b)):
            if lab == 0:
                continue
            x, y = a == lab, b == lab
            i, s = int((x & y).sum()), int(x.sum() + y.sum())
            inter[int(lab)] = inter.get(int(lab), 0) + i
            sums[int(lab)] = sums.get(int(lab), 0) + s
            if s:
                worst_dice = min(worst_dice, 2 * i / s)
    dice = {k: 2 * inter[k] / sums[k] for k in sorted(sums) if sums[k]}
    out = {
        "cases": len(names),
        "voxels_differing": diff / max(total, 1),
        "foreground_differing": fg_diff / max(fg, 1),
        "min_label_dice_pooled": min(dice.values()) if dice else 1.0,
        "min_label_dice_per_case": worst_dice,
    }
    if args.json:
        print(json.dumps(out))
    else:
        for k, v in out.items():
            print(f"{k:26} {v}")


if __name__ == "__main__":
    main()
