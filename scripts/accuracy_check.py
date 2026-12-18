"""Detection-quality check against the CDnet groundtruth.

Compares the Sequential masks with the groundtruth on every Nth frame inside
each sequence's temporal ROI (temporalROI.txt) and prints Precision, Recall
and F1. Groundtruth pixels that are not 0 or 255 (shadow / unknown / outside
ROI) are ignored. Groundtruth is only used here, never by the algorithm.

Run from the project root, after main.exe has written the masks:
    python scripts/accuracy_check.py <dataset_root> <mask_root> [step]
For example:
    python scripts/accuracy_check.py datasets/baseline output/sequential 25
    python scripts/accuracy_check.py datasets/dynamicBackground output/dynamic-run/output/sequential 25
Needs: numpy, pillow
"""
import glob
import os
import re
import sys

import numpy as np
from PIL import Image

dataset_root = sys.argv[1]
mask_root = sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 25

print(f"{'Sequence':<12} {'Frames':>6} {'Precision':>9} {'Recall':>7} {'F1':>6}")
for seq_dir in sorted(glob.glob(os.path.join(mask_root, "*"))):
    seq = os.path.basename(seq_dir)
    roi_file = os.path.join(dataset_root, seq, "temporalROI.txt")
    if not os.path.isfile(roi_file):
        continue
    first, last = (int(v) for v in open(roi_file).read().split()[:2])

    tp = fp = fn = used = 0
    for mask_path in sorted(glob.glob(os.path.join(seq_dir, "*")))[::step]:
        n = int(re.search(r"(\d+)", os.path.basename(mask_path)).group(1))
        if not first <= n <= last:
            continue
        gt_paths = glob.glob(os.path.join(dataset_root, seq, "groundtruth", f"gt{n:06d}.*"))
        if not gt_paths:
            continue
        gt = np.array(Image.open(gt_paths[0]).convert("L"))
        mask = np.array(Image.open(mask_path).convert("L")) > 127
        valid = (gt == 0) | (gt == 255)
        gt_fg = gt == 255
        tp += np.sum(mask & gt_fg & valid)
        fp += np.sum(mask & ~gt_fg & valid)
        fn += np.sum(~mask & gt_fg & valid)
        used += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    print(f"{seq:<12} {used:>6} {precision:>9.2f} {recall:>7.2f} {f1:>6.2f}")
