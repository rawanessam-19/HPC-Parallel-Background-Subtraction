"""Accuracy evaluation of the mean-background method against the CDnet groundtruth.

For each sequence this script:
  1. builds the mean background B from the first M = ratio * N frames
     (float32, frames added in order, the same arithmetic as the C++ code),
  2. makes the mask |X - B| > TH for every detection frame inside the
     sequence's temporal ROI (temporalROI.txt),
  3. compares every mask with the groundtruth and reports
     TP, FP, FN, TN, Precision, Recall, F1, IoU, Specificity and PWC,
  4. repeats step 2-3 for several thresholds, to show how TH was chosen.

Groundtruth pixels that are not 0 or 255 (shadow, unknown, outside the ROI)
are ignored, as in the CDnet evaluation. The groundtruth is only read here,
never by the background subtraction itself.

Because the Sequential, OpenMP and MPI masks are pixel-identical (see the
*_pixel_comparison.csv files), these numbers hold for all three versions.
With --mask-root output/sequential the masks written by main.exe are scored
instead of the ones computed here (only for the --threshold value).

Usage (from the project root):
    python scripts/accuracy_evaluation.py --dataset datasets/baseline --sequences highway,pedestrians
Outputs (in --out, default results/accuracy/):
    accuracy_summary.csv       one row per sequence at --threshold
    threshold_sweep.csv        one row per sequence and threshold
    f1_vs_threshold.png        F1 against TH (needs matplotlib)
Needs: numpy, opencv-python (matplotlib optional)
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np

EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Could not read {path}")
    return img


def find_gt(gt_dir, frame_no):
    for ext in (".png", ".bmp", ".jpg"):
        p = os.path.join(gt_dir, f"gt{frame_no:06d}{ext}")
        if os.path.isfile(p):
            return p
    return None


def metrics(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    pwc = 100.0 * (fp + fn) / (tp + fp + fn + tn) if tp + fp + fn + tn else 0.0
    return precision, recall, f1, iou, specificity, pwc


def evaluate(seq_dir, ratio, thresholds, mask_dir, main_th, step):
    input_dir = os.path.join(seq_dir, "input")
    gt_dir = os.path.join(seq_dir, "groundtruth")
    files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(EXTS))
    n = len(files)
    m = int(n * ratio)
    if not (0 < m < n):
        sys.exit(f"{seq_dir}: ratio gives an invalid M")

    first, last = 1, n
    roi_file = os.path.join(seq_dir, "temporalROI.txt")
    if os.path.isfile(roi_file):
        first, last = (int(v) for v in open(roi_file).read().split()[:2])

    # Mean background: float32, frames added in order (same as the C++ code).
    background = None
    for f in files[:m]:
        frame = read_gray(os.path.join(input_dir, f)).astype(np.float32)
        background = frame if background is None else background + frame
    background /= np.float32(m)

    counts = {th: np.zeros(4, np.int64) for th in thresholds}  # tp, fp, fn, tn
    cpp_counts = np.zeros(4, np.int64)
    used = 0
    start = max(m + 1, first)  # frame numbers are 1-based; detection starts at M+1
    for frame_no in range(start, min(last, n) + 1, step):
        gt_path = find_gt(gt_dir, frame_no)
        if gt_path is None:
            continue
        gt = read_gray(gt_path)
        valid = (gt == 0) | (gt == 255)
        gt_fg = (gt == 255) & valid
        gt_bg = (gt == 0) & valid
        name = files[frame_no - 1]
        diff = np.abs(read_gray(os.path.join(input_dir, name)).astype(np.float32) - background)
        for th in thresholds:
            fg = diff > np.float32(th)
            counts[th] += (np.count_nonzero(fg & gt_fg), np.count_nonzero(fg & gt_bg),
                           np.count_nonzero(~fg & gt_fg), np.count_nonzero(~fg & gt_bg))
        if mask_dir:
            mpath = os.path.join(mask_dir, os.path.splitext(name)[0] + "_mask.png")
            fg = read_gray(mpath) > 127
            cpp_counts += (np.count_nonzero(fg & gt_fg), np.count_nonzero(fg & gt_bg),
                           np.count_nonzero(~fg & gt_fg), np.count_nonzero(~fg & gt_bg))
        used += 1

    if mask_dir:
        counts[main_th] = cpp_counts
    return n, m, used, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="datasets/baseline", help="CDnet category folder")
    p.add_argument("--sequences", default="highway,office,pedestrians,PETS2006")
    p.add_argument("--ratio", type=float, default=0.20)
    p.add_argument("--threshold", type=int, default=30, help="threshold used by the C++ programs")
    p.add_argument("--sweep", default="10,15,20,25,30,35,40,50,60", help="thresholds to compare")
    p.add_argument("--step", type=int, default=1, help="score every Nth frame (1 = all)")
    p.add_argument("--mask-root", help="optional: score the C++ masks in <mask-root>/<sequence>/")
    p.add_argument("--out", default="results/accuracy")
    args = p.parse_args()

    thresholds = sorted({int(t) for t in args.sweep.split(",")} | {args.threshold})
    sequences = [s for s in args.sequences.split(",") if s]
    os.makedirs(args.out, exist_ok=True)

    summary_rows, sweep_rows = [], []
    header = ["Sequence", "Frames", "M", "Scored_Frames", "Threshold", "TP", "FP", "FN", "TN",
              "Precision", "Recall", "F1", "IoU", "Specificity", "PWC_Percent"]

    print(f"{'Sequence':<12} {'Scored':>6} {'Prec':>6} {'Recall':>6} {'F1':>6} {'IoU':>6} {'PWC%':>6} {'Best TH (F1)':>13}")
    for seq in sequences:
        seq_dir = os.path.join(args.dataset, seq)
        if not os.path.isdir(os.path.join(seq_dir, "input")):
            print(f"{seq}: no input folder, skipped")
            continue
        mask_dir = os.path.join(args.mask_root, seq) if args.mask_root else None
        n, m, used, counts = evaluate(seq_dir, args.ratio, thresholds, mask_dir, args.threshold, args.step)

        best_th, best_f1 = None, -1.0
        for th in thresholds:
            tp, fp, fn, tn = (int(v) for v in counts[th])
            pr, rc, f1, iou, sp, pwc = metrics(tp, fp, fn, tn)
            row = [seq, n, m, used, th, tp, fp, fn, tn,
                   f"{pr:.4f}", f"{rc:.4f}", f"{f1:.4f}", f"{iou:.4f}", f"{sp:.4f}", f"{pwc:.3f}"]
            sweep_rows.append(row)
            if th == args.threshold:
                summary_rows.append(row)
                main_vals = (pr, rc, f1, iou, pwc)
            if f1 > best_f1:
                best_th, best_f1 = th, f1
        pr, rc, f1, iou, pwc = main_vals
        print(f"{seq:<12} {used:>6} {pr:>6.3f} {rc:>6.3f} {f1:>6.3f} {iou:>6.3f} {pwc:>6.2f} {best_th:>5} ({best_f1:.3f})")

    for name, rows in (("accuracy_summary.csv", summary_rows), ("threshold_sweep.csv", sweep_rows)):
        with open(os.path.join(args.out, name), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: graph skipped")
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for seq in dict.fromkeys(r[0] for r in sweep_rows):
        rows = [r for r in sweep_rows if r[0] == seq]
        ax.plot([r[4] for r in rows], [float(r[11]) for r in rows], marker="o", label=seq)
    ax.axvline(args.threshold, color="gray", linestyle="--", linewidth=1, label=f"TH = {args.threshold} (used)")
    ax.set_xlabel("Threshold TH")
    ax.set_ylabel("F1 score")
    ax.set_title("Detection quality vs threshold")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "f1_vs_threshold.png"), dpi=150)
    print(f"Wrote {args.out}/accuracy_summary.csv, threshold_sweep.csv, f1_vs_threshold.png")


if __name__ == "__main__":
    main()
