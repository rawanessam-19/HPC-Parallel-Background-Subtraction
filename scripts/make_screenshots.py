"""Make the input / background / output figures for the report.

For one sequence it writes, into results/screenshots/:
    <sequence>_input.png       the chosen input frame (grayscale)
    <sequence>_background.png  the estimated mean background B
    <sequence>_mask.png        the foreground mask |B - X| > TH
    <sequence>_panel.png       the three images side by side with labels

The background and mask use the same arithmetic as the C++ code:
B is the float32 mean of the first M = ratio * N frames (added in frame
order), and a pixel is foreground (255) when |X - B| > TH.

If --mask-dir is given (for example output/sequential/highway after running
main.exe), the mask written by the C++ program is used instead of the one
computed here, and the two are compared pixel by pixel.

Usage (from the project root):
    python scripts/make_screenshots.py --sequence-dir datasets/baseline/highway --frame 900
    python scripts/make_screenshots.py --sequence-dir datasets/baseline/highway --frame 900 \
        --mask-dir output/sequential/highway
"""

import argparse
import os
import sys

import cv2
import numpy as np


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Could not read {path}")
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sequence-dir", required=True, help="CDnet sequence folder (contains input/)")
    p.add_argument("--frame", type=int, required=True, help="1-based frame number to show (must be after the background frames)")
    p.add_argument("--ratio", type=float, default=0.20, help="fraction of frames used for the background")
    p.add_argument("--threshold", type=int, default=30, help="foreground threshold TH")
    p.add_argument("--mask-dir", help="optional folder with the C++ masks (<name>_mask.png)")
    p.add_argument("--out", default="results/screenshots", help="output folder")
    args = p.parse_args()

    input_dir = os.path.join(args.sequence_dir, "input")
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(exts))
    n = len(files)
    m = int(n * args.ratio)
    if not (0 < m < n):
        sys.exit("ratio gives an invalid M")
    if not (m < args.frame <= n):
        sys.exit(f"--frame must be in {m + 1}..{n} (a detection frame)")

    # Mean background, float32, frames added in order (same as the C++ code).
    background = None
    for f in files[:m]:
        frame = load_gray(os.path.join(input_dir, f)).astype(np.float32)
        background = frame.copy() if background is None else background + frame
    background /= np.float32(m)

    name = files[args.frame - 1]
    current = load_gray(os.path.join(input_dir, name))
    mask = np.where(np.abs(current.astype(np.float32) - background) > np.float32(args.threshold), 255, 0).astype(np.uint8)

    if args.mask_dir:
        cpp_path = os.path.join(args.mask_dir, os.path.splitext(name)[0] + "_mask.png")
        cpp_mask = load_gray(cpp_path)
        diff = int(np.count_nonzero(cpp_mask != mask))
        print(f"C++ mask vs Python mask: {diff} mismatched pixels")
        mask = cpp_mask

    bg_img = np.clip(np.rint(background), 0, 255).astype(np.uint8)

    seq = os.path.basename(os.path.normpath(args.sequence_dir))
    os.makedirs(args.out, exist_ok=True)
    cv2.imwrite(os.path.join(args.out, f"{seq}_input.png"), current)
    cv2.imwrite(os.path.join(args.out, f"{seq}_background.png"), bg_img)
    cv2.imwrite(os.path.join(args.out, f"{seq}_mask.png"), mask)

    # Side-by-side panel with a label bar above each image.
    h, w = current.shape
    bar = 28
    tiles = []
    labels = [f"Input frame {args.frame}", f"Mean background (M={m})", f"Foreground mask (TH={args.threshold})"]
    for img, label in zip((current, bg_img, mask), labels):
        tile = np.full((h + bar, w), 255, np.uint8)
        tile[bar:, :] = img
        cv2.putText(tile, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
        tiles.append(tile)
    gap = np.full((h + bar, 8), 255, np.uint8)
    panel = np.hstack([tiles[0], gap, tiles[1], gap, tiles[2]])
    cv2.imwrite(os.path.join(args.out, f"{seq}_panel.png"), panel)

    print(f"{seq}: N={n}, M={m}, frame={name}, foreground pixels={int(np.count_nonzero(mask))}")
    print(f"Wrote {args.out}/{seq}_input.png, _background.png, _mask.png, _panel.png")


if __name__ == "__main__":
    main()
