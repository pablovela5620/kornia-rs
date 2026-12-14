#!/usr/bin/env python3
"""OpenCV `ORB.compute` at given keypoints: the reference arm of the
`orb_describe_u8` group in `benches/bench_features.rs`.

Same frame (`tests/data/mh01_frame1.png`), same keypoints (`spread_keypoints`
in the Rust bench) and one thread, as the kornia arms. OpenCV takes the angle
from each keypoint; kornia's `describe_u8_into` computes it, so the kornia
arm does more work per keypoint.

Usage (from the repo root): python3 crates/kornia-imgproc/examples/bench_opencv_orb_describe.py
"""
import sys
import time
from pathlib import Path

import cv2

REPS = 200
WARMUP = 20
COUNTS = (500, 1000, 2000)
FRAME = Path(__file__).resolve().parents[3] / "tests" / "data" / "mh01_frame1.png"


def spread_keypoints(width, height, count):
    """Mirror of `spread_keypoints` in bench_features.rs; angles are arbitrary."""
    return [
        cv2.KeyPoint(32 + i * 37 % (width - 64) + 0.3, 32 + i * 53 % (height - 64) + 0.6,
                     31.0, float(i * 47 % 360), 0.0, 0)
        for i in range(count)
    ]


def main():
    img = cv2.imread(str(FRAME), cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"cannot read {FRAME}")
    cv2.setNumThreads(1)
    h, w = img.shape
    print(f"# cv2 {cv2.__version__}, {w}x{h}, threads 1, reps {REPS}")
    print("impl,n_keypoints,kept,min_us,median_us")
    for n in COUNTS:
        orb = cv2.ORB_create(nfeatures=n, nlevels=1)
        keypoints = spread_keypoints(w, h, n)
        for _ in range(WARMUP):
            kept, _ = orb.compute(img, keypoints)
        samples = []
        for _ in range(REPS):
            t = time.perf_counter()
            kept, _ = orb.compute(img, keypoints)
            samples.append(time.perf_counter() - t)
        samples.sort()
        print(f"opencv_orb_compute,{n},{len(kept)},{samples[0] * 1e6:.1f},"
              f"{samples[len(samples) // 2] * 1e6:.1f}")


if __name__ == "__main__":
    main()
