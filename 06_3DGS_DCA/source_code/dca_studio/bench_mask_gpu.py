"""Offline benchmark for a compact centered object. Read-only input scene."""

import time

t0 = time.perf_counter()
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as now
import argparse, json
import cv2 as cv
import numpy as np
from mask_cuda import capture, predict, load, torch
from subject import _tile, _montage
from export import _poses


def metrics(a, b):
    def iou(x, y):
        return float((x & y).sum() / max(1, (x | y).sum()))

    def edge(x):
        return x & (cv.erode(x.astype("uint8"), np.ones((7, 7), "uint8")) == 0)

    top = np.nonzero(b)[0]
    row = int(top.min() + 0.2 * (top.max() - top.min()))
    return [iou(a, b), iou(edge(a), edge(b)), iou(a[:row], b[:row])]


def reference(folder, poses, ims):
    # Invert the integer crop using each camera's principal point.
    refs = {bytes(p[0]): p for p in _poses(folder / "sparse/0")}
    for pose, im in zip(poses, ims):
        fname = Path(pose[0].decode()).with_suffix(".png").name
        _, _, _, (_, _, _, _, cx, cy), _ = refs[fname.encode()]
        a = cv.imdecode(
            np.fromfile(folder / "images" / fname, np.uint8), cv.IMREAD_UNCHANGED
        )[:, :, 3]
        w, h, _, _, x, y = pose[3]
        sy, sx = im.shape[0] / h, im.shape[1] / w
        mat = np.float32(
            [
                [sx, 0, (x - cx) * sx + (sx - 1) / 2],
                [0, sy, (y - cy) * sy + (sy - 1) / 2],
            ]
        )
        yield cv.warpAffine(a, mat, im.shape[:2][::-1]) >= 128


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    poses = _poses(args.scene / "sparse/0")
    if any(not p[0].decode().lower().endswith((".jpg", ".jpeg")) for p in poses):
        raise ValueError("This benchmark expects undistorted JPEG views")
    print("Startup incl. imports and GPU weights (s)", now() - t0)
    for size in [224, 256, 288, 320] if args.adaptive else [256, 320, 224, 192]:
        start = now()
        fn = capture(size, 6)
        torch.cuda.synchronize()
        ready = now()
        rows = []
        with ThreadPoolExecutor(8) as pool:
            for k in range(5):
                t = now()
                ims = list(
                    pool.map(
                        load, [args.scene / "images" / p[0].decode() for p in poses]
                    )
                )
                loaded = now()
                out = predict(poses, ims, fn, size, pool, args.adaptive)
                done = now()
                rows.append(
                    [(loaded - t) * 1000, (done - loaded) * 1000, (done - t) * 1000]
                )
        dest = args.output / str(size)
        dest.mkdir(parents=True, exist_ok=True)
        report = dict(
            count=len(poses),
            size=size,
            setup_seconds=ready - start,
            read_compute_total_ms=rows,
            median_ms=np.median(rows, 0).tolist(),
        )
        if args.reference:
            scores = [
                metrics(m >= 128, b)
                for m, b in zip(out, reference(args.reference, poses, ims))
            ]
            report.update(
                mean=np.mean(scores, 0).tolist(),
                worst=np.min(scores, 0).tolist(),
                iou_edge_top=scores,
            )
        (dest / "timings.json").write_text(json.dumps(report, indent=2))
        print(
            size,
            report["setup_seconds"],
            report["median_ms"],
            report.get("mean"),
            report.get("worst"),
        )
        _montage(
            dest,
            [
                _tile(np.dstack([im, m]), Path(p[0].decode()).stem)
                for im, m, p in zip(ims, out, poses)
            ],
        )
        del fn
