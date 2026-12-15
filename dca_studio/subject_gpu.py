"""Serial CUDA graph owner. Warm up during camera reconstruction."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from time import perf_counter
from threading import Lock

import cv2 as cv
import numpy as np

_owner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mask-gpu")


@lru_cache(maxsize=1)
def _initialize():
    start = perf_counter()
    import mask_cuda as backend

    fn = backend.capture(288, 6)
    backend.torch.cuda.synchronize()
    backend.torch.cuda.empty_cache()
    return backend, fn, round(1000 * (perf_counter() - start), 2)


_lock = Lock()
_pending = None


def warmup():
    global _pending
    with _lock:
        if _pending is None or (_pending.done() and _pending.exception() is not None):
            _pending = _owner.submit(_initialize)
        return _pending


def _read(path):
    if path.suffix.lower() in (".jpg", ".jpeg"):
        from mask_cuda import load

        return load(path), False
    a = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if a.ndim == 3 and a.shape[2] == 4 and a[:, :, 3].min() < 255:
        return None, True
    rgb = cv.cvtColor(a, cv.COLOR_GRAY2RGB if a.ndim == 2 else cv.COLOR_BGR2RGB)
    return cv.resize(
        rgb,
        (max(1, rgb.shape[1] // 4), max(1, rgb.shape[0] // 4)),
        interpolation=cv.INTER_AREA,
    ), False


def _detect(poses, files):
    start = perf_counter()
    backend, fn, init_ms = _initialize()
    ready = perf_counter()
    with ThreadPoolExecutor(max_workers=8) as workers:
        inputs = list(workers.map(_read, files))
        originals = [original for _, original in inputs]
        indices = [i for i, original in enumerate(originals) if not original]
        masks = [None] * len(files)
        loaded = perf_counter()
        if indices:
            selected = [poses[i] for i in indices]
            images = [inputs[i][0] for i in indices]
            predictions = backend.predict(
                selected, images, fn, 288, workers, True, validate=True
            )
            for i, mask in zip(indices, predictions, strict=True):
                masks[i] = mask
        elapsed = (perf_counter() - loaded) * 1000
    return (
        masks,
        originals,
        dict(
            mask_compute_ms=round(elapsed, 2),
            mask_read_ms=round((loaded - ready) * 1000, 2),
            mask_gpu_count=len(indices),
            mask_average_ms=round(elapsed / len(indices), 2) if indices else 0,
            mask_init_ms=init_ms,
            mask_wait_ms=round((ready - start) * 1000, 2),
        ),
    )


def detect_gpu(poses, files):
    return _owner.submit(_detect, poses, files).result()
