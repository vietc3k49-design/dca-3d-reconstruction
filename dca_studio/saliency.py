from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import onnxruntime as ort
from PIL import Image

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INPUT_SIZE = 320


class Saliency:
    """Local CPU U2NetP ONNX saliency predictor."""

    def __init__(self, model_path: Union[str, Path, None] = None, num_threads: int = 2) -> None:
        path = Path(model_path) if model_path is not None else Path(__file__).resolve().parent / "u2netp.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"U2NetP ONNX model not found: {path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(num_threads)
        opts.inter_op_num_threads = 1

        self._session = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            raise ValueError(f"Expected uint8 HWC RGB array, got shape={arr.shape}, dtype={arr.dtype}")

        h, w = arr.shape[:2]
        resized = Image.fromarray(arr).resize(
            (_INPUT_SIZE, _INPUT_SIZE), Image.Resampling.BILINEAR
        )
        x = np.asarray(resized, dtype=np.float32) / 255.0
        x = (x - _MEAN) / _STD
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None, ...], dtype=np.float32)

        pred = self._session.run([self._output_name], {self._input_name: x})[0][0, 0]
        pred = np.asarray(pred, dtype=np.float32)

        lo = float(pred.min())
        hi = float(pred.max())
        if hi > lo:
            pred = (pred - lo) / (hi - lo)
        else:
            pred = np.zeros_like(pred, dtype=np.float32)

        mask_img = Image.fromarray(pred).resize((w, h), Image.Resampling.BILINEAR)
        mask = np.asarray(mask_img, dtype=np.float32)
        return np.clip(mask, 0.0, 1.0)
