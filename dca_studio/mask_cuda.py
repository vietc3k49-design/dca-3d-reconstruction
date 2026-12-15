"""Shared CUDA implementation for Studio and its standalone benchmark."""

from pathlib import Path
import hashlib
import cv2 as cv
import numpy as np
from subject_center import focus, project
import torch
from torch.nn import functional as F

try:
    import onnx
except ModuleNotFoundError:
    import sys

    sys.path.append(str(Path(__file__).with_name(".gpu_deps")))
    import onnx

# This FP16 executor follows the exact folded graph shipped with Studio.
# In each Resize subgraph, the source of the target shape is 18 nodes upstream.
model = Path(__file__).with_name("u2netp.onnx")
if (
    hashlib.sha256(model.read_bytes()).hexdigest()
    != "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
):
    raise ValueError("This GPU backend only supports the bundled U2NetP model")
g = onnx.load(str(model)).graph
layers = []
weights = {
    i.name: torch.from_numpy(onnx.numpy_helper.to_array(i).copy()).cuda().half()
    for i in g.initializer
}
for j, n in enumerate(g.node):
    op = n.op_type
    if op not in ("Conv", "Relu", "MaxPool", "Resize", "Add", "Concat", "Sigmoid"):
        continue
    if op == "Concat" and any(a.name == "axis" and a.i == 0 for a in n.attribute):
        continue
    ins = list(n.input)
    if op == "Resize":
        ins = [ins[0], g.node[j - 18].input[0]]
    d = next((a.ints[0] for a in n.attribute if a.name == "dilations"), 1)
    if op == "Conv":
        weights[ins[1]] = weights[ins[1]].contiguous(memory_format=torch.channels_last)
    layers.append((op, ins, n.output[0], d))
    if n.output[0] == g.output[0].name:
        break


def run(x):
    a = dict(weights)
    a["input.1"] = x
    for op, ins, out, d in layers:
        y = a[ins[0]]
        if op == "Conv":
            z = F.conv2d(y, a[ins[1]], a[ins[2]], padding=d, dilation=d)
        elif op == "Relu":
            z = F.relu(y)
        elif op == "MaxPool":
            z = F.max_pool2d(y, 2, 2, ceil_mode=True)
        elif op == "Resize":
            z = F.interpolate(
                y, a[ins[1]].shape[-2:], mode="bilinear", align_corners=False
            )
        elif op == "Add":
            z = y + a[ins[1]]
        elif op == "Concat":
            z = torch.cat([a[i] for i in ins], 1)
        elif op == "Sigmoid":
            return y.sigmoid()
        a[out] = z


def capture(size, bs):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        buf = torch.zeros(bs, size, size, 3, device="cuda", dtype=torch.float16)
        for _ in range(3):
            run(buf.permute(0, 3, 1, 2))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = run(buf.permute(0, 3, 1, 2))
    torch.cuda.current_stream().wait_stream(stream)

    def inference(a):
        outputs = []
        for part in torch.from_numpy(a).cuda().split(bs):
            buf[: len(part)].copy_(part)
            graph.replay()
            outputs.append(result[: len(part), 0].float())
        return torch.cat(outputs).cpu().numpy()

    return inference


def guided(gray, p, r, eps):
    k = (2 * r + 1,) * 2
    I = gray.astype("f")
    P = p.astype("f")
    avg = lambda a: cv.blur(a, k)
    mu, mp = avg(I), avg(P)
    slope = (avg(I * P) - mu * mp) / (avg(I * I) - mu * mu + eps)
    return np.clip(avg(slope) * I + avg(mp - slope * mu), 0, 255).astype("uint8")


def refine(im, box, p, r=4):
    roi = im[box]
    a = cv.resize(
        cv.normalize(p, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U), roi.shape[:2][::-1]
    )
    if r:
        a = guided(cv.cvtColor(roi, cv.COLOR_RGB2GRAY), a, r, 64.0)
    n, labels, stats, _ = cv.connectedComponentsWithStats((a >= 128).astype("uint8"))
    out = np.zeros(im.shape[:2], "uint8")
    if n > 1:
        region = (labels == 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])).astype("uint8")
        a[cv.dilate(region, np.ones((5, 5), "uint8")) == 0] = 0
        out[box] = np.clip((a.astype(np.int16) - 128) * 3 + 128, 0, 255).astype(
            np.uint8
        )
    return out


def load(path):
    a = cv.imdecode(
        np.fromfile(path, np.uint8),
        cv.IMREAD_REDUCED_COLOR_4 | cv.IMREAD_IGNORE_ORIENTATION,
    )
    return cv.cvtColor(a, cv.COLOR_BGR2RGB)


def predict(poses, ims, fn, size, workers, adaptive, validate=False):
    # Use the estimated intersection of the viewing axes to place a crop.
    center = focus(poses, [np.full((1, 1), 255, "uint8")] * len(poses))
    if center is None:
        raise ValueError("Inconsistent or parallel camera axes")
    # Normalize the crop size using projected pixels per unit of world space.
    if any(p[1][2] @ (center - p[2]) <= 0 for p in poses):
        raise ValueError("Invalid camera depth")
    scales = [p[3][2] / p[3][0] / (p[1][2] @ (center - p[2])) for p in poses]
    typical = np.median(scales)
    boxes = []
    for pose, im in zip(poses, ims):
        uv = project(pose, center)
        if uv is None or not all(0 <= u <= 1 for u in uv):
            raise ValueError("Off-axis subject")
        h, w = im.shape[:2]
        x, y = np.rint(np.array(uv) * [w, h]).astype(int)
        r = int(0.87 * 2 * round(0.16 * max(w, h)))
        if adaptive:
            r = round(r * np.clip(scales[len(boxes)] / typical, 0.75, 1.3))
        boxes.append(np.s_[max(y - r, 0) : y + r, max(x - r, 0) : x + r])
    a = np.stack(
        [cv.resize(im[box], (size, size)) for im, box in zip(ims, boxes)]
    ).astype("f")
    a -= np.array([0.485, 0.456, 0.406]) * 255
    a /= np.array([0.229, 0.224, 0.225]) * 255
    pp = fn(a)
    masks = list(workers.map(refine, ims, boxes, pp))
    if validate:
        for mask, box in zip(masks, boxes):
            roi = mask[box]
            fg = roi >= 128
            if (
                fg.mean() < 0.002
                or fg.mean() > 0.94
                or fg[[0, -1]].any()
                or fg[:, [0, -1]].any()
            ):
                raise ValueError("Empty or clipped GPU silhouette")
    return masks
