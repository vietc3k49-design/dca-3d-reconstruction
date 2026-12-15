"""Estimate a world-space subject center from selected silhouette masks."""
import numpy as np


def project(pose, xyz):
    """Return normalized image coordinates, leaving off-image values unclipped."""
    _, R, eye, (w, h, fx, fy, cx, cy), _ = pose
    x, y, z = R @ (np.asarray(xyz) - eye)
    if z <= 0:
        return None
    return float((fx * x / z + cx) / w), float((fy * y / z + cy) / h)


def _centroid(mask):
    if mask is None:
        return None
    y, x = np.nonzero(mask >= 128)
    if not x.size:
        return None
    h, w = mask.shape
    return (x.mean() + .5) / w, (y.mean() + .5) / h


def focus(poses, masks, point=None):
    """Fit rays through selected components. Return None for ambiguous depth.

    The first mask already represents the clicked component. Use its center
    rather than the clicked surface point, which may be far from that center.
    """
    origins, directions = [], []
    for i, (pose, mask) in enumerate(zip(poses, masks, strict=True)):
        uv = _centroid(mask)
        if uv is None and i == 0:
            uv = point
        if uv is None:
            continue
        _, R, eye, (w, h, fx, fy, cx, cy), _ = pose
        ray = R.T @ [(uv[0] * w - cx) / fx, (uv[1] * h - cy) / fy, 1.]
        directions.append(ray / np.linalg.norm(ray))
        origins.append(eye)
    if len(origins) < 2:
        return None
    eyes, rays = np.asarray(origins), np.asarray(directions)
    # Work relative to the first camera for large world-coordinate offsets.
    origin = eyes[0]
    eyes = eyes - origin
    # Orthogonal projections onto planes normal to each sight line.
    P = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    rhs = (P @ eyes[..., None])[..., 0]

    # At most 50 photos: test every nonparallel pair deterministically.
    i, j = np.triu_indices(len(eyes), 1)
    valid = np.linalg.norm(np.cross(rays[i], rays[j]), axis=1) > 1e-4
    valid &= np.any(eyes[i] != eyes[j], axis=1)
    i, j = i[valid], j[valid]
    if not i.size:
        return None
    candidates = np.linalg.solve(P[i] + P[j], (rhs[i] + rhs[j])[..., None])[..., 0]

    def support(centers):
        delta = centers[:, None, :] - eyes
        depth = (delta * rays).sum(axis=2)
        distance = np.linalg.norm(delta - depth[..., None] * rays, axis=2)
        # Gate by angle, independent of scene units and distance to camera.
        residual = np.arctan2(distance, depth)
        good = (depth > 0) & (residual < .06)
        return good, residual

    good, residual = support(candidates)
    viable = good.sum(1) >= 2
    if point is not None:
        viable &= good[:, 0]
    if not viable.any():
        return None
    score = np.where(good, 1 - (residual / .06)**2, 0.).sum(1)
    keep = good[np.argmax(np.where(viable, score, -1.))]
    for _ in range(4):
        center, _, rank, _ = np.linalg.lstsq(P[keep].sum(0), rhs[keep].sum(0), rcond=1e-9)
        if rank < 3:
            return None
        updated = support(center[None])[0][0]
        if updated.sum() < 2 or (point is not None and not updated[0]):
            return None
        if np.array_equal(keep, updated):
            return origin + center
        keep = updated
    return origin + center
