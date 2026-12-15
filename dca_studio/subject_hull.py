"""Low-resolution visual hull from calibrated cameras and rough masks."""
import cv2 as cv
import numpy as np


def hull_masks(poses, masks, center):
    """Vote in a cube around the subject, then project supported voxels."""
    valid = [(p,m) for p,m in zip(poses,masks) if m is not None]
    if center is None or len(valid) < 4:
        return masks
    spans = []
    for (_, R, eye, (w,h,fx,fy,*_), _), m in valid:
        depth = R[2] @ (center-eye)
        if depth > 0:
            _,_,bw,bh = cv.boundingRect(m)
            spans.append(depth * max(bw*w/m.shape[1]/fx, bh*h/m.shape[0]/fy))
    if len(spans) < 4:
        return masks
    axis = np.linspace(-.75,.75,48,dtype=np.float32) * np.float32(np.median(spans))
    grid = np.stack(np.meshgrid(axis,axis,axis)).reshape(3,-1)

    def pixels(pose, shape, points):
        _, R, eye, (w,h,fx,fy,cx,cy), _ = pose
        rows,cols = shape
        x,y,z = R.astype('f') @ points + (R @ (center-eye)).astype('f')[:,None]
        ahead = z > 0
        z[~ahead] = 1
        u = (fx*x/z + cx)*(cols/w)
        v = (fy*y/z + cy)*(rows/h)
        ok = ahead & (u>=0) & (u<cols) & (v>=0) & (v<rows)
        return ok, (v[ok].astype(int), u[ok].astype(int))

    votes = np.zeros(grid.shape[1],np.int32)
    for pose,m in valid:
        ok, uv = pixels(pose,m.shape,grid)
        votes[ok] += m[uv] >= 128
    body = grid[:,votes >= .69*len(valid)]
    if body.shape[1] < 30:
        return masks
    result = []
    for pose,m in zip(poses,masks):
        if m is None:
            result.append(None)
            continue
        prior = np.zeros_like(m)
        _, uv = pixels(pose,m.shape,body)
        prior[uv] = 255
        prior = cv.morphologyEx(prior,cv.MORPH_CLOSE,np.ones((5,5),'uint8'))
        # A projected hull can extend past the outline in a particular view.
        prior = cv.bitwise_and(prior, cv.dilate(m,np.ones((9,9),'uint8')))
        result.append(prior if cv.countNonZero(prior) > .001*m.size else m)
    return result
