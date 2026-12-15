"""Reuse one centered silhouette across calibrated views, without neural inference."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2 as cv
import numpy as np

from subject_center import focus, project


def thumbnail(path):
    data = np.fromfile(path, dtype=np.uint8)
    jpeg = path.suffix.lower() in ('.jpg', '.jpeg')
    flags = cv.IMREAD_UNCHANGED
    if jpeg:
        flags = cv.IMREAD_REDUCED_COLOR_8 | cv.IMREAD_IGNORE_ORIENTATION
    image = cv.imdecode(data, flags)
    if image is None:
        raise RuntimeError(f'Không đọc được ảnh {path.name}.')
    h, w = image.shape[:2]
    ratio = min(1, 256 / max(w, h))
    original = image.ndim == 3 and image.shape[2] == 4 and image[:,:,3].min() < 255
    small = cv.resize(image, (max(1,round(w*ratio)), max(1,round(h*ratio))),
                      interpolation=cv.INTER_AREA)
    if original:
        return None, small[:,:,3].copy()
    return cv.cvtColor(small, cv.COLOR_GRAY2RGB if small.ndim == 2 else cv.COLOR_BGR2RGB), None


def _scale(pose, center, shape):
    _, rot, eye, (w,h,fx,fy,*_), _ = pose
    depth = rot[2] @ (center-eye)
    if depth <= 0:
        return None
    return np.array([fx*shape[1]/w, fy*shape[0]/h]) / depth


def _match(rgb, uv, template, size, level):
    rows, cols = rgb.shape[:2]
    w, h = map(round, size)
    if min(w,h) < 5 or w > cols or h > rows:
        return None
    pad = max(6, round(.05*max(rows,cols)))
    x = int(np.clip(round(uv[0]*cols)-w//2-pad, 0, max(0,cols-w-2*pad)))
    y = int(np.clip(round(uv[1]*rows)-h//2-pad, 0, max(0,rows-h-2*pad)))
    gray = cv.cvtColor(rgb[y:y+h+2*pad,x:x+w+2*pad],cv.COLOR_RGB2GRAY)
    _, binary = cv.threshold(cv.GaussianBlur(gray,(3,3),0),0,255,cv.THRESH_OTSU)
    if level < gray.mean():
        binary = 255-binary
    shape = cv.resize(template,(w,h))
    scores = cv.matchTemplate(binary,shape,cv.TM_CCORR_NORMED)
    yy,xx = np.ogrid[:scores.shape[0],:scores.shape[1]]
    distance = (xx+x+w/2-uv[0]*cols)**2 + (yy+y+h/2-uv[1]*rows)**2
    _,_,_,(dx,dy) = cv.minMaxLoc(scores - .15*distance/(pad*pad))
    if scores[dy,dx] < .55:
        return None
    prior = np.zeros_like(gray)
    prior[dy:dy+h,dx:dx+w] = (shape>=128).astype(np.uint8)*255
    fg = cv.bitwise_and(binary,cv.dilate(prior,np.ones((3,3),'uint8')))
    fg |= cv.erode(prior,np.ones((11,11),'uint8'))
    # Remove thin bridges to clutter and close small gaps caused by highlights.
    r = max(1, round(.065*min(w,h)))
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1))
    fg = cv.morphologyEx(fg,cv.MORPH_OPEN,kernel)
    fg = cv.morphologyEx(fg,cv.MORPH_CLOSE,kernel)
    contours = cv.findContours(fg,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return None
    out = np.zeros((rows,cols),'uint8')
    cv.drawContours(out,[max(contours,key=cv.contourArea)],0,255,-1,offset=(x,y))
    return out


def detect(poses, files, grab):
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        inputs = list(pool.map(thumbnail,files))
    ready = perf_counter()
    originals = [alpha is not None for _,alpha in inputs]
    center = focus(poses,[np.full((1,1),255,'uint8')]*len(poses))
    masks, timings = [], []
    template = scale = level = None
    fallback = 0
    for pose,(rgb,alpha) in zip(poses,inputs,strict=True):
        if alpha is not None:
            masks.append(alpha)
            continue
        t = perf_counter()
        uv = project(pose,center) if center is not None else None
        current = _scale(pose,center,rgb.shape) if uv is not None else None
        mask = None
        if template is not None and current is not None and all(0 <= v <= 1 for v in uv):
            size = np.array(template.shape[::-1]) * current / scale
            mask = _match(rgb,uv,template,size,level)
        if mask is None:
            fallback += int(bool(timings))
            cv.setRNGSeed(0)
            mask = grab(cv.GaussianBlur(rgb,(3,3),.75),(.5,.5),2)
            if mask is None:
                raise RuntimeError('Không tìm thấy vật ở giữa ảnh. Hãy thử Tự động hoặc Chọn vật.')
            if template is None and current is not None:
                # Narrow attachments in a seed would recur in every view.
                radius = cv.distanceTransform(mask,cv.DIST_L2,5).max()
                k = max(3,2*int(.78*radius)+1)
                opened = cv.morphologyEx(mask,cv.MORPH_OPEN,cv.getStructuringElement(cv.MORPH_RECT,(k,k)))
                if cv.countNonZero(opened) > .4*cv.countNonZero(mask):
                    mask = cv.bitwise_and(mask,cv.dilate(opened,np.ones((5,5),'uint8')))
                x,y,w,h = cv.boundingRect(mask)
                # Reject a side protrusion if it exceeds the typical row span.
                rows, cols = np.nonzero(mask)
                span = np.bincount(rows)
                width = np.median(span[span>0])
                if w > 1.15*width:
                    mid = np.median(cols)
                    mask[:, :max(0,round(mid-.54*width))] = 0
                    mask[:, round(mid+.54*width):] = 0
                    x,y,w,h = cv.boundingRect(mask)
                template = mask[y:y+h,x:x+w].copy()
                scale = current
                level = np.median(cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)[mask>0])
        masks.append(cv.GaussianBlur(mask,(3,3),.65))
        timings.append(1000*(perf_counter()-t))
    elapsed = (perf_counter()-ready)*1000
    rest = timings[1:]
    return masks, originals, dict(mask_read_ms=round((ready-start)*1000,2),
        mask_compute_ms=round(elapsed,2), mask_first_ms=round(timings[0] if timings else 0,2),
        mask_next_ms=round(float(np.mean(rest)),3) if rest else None,
        mask_p95_ms=round(float(np.percentile(rest,95)),3) if rest else None,
        mask_max_ms=round(max(rest),3) if rest else None, mask_fallbacks=fallback)
