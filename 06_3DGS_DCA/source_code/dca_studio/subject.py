"""Subject selection in undistorted coordinates, before Brush training."""
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from export import _poses
from subject_center import focus, project
from subject_cloud import filter_cloud


def _read(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGBA'))


def _small(rgba, limit=640):
    h, w = rgba.shape[:2]
    s = min(limit / max(h, w), 1)
    return cv.resize(rgba, (round(w*s), round(h*s)), interpolation=cv.INTER_AREA)


def _component(prob, anchor, strict=False, appearance=None, rgb=None):
    """Rank connected regions by prompt distance, area and first-view color."""
    h, w = prob.shape
    x, y = np.clip(np.rint(np.array(anchor) * [w-1, h-1]), 0, [w-1, h-1]).astype(int)
    n, labels, stats, centers = cv.connectedComponentsWithStats((prob >= 128).astype('uint8'))
    best, score = None, -np.inf
    for i in range(1, n):
        area = stats[i, cv.CC_STAT_AREA] / (w*h)
        if not .001 < area < .94:
            continue
        contains = labels[y, x] == i
        if strict and not contains:
            continue
        dx, dy = (centers[i] - [x, y]) / [w, h]
        weight = .32 * np.log(area) - 19*(dx*dx+dy*dy) + 2*contains
        if appearance is not None:
            weight -= 2 * cv.compareHist(appearance, _hist(rgb, labels == i), cv.HISTCMP_BHATTACHARYYA)
        if weight > score:
            score, best = weight, i
    if best is None:
        return None
    region = cv.dilate((labels == best).astype('uint8'), np.ones((5,5), 'uint8'))
    return prob * region


def _hist(rgb, mask):
    hist = cv.calcHist([np.ascontiguousarray(rgb)], [0,1,2], mask.astype('uint8'),
                       [8,8,8], [0,256]*3)
    return cv.normalize(hist, None, 1., 0., cv.NORM_L1)


def _grab(rgb, anchor, iterations=4):
    """Fallback for a missed salient object. Seed the chosen pixel and border."""
    h, w = rgb.shape[:2]
    x, y = np.clip(np.array(anchor)*[w,h], 0, [w-1,h-1]).astype(int)
    r = min(h,w)
    seeds = np.zeros((h,w), 'uint8')
    cv.circle(seeds, (x,y), round(.39*r), cv.GC_PR_BGD, -1)
    cv.circle(seeds, (x,y), round(.14*r), cv.GC_PR_FGD, -1)
    cv.circle(seeds, (x,y), max(2, round(.025*r)), cv.GC_FGD, -1)
    cv.grabCut(np.ascontiguousarray(rgb), seeds, None, None, None, iterations, cv.GC_INIT_WITH_MASK)
    return _component((seeds % 2)*255, anchor, strict=True)


def _refine(rgb, mask, fast=False):
    """Refine uncertain edge pixels without including distant distractions."""
    fg = (mask >= 128).astype('uint8')
    size = 29 if fast else 9
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size,size))
    seeds = np.where(fg, cv.GC_PR_FGD, cv.GC_PR_BGD).astype('uint8')
    seeds[cv.dilate(fg, kernel) == 0] = cv.GC_BGD
    core = cv.erode(fg, kernel)
    if core.any() and not fg.all():
        seeds[core > 0] = cv.GC_FGD
        cv.grabCut(np.ascontiguousarray(rgb), seeds, None, None, None, 1 if fast else 2, cv.GC_INIT_WITH_MASK)
        fg = seeds % 2
        if fast:
            # Suppress detached clutter while retaining the largest region.
            _, labels, stats, _ = cv.connectedComponentsWithStats(fg)
            if len(stats)>1:
                fg = (labels == 1 + np.argmax(stats[1:,cv.CC_STAT_AREA])).astype('uint8')
    return cv.GaussianBlur(fg*255, (3,3), .65)


def _detail(rgba, mask, anchor, predict, fast=False):
    # Second pass at object scale. The first pass often loses fine details
    # on phone photos where the subject covers only a few percent of the frame.
    h,w = rgba.shape[:2]
    mh,mw = mask.shape
    x,y,bw,bh = cv.boundingRect((mask>=128).astype('uint8'))
    radius = int(.88*max(bw*w/mw,bh*h/mh))
    cx,cy = int((x+bw/2)*w/mw),int((y+bh/2)*h/mh)
    x0,y0,x1,y1 = max(0,cx-radius),max(0,cy-radius),min(w,cx+radius),min(h,cy+radius)
    patch = _small(rgba[y0:y1,x0:x1], 288 if fast else 640)[:,:,:3]
    shape = (patch.shape[1],patch.shape[0])
    prior = cv.resize(cv.resize(mask,(w,h))[y0:y1,x0:x1],shape)
    if predict and radius < max(h,w)*.5:
        uv = ((anchor[0]*w-x0)/(x1-x0),(anchor[1]*h-y0)/(y1-y0)) if anchor else (.5,.5)
        if not all(0 <= t <= 1 for t in uv):
            uv = (.5,.5)
        p = _component((predict(patch)*255).astype('uint8'), uv)
        if p is not None:
            a,b = p>=128,prior>=128
            if (a&b).sum() > .45*(a|b).sum():
                prior = p
    result = np.zeros((h,w),'uint8')
    result[y0:y1,x0:x1] = cv.resize(_refine(patch, prior, fast), (x1-x0,y1-y0))
    return result


def _montage(root, tiles):
    sheet = Image.new('RGB', (6*168, ((len(tiles)+5)//6)*180), '#192535')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i%6)*168, (i//6)*180))
    sheet.save(root/'masks.jpg', quality=92)


def _tile(rgba, name):
    photo = Image.fromarray(rgba)
    photo = photo.crop(photo.getchannel('A').getbbox())
    photo.thumbnail((152,150))
    tile = Image.new('RGB', (168,180), '#cedde3')
    tile.paste(photo, ((168-photo.width)//2,(156-photo.height)//2), photo.getchannel('A'))
    ImageDraw.Draw(tile).text((8,158), name, fill='#142434')
    return tile


def _correct_point(root, pose, point):
    """Map a click on the original phone image to the undistorted pinhole."""
    import struct
    from reconstruct import _best_model
    model = _best_model(root/'sfm/models')[2]
    with (model/'cameras.bin').open('rb') as f:
        if struct.unpack('<Q', f.read(8))[0] != 1:
            return point  # Per-image cameras use SIMPLE_PINHOLE.
        _, kind, w, h = struct.unpack('<iiQQ', f.read(24))
        if kind != 2:
            return point
        focal, cx, cy, k = struct.unpack('<4d', f.read(32))
    distorted = (np.asarray(point)*[w,h] - [cx,cy])/focal
    ray = distorted
    for _ in range(10):
        ray = distorted / max(.01, 1 + k * (ray @ ray))
    w,h,fx,fy,cx,cy = pose[3]
    return tuple((ray*[fx,fy]+[cx,cy])/[w,h])


def isolate(root, point, report, fast=False, reuse=False, gpu=False):
    scene = root/'scene'
    poses = _poses(scene/'sparse/0')
    files = [scene/'images'/name.decode() for name,*_ in poses]
    if point is not None and files[0].stem != '0001':
        raise RuntimeError('Ảnh đã đánh dấu chưa ghép được. Hãy chọn ảnh đầu tiên khác hoặc dùng Tự động.')
    if point is not None:
        point = _correct_point(root, poses[0], point)
        if not all(0 <= v <= 1 for v in point):
            raise RuntimeError('Điểm đã chọn nằm ngoài ảnh hiệu chỉnh. Hãy chọn gần giữa vật thể hơn.')
    stats = {}
    if gpu:
        from subject_gpu import detect_gpu
        report(40, 'AI GPU 288 · Tách nền và tinh chỉnh đường viền')
        try:
            masks, originals, stats = detect_gpu(poses, files)
        except Exception as exc:
            gpu = False
            stats['gpu_fallback'] = f'{type(exc).__name__}: {exc}'[:240]
            report(40, 'GPU không khả dụng hoặc vùng cắt không phù hợp. Chuyển sang Tự động. ' + stats['gpu_fallback'])
    if gpu:
        probs = masks
        fast = True
    elif reuse:
        from subject_template import detect
        report(40, 'Tạo mẫu vật thể và đối chiếu các góc chụp')
        masks, originals, stats = detect(poses, files, _grab)
        probs = masks
        fast = True
    else:
        probs, masks, originals, center, predict = _detect(files, poses, point, report, fast)

    def finish_view(i):
        path, pose, p, m, original = files[i], poses[i], probs[i], masks[i], originals[i]
        rgba = _read(path)
        if (reuse or gpu) and not original:
            rgba[:,:,3] = cv.resize(m,(rgba.shape[1],rgba.shape[0]))
        elif not original:
            anchor = project(pose, center) if center is not None else None
            if i == 0 and point is not None:
                anchor = point
            if anchor is not None and all(0 <= t <= 1 for t in anchor):
                candidate = _component(p, anchor, True) if p is not None else None
                if candidate is not None:
                    m = candidate
                elif m is None:
                    m = _grab(_small(rgba, 256 if fast else 640)[:,:,:3], anchor)
            else:
                anchor = None
            if m is None or np.count_nonzero(m >= 128) < .001*m.size:
                raise RuntimeError(f'Không nhận diện được vật thể ở ảnh {path.stem}. Hãy chọn điểm hoặc giữ nền.')
            rgba[:,:,3] = _detail(rgba, m, anchor, predict, fast)
        if not original:
            cv.copyTo(np.zeros_like(rgba), cv.compare(rgba[:,:,3], 0, cv.CMP_EQ), rgba)
            dest = path.with_suffix('.png')
            Image.fromarray(rgba).save(dest, compress_level=2)
            if path != dest:
                path.unlink()
        return _tile(rgba, path.stem)

    # Keep full-resolution image buffers bounded and check cancellation between batches.
    from concurrent.futures import ThreadPoolExecutor
    tiles = []
    workers = 3 if fast else 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0,len(files),workers):
            report(44 + 6*i//len(files), f'Kiểm tra mặt nạ và căn tâm {i+1}/{len(files)}')
            batch = range(i,min(i+workers,len(files)))
            tiles.extend(pool.map(finish_view,batch) if fast else map(finish_view,batch))
    _montage(root, tiles)
    kept, total = filter_cloud(scene)
    from subject_crop import crop_scene
    cropped = crop_scene(scene)
    report(50, f'Giữ {kept}/{total} điểm 3D trên vật thể, thu gọn {cropped}/{len(files)} ảnh.')
    return dict(masked=len(files), mask_total=len(files), subject_points=kept,
                scene_points=total, cropped=cropped, **stats,
                segmentation='gpu288' if gpu else 'template' if reuse else 'hull' if fast else 'u2netp' if predict else 'grabcut')


def _detect(files, poses, point, report, fast):
    predict = None
    if not fast:
        try:
            from saliency import Saliency
            predict = Saliency()
        except (ImportError, FileNotFoundError):
            predict = None
            report(40, 'Thiếu U²-NetP, đang dùng GrabCut theo điểm chọn hoặc tâm ảnh.')
    probs, masks, originals = [], [], []
    appearance = None
    for i, path in enumerate(files):
        report(40 + 4*i//len(files), f'Nhận diện chủ thể {i+1}/{len(files)}')
        if fast and path.suffix.lower() in ('.jpg', '.jpeg'):
            data = np.fromfile(path, dtype=np.uint8)
            bgr = cv.imdecode(data, cv.IMREAD_REDUCED_COLOR_4 | cv.IMREAD_IGNORE_ORIENTATION)
            a = cv.cvtColor(_small(bgr,256),cv.COLOR_BGR2RGBA)
        else:
            a = _small(_read(path), 256 if fast else 640)
        rgb = a[:,:,:3]
        original = a[:,:,3].min() < 255
        originals.append(original)
        anchor = point if point is not None and i == 0 else (.5,.5)
        if original:
            p = m = a[:,:,3].copy()
        elif fast:
            p = m = _grab(cv.GaussianBlur(rgb,(3,3),.75),anchor,2)
        else:
            p = (predict(rgb)*255).astype('uint8') if predict else np.zeros(a.shape[:2], 'uint8')
            m = _component(p, anchor, point is not None and i == 0, appearance, rgb)
            if m is None:
                p = m = _grab(rgb, anchor)
        if i == 0 and point is not None and m is not None:
            appearance = _hist(rgb, m >= 128)
        probs.append(p)
        masks.append(m)
    center = focus(poses, masks, point)
    if fast and not all(originals):
        from subject_hull import hull_masks
        masks = hull_masks(poses, masks, center)
        probs = masks
    return probs, masks, originals, center, predict
