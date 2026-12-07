import cv2
import numpy as np

def bbox(m):
    ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    return xs[0], ys[0], xs[-1] + 1, ys[-1] + 1

def to_sparse(m, dx=0, dy=0, scale=1.0):
    x0, y0, x1, y1 = bbox(m)
    seg = m[y0:y1, x0:x1]
    if scale != 1.0:
        w, h = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
        seg = cv2.resize(seg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        x0, y0 = round(x0 * scale), round(y0 * scale)
    return (x0 + dx, y0 + dy, x0 + dx + seg.shape[1], y0 + dy + seg.shape[0]), seg

def clip(m, h, w):
    (x0, y0, x1, y1), seg = m
    a, b, c, d = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if c <= a or d <= b:
        return (0, 0, 0, 0), np.zeros((0, 0), bool)
    return (a, b, c, d), seg[b - y0 : d - y0, a - x0 : c - x0]

def area(m):
    return int(np.count_nonzero(m[1]))

def overlap(a, b):
    (ax, ay, _, _), sa = a
    (bx, by, _, _), sb = b
    x0, y0 = max(a[0][0], b[0][0]), max(a[0][1], b[0][1])
    x1, y1 = min(a[0][2], b[0][2]), min(a[0][3], b[0][3])
    if x0 >= x1 or y0 >= y1:
        return 0
    return int(np.count_nonzero(sa[y0 - ay : y1 - ay, x0 - ax : x1 - ax] & sb[y0 - by : y1 - by, x0 - bx : x1 - bx]))

def iou(a, b):
    n = overlap(a, b)
    return n / max(1, area(a) + area(b) - n)

def inside(m, region):
    (x0, y0, x1, y1), seg = m
    return np.count_nonzero(seg & region[y0:y1, x0:x1]) / max(1, area(m))

def paint(canvas, m, v):
    (x0, y0, x1, y1), seg = m
    a, b, c, d = max(0, x0), max(0, y0), min(canvas.shape[1], x1), min(canvas.shape[0], y1)
    if a < c and b < d:
        canvas[b:d, a:c][seg[b - y0 : d - y0, a - x0 : c - x0]] = v

def dedupe(masks, max_iou=0.5, max_in=0.8):
    sizes = [area(m) for m in masks]
    keep = []
    for i, m in enumerate(masks):
        for k in keep:
            n = overlap(m, masks[k])
            if n / max(1, sizes[i] + sizes[k] - n) > max_iou or n / max(1, sizes[i]) > max_in:
                break
        else:
            keep.append(i)
    return keep

def box_area(b):
    return (b[2] - b[0]) * (b[3] - b[1])

def box_overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

def clean_plants(masks, scores):
    boxes = [m[0] for m in masks]
    keep = []
    for i in np.argsort(scores)[::-1]:
        if all(iou(masks[i], masks[k]) <= 0.5 for k in keep):
            keep.append(i)
    def contains(big, small):
        a, b = boxes[big], boxes[small]
        return box_overlap(b, a) / box_area(b) > 0.8 and box_area(a) > box_area(b)
    groups = set()
    for i in keep:
        parts = [k for k in keep if k != i and contains(i, k)]
        if len(parts) < 2:
            continue
        (x0, y0, _, _), seg = masks[i]
        cover = np.zeros(seg.shape, bool)
        for k in parts:
            (a, b, c, d), s = masks[k]
            paint(cover, ((a - x0, b - y0, c - x0, d - y0), s), True)
        if np.count_nonzero(cover & seg) >= 0.4 * area(masks[i]):
            groups.add(i)
    keep = [i for i in keep if i not in groups]
    return [i for i in keep if not any(contains(k, i) for k in keep if k != i)]