from countanyleaves.masks import bbox, clean_plants, clip, dedupe, inside, iou, overlap, paint, to_sparse

import numpy as np

def disk(cy, cx, r, shape=(100, 100)):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return (y - cy) ** 2 + (x - cx) ** 2 <= r**2

def test_bbox_and_sparse():
    m = np.zeros((10, 20), bool)
    m[2:5, 3:9] = True
    assert bbox(m) == (3, 2, 9, 5)
    box, seg = to_sparse(m, 10, 100)
    assert box == (13, 102, 19, 105) and seg.all()

def test_overlap_and_paint():
    a, b = to_sparse(disk(30, 30, 10)), to_sparse(disk(30, 40, 10))
    assert overlap(a, b) == (disk(30, 30, 10) & disk(30, 40, 10)).sum()
    canvas = np.zeros((100, 100), np.uint8)
    paint(canvas, a, 7)
    assert (canvas == 7).sum() == disk(30, 30, 10).sum()

def test_clip_past_border():
    m = ((5, 3, 12, 11), np.ones((8, 7), bool))
    (x0, y0, x1, y1), seg = clip(m, 10, 10)
    assert (x0, y0, x1, y1) == (5, 3, 10, 10) and seg.shape == (7, 5)
    assert inside(((x0, y0, x1, y1), seg), np.ones((10, 10), bool)) == 1.0

def test_dedupe():
    a, b = disk(30, 30, 12), disk(70, 70, 12)
    masks = [to_sparse(m) for m in (a, b, a.copy(), disk(70, 70, 5), disk(30, 50, 6))]
    assert dedupe(masks) == [0, 1, 4]

def test_clean_plants():
    a, b = disk(30, 30, 12), disk(70, 70, 12)
    group = a | b | disk(50, 50, 20)
    masks = [to_sparse(m) for m in (group, a, b, disk(30, 30, 4))]
    assert sorted(clean_plants(masks, [0.9, 0.8, 0.8, 0.7])) == [1, 2]
    assert iou(masks[1], masks[1]) == 1