from .clip import GROUPS
from .masks import area, dedupe, inside, iou, paint, to_sparse
from .sam3 import SIZE

import cv2
import numpy as np

VIEWS = [
    (lambda a: a, lambda a: a),
    (lambda a: a[:, ::-1], lambda a: a[:, ::-1]),
    (lambda a: a[::-1], lambda a: a[::-1]),
    (lambda a: np.rot90(a), lambda a: np.rot90(a, -1))
    ]

SETTINGS = {
    "rosette": (["leaf"], 0.4, 3),
    "herb": (["leaf"], 0.4, 3),
    "succulent": (["leaf", "succulent leaf"], 0.35, 3),
    "lithops": (["leaf", "lithops"], 0.3, 2),
    "grass": (["grass blade", "leaf"], 0.35, 2),
    "conifer": (["pine needle", "needle", "leaf"], 0.3, 2),
    "fern": (["leaflet", "frond"], 0.35, 2),
    "cactus": (["cactus pad", "leaf"], 0.35, 2)
    }

DEFAULT = (["leaf"], 0.45, 3)
MIN_TYPE = 0.5
MIN_SCORE = 0.45
LOW_SCORE = 0.3
MIN_PX = 20
MAX_SIZE = 0.5

def crop_plant(img, plant, margin=0.1):
    h, w = img.shape[:2]
    (x0, y0, x1, y1), seg = plant
    d = int(margin * max(x1 - x0, y1 - y0))
    cx0, cy0, cx1, cy1 = max(0, x0 - d), max(0, y0 - d), min(w, x1 + d), min(h, y1 + d)
    crop = img[cy0:cy1, cx0:cx1]
    s = min(1.0, SIZE / max(crop.shape[:2]))
    if s < 1:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    k = max(3, d // 2) | 1
    zone = np.zeros((cy1 - cy0, cx1 - cx0), np.uint8)
    paint(zone, ((x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0), seg), 1)
    zone = cv2.dilate(zone, np.ones((k, k), np.uint8))
    zone = cv2.resize(zone, crop.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    return np.ascontiguousarray(crop), s, (cx0, cy0), zone

class LeafFinder:
    def __init__(self, sam, judge, classify):
        self.sam, self.judge, self.classify = sam, judge, classify

    def settings(self, crop):
        kind, conf, taxon = self.classify(crop)
        prompts, thr, views = SETTINGS[kind] if conf >= MIN_TYPE else DEFAULT
        if "leaf" not in prompts:
            prompts = ["leaf"] + prompts
        info = {"type": kind, "type_score": round(conf, 2), "taxon": taxon}
        return prompts, max(thr, MIN_SCORE), views, info

    def candidates(self, crop, prompts, thr):
        found = []
        for v, (turn, back) in enumerate(VIEWS):
            self.sam.encode(np.ascontiguousarray(turn(crop)))
            for p in prompts:
                masks, scores = self.sam.find(p, min(LOW_SCORE, thr))
                found += [(np.ascontiguousarray(back(m)), float(s), v) for m, s in zip(masks, scores)]
        found.sort(key=lambda f: -f[1])
        groups = []
        for m, s, v in found:
            if not m.any():
                continue
            sp = to_sparse(m)
            for g in groups:
                if iou(sp, g["sparse"]) > 0.5:
                    if s >= thr:
                        g["views"].add(v)
                    break
            else:
                groups.append({"mask": m, "sparse": sp, "score": s, "views": {v} if s >= thr else set()})
        return groups

    def __call__(self, crop, zone):
        prompts, thr, views, info = self.settings(crop)
        n = max(1, zone.sum())
        groups = [g for g in self.candidates(crop, prompts, thr)
                  if len(g["views"]) >= views and size_ok(g["mask"], zone)]
        probs, labels = self.judge(crop, [g["mask"] for g in groups])
        leaves = [(g["mask"], g["score"]) for g, p, lab in zip(groups, probs, labels)
                  if p >= 0.1 and not (lab in GROUPS and p < 0.5 and g["mask"].sum() > 0.3 * n)]
        return cleanup(leaves), info

def size_ok(m, zone):
    n = m.sum()
    return MIN_PX <= n <= MAX_SIZE * m.size and (m & zone).sum() >= 0.5 * n

def cleanup(found, max_iou=0.5, max_in=0.8, parts=3):
    found = [f for f in found if f[0].any()]
    # a mask holding 3 smaller leaves is the whole plant, removed first or it would remove its own leaves
    sizes = [m.sum() for m, _ in found]
    whole = set()
    for i, (m, _) in enumerate(found):
        inner = [k for k, (o, _) in enumerate(found)
                 if k != i and sizes[k] < 0.5 * sizes[i] and (o & m).sum() > 0.8 * sizes[k]]
        if len(inner) >= parts and covered(m, [found[k][0] for k in inner]):
            whole.add(i)
    found = [f for i, f in enumerate(found) if i not in whole]
    sp = [to_sparse(m) for m, _ in found]
    keep = dedupe(sp, max_iou, max_in)
    groups = set()
    for i in keep:
        inner = [k for k in keep if k < i and area(sp[k]) < area(sp[i]) and inside(sp[k], found[i][0]) > 0.8]
        if len(inner) >= 2 and covered(found[i][0], [found[k][0] for k in inner]):
            groups.add(i)
    keep = [i for i in keep if i not in groups]
    keep = [i for i in keep if not any(
        k != i and area(sp[k]) > area(sp[i]) and inside(sp[i], found[k][0]) > max_in for k in keep)]
    return [found[i] for i in keep]

def covered(m, parts):
    cover = np.zeros_like(m)
    for p in parts:
        cover |= p
    return (cover & m).sum() >= 0.5 * m.sum()