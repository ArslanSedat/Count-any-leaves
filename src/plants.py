from .masks import clean_plants, dedupe, inside, iou, overlap, paint

import cv2
import numpy as np

MIN_PLANT = 0.5
MIN_LEAF = 0.4
TILE_SCORE = 0.3
MIN_PX = 20
MARGIN = 0.1

def find_plants(img, sam):
    h, w = img.shape[:2]
    whole = sam.search(img, 1, ["plant"], MIN_PLANT)
    tiles = sam.search(img, 2, ["plant", "leaf", "dead leaf"], TILE_SCORE)
    found = whole["plant"] + [(m, s) for m, s in tiles["plant"] if s >= MIN_PLANT]
    plants = [found[i] for i in clean_plants([m for m, _ in found], [s for _, s in found])]
    taken = np.zeros((h, w), bool)
    for (x0, y0, x1, y1), _ in [m for m, _ in plants]:
        d = int(MARGIN * max(x1 - x0, y1 - y0))
        taken[max(0, y0 - d) : y1 + d, max(0, x0 - d) : x1 + d] = True

    # leaves outside every plant are grouped into new plants
    def loose(found):
        return [(m, s) for m, s in alive(found) if np.count_nonzero(m[1]) >= MIN_PX and inside(m, taken) < 0.5]
    
    leaves = loose(tiles)
    if len(leaves) >= 5:
        leaves += loose(sam.search(img, 3, ["leaf", "dead leaf"], TILE_SCORE))
    leaves.sort(key=lambda f: -f[1])
    leaves = [leaves[i] for i in dedupe([m for m, _ in leaves])]
    regions = plants + group_leaves(leaves, h, w)
    return regions or [(((0, 0, w, h), np.ones((h, w), bool)), 0.0)]

def alive(found):
    dead = found["dead leaf"]
    return [(m, s) for m, s in found["leaf"]
            if s >= MIN_LEAF and not any(iou(m, d) > 0.5 and ds >= 0.8 * s for d, ds in dead)]

def group_leaves(leaves, h, w):
    if not leaves:
        return []
    r = max(3, int(0.01 * max(h, w))) | 1
    kernel = np.ones((r, r), np.uint8)
    grown = []
    for ((x0, y0, x1, y1), seg), _ in leaves:
        c = np.zeros((y1 - y0 + 2 * r, x1 - x0 + 2 * r), np.uint8)
        c[r : r + seg.shape[0], r : r + seg.shape[1]] = seg
        grown.append(((x0 - r, y0 - r, x1 + r, y1 + r), cv2.dilate(c, kernel) > 0))
    parent = list(range(len(leaves)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(leaves)):
        for j in range(i + 1, len(leaves)):
            if overlap(grown[i], grown[j]):
                parent[root(i)] = root(j)
    groups = {}
    for i, leaf in enumerate(leaves):
        groups.setdefault(root(i), []).append(leaf)
    plants = []
    for g in sorted(groups.values(), key=len, reverse=True):
        if len(g) < 2:
            continue
        x0, y0 = min(m[0][0] for m, _ in g), min(m[0][1] for m, _ in g)
        x1, y1 = max(m[0][2] for m, _ in g), max(m[0][3] for m, _ in g)
        seg = np.zeros((y1 - y0, x1 - x0), bool)
        for (a, b, c, d), s in [m for m, _ in g]:
            paint(seg, ((a - x0, b - y0, c - x0, d - y0), s), True)
        plants.append((((x0, y0, x1, y1), seg), 0.0))
    return plants