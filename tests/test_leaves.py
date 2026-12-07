from countanyleaves.leaves import LeafFinder, cleanup
from countanyleaves.masks import to_sparse
from countanyleaves.plants import group_leaves

import numpy as np

def disk(cy, cx, r, shape=(120, 120)):
    y, x = np.ogrid[: shape[0], : shape[1]]
    return (y - cy) ** 2 + (x - cx) ** 2 <= r**2

LEAVES = [disk(40, 40, 18), disk(40, 80, 18), disk(80, 40, 18), disk(80, 80, 18)]
PLANT = disk(60, 60, 48)
CENTER = disk(60, 60, 18)
CROP, ZONE = np.zeros((120, 120, 3), np.uint8), np.ones((120, 120), bool)

class FakeSam:
    def __init__(self, masks):
        self.masks = masks

    def encode(self, img):
        pass

    def find(self, prompt, min_score):
        found = [(m, s) for m, s in self.masks if s >= min_score]
        return [m for m, _ in found], np.array([s for _, s in found])

def finder(masks, prob=0.9, label="a single leaf"):
    def judge(img, ms):
        return np.full(len(ms), prob), [label] * len(ms)
    return LeafFinder(FakeSam(masks), judge, lambda img: ("herb", 0.9, "Vicia faba"))

def test_whole_plant_removed_before_its_leaves():
    out = cleanup([(PLANT, 0.95)] + [(m, 0.8) for m in LEAVES])
    assert len(out) == 4 and not any(m is PLANT for m, _ in out)

def test_duplicates_and_pieces():
    leaf = LEAVES[0]
    out = cleanup([(leaf, 0.9), (leaf.copy(), 0.8), (disk(40, 40, 6), 0.7)])
    assert len(out) == 1 and out[0][0] is leaf

def test_leaf_seen_in_every_view():
    leaves, info = finder([(CENTER, 0.9)])(CROP, ZONE)
    assert len(leaves) == 1 and leaves[0][1] == 0.9 and info["type"] == "herb"

def test_min_score():
    assert finder([(CENTER, 0.42)])(CROP, ZONE)[0] == []

def test_siglip_rejects():
    assert finder([(CENTER, 0.9)], prob=0.05, label="a stone")(CROP, ZONE)[0] == []

def test_group_leaves():
    a, b, far = disk(40, 40, 10), disk(40, 61, 10), disk(100, 100, 8)
    plants = group_leaves([(to_sparse(m), 0.9) for m in (a, b, far)], 120, 120)
    assert len(plants) == 1 and plants[0][0][1].sum() == (a | b).sum()