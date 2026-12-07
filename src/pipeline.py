from dataclasses import dataclass, field
from pathlib import Path
from .clip import LeafJudge, PlantClassifier
from .leaves import LeafFinder, crop_plant
from .masks import clip, inside, paint, to_sparse
from .plants import find_plants
from .sam3 import Sam3

import numpy as np

@dataclass
class Result:
    labels: np.ndarray
    plants: list = field(default_factory=list)
    leaves: list = field(default_factory=list)

class LeafCounter:
    def __init__(self, models="models"):
        models = Path(models)
        self.sam = Sam3(models)
        self.find_leaves = LeafFinder(self.sam, LeafJudge(models), PlantClassifier(models))
        self.device = self.sam.device

    def __call__(self, img, plants=None):
        h, w = img.shape[:2]
        res = Result(np.zeros((h, w), np.uint16))
        for plant, score in plants if plants is not None else find_plants(img, self.sam):
            crop, s, (x0, y0), zone = crop_plant(img, plant)
            found, info = self.find_leaves(crop, zone)
            found = [(clip(to_sparse(m, x0, y0, 1 / s), h, w), sc) for m, sc in found]
            taken = res.labels > 0
            found = [(m, sc) for m, sc in found if m[1].any() and inside(m, taken) < 0.5]
            if found:
                self.add(res, found, plant[0], score, info)
        return res

    @staticmethod
    def add(res, found, box, score, info):
        n, pid = len(res.leaves), len(res.plants) + 1
        for i in range(len(found), 0, -1):
            paint(res.labels, found[i - 1][0], n + i)
        res.plants.append({"id": pid, "box": tuple(int(v) for v in box), "leaves": len(found),
                           "score": float(score), "type": info["type"]})
        res.leaves += [{"plant": pid, "id": n + i, "score": float(sc)} for i, (_, sc) in enumerate(found, 1)]