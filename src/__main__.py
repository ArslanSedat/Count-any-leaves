from pathlib import Path
from .draw import draw
from .masks import to_sparse
from .pipeline import LeafCounter

import cv2
import numpy as np
import argparse
import csv
import time

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
PLANT_COLS = ["image", "plant", "leaves", "x0", "y0", "x1", "y1", "plant_score", "plant_type", "seconds", "error"]
LEAF_COLS = ["image", "plant", "leaf", "area_px", "score"]

def list_images(inputs):
    out = []
    for p in map(Path, inputs):
        out += [p] if p.is_file() else sorted(f for f in p.iterdir() if f.suffix.lower() in EXTS)
    return out

def given_plants(path, shape, args):
    h, w = shape
    if args.one_plant:
        return [(((0, 0, w, h), np.ones((h, w), bool)), 1.0)]
    if not args.masks:
        return None
    for f in sorted(Path(args.masks).glob(f"{path.stem}.*")):
        m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0
            return [(to_sparse(m), 1.0)] if m.any() else []
    raise FileNotFoundError(f"no plant mask for {path.name} in {args.masks}")

def main():
    p = argparse.ArgumentParser(description="Find every plant in a photo and segment each of its leaves.")
    p.add_argument("--input", nargs="+", default=["data"], help="images or folders")
    p.add_argument("--output", default="results")
    p.add_argument("--models", default="models", help="folder of the ONNX models")
    p.add_argument("--one-plant", action="store_true", help="the whole image is one plant")
    p.add_argument("--masks", help="folder of plant masks, same name as the image, white = plant")
    args = p.parse_args()
    images = list_images(args.input)
    if not images:
        print(f"No image in {' '.join(args.input)}")
        return 1
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    counter = LeafCounter(args.models)
    print(f"{len(images)} image(s), {counter.device}", flush=True)
    plants, leaves = [], []
    for path in images:
        t0 = time.perf_counter()
        try:
            img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            res = counter(img, given_plants(path, img.shape[:2], args))
        except Exception as e:
            print(f"{path.name} : error, {e}", flush=True)
            plants.append([path.name] + [""] * (len(PLANT_COLS) - 2) + [str(e)])
            continue
        cv2.imwrite(str(out / f"{path.stem}_leaves.jpg"), draw(img, res.labels, res.plants),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out / f"{path.stem}_labels.png"), res.labels)
        dt = round(time.perf_counter() - t0, 1)
        areas = np.bincount(res.labels.ravel(), minlength=len(res.leaves) + 1)
        plants += [[path.name, q["id"], q["leaves"], *q["box"], round(q["score"], 3), q["type"], dt, ""]
                   for q in res.plants]
        leaves += [[path.name, f["plant"], f["id"], int(areas[f["id"]]), round(f["score"], 3)] for f in res.leaves]
        print(f"{path.name} : {len(res.plants)} plant(s), {len(res.leaves)} leaves ({dt} s)", flush=True)
    for name, cols, rows in [("plants.csv", PLANT_COLS, plants), ("leaves.csv", LEAF_COLS, leaves)]:
        with open(out / name, "w", newline="") as f:
            csv.writer(f).writerows([cols, *rows])
    print(f"Results in {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())