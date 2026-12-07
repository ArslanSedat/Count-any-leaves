from PIL import Image
from .runtime import run_options, session

import numpy as np

LEAF_LABELS = ["a single leaf", "a pine needle", "a blade of grass", "a succulent leaf", "a leaflet of a compound leaf"]
OTHER_LABELS = ["a plant stem", "a flower", "a stone", "bare soil", "a plastic pot", 
                "a whole plant with many leaves", 
                "a cluster of several leaves", "a dead brown leaf", "the background"
                ]
GROUPS = ("a whole plant with many leaves", "a cluster of several leaves")
PLANT_TYPES = {
    "rosette": ["Arabidopsis thaliana", "Plantago major", "Taraxacum officinale", "Beta vulgaris",
                "Plantago lanceolata", "Capsella bursa-pastoris"],
    "succulent": ["Echeveria", "Sempervivum tectorum", "Agave", "Aloe vera", "Graptopetalum", "Crassula"],
    "lithops": ["Lithops", "Conophytum"],
    "grass": ["Poaceae", "Triticum aestivum", "Zea mays", "Lolium perenne", "Allium cepa", "Cyperus"],
    "conifer": ["Pinus sylvestris", "Picea abies", "Taxus baccata", "Abies alba", "Juniperus communis"],
    "fern": ["Pteridium aquilinum", "Dryopteris filix-mas", "Polypodium vulgare", "Nephrolepis exaltata"],
    "cactus": ["Opuntia", "Mammillaria", "Echinocactus grusonii"],
    "herb": ["Chenopodium album", "Amaranthus retroflexus", "Solanum tuberosum", "Helianthus annuus",
             "Cucurbita pepo", "Pisum sativum", "Vicia faba", "Papaver rhoeas", "Datura stramonium",
             "Sonchus oleraceus", "Clinopodium", "Geranium", "Sinapis arvensis", "Fumaria officinalis",
             "Spergula arvensis", "Trifolium repens"]
             }
TAXA = [t for taxa in PLANT_TYPES.values() for t in taxa]
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

def load_texts(path, labels):
    data = np.load(path)
    assert list(data["labels"]) == list(labels), f"{path} does not match the labels, run tools/export_onnx.py"
    return data["embeds"]

def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

class LeafJudge:
    size = 384

    def __init__(self, models):
        self.enc = session(models / "siglip2_image.onnx")
        self.labels = LEAF_LABELS + OTHER_LABELS
        self.texts = load_texts(models / "siglip2_labels.npz", self.labels)
        self.opts = run_options(self.enc)

    @staticmethod
    def thumb(img, m, margin=0.25):
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        d = int(margin * max(y1 - y0, x1 - x0)) + 2
        y0, x0, y1, x1 = max(0, y0 - d), max(0, x0 - d), min(img.shape[0], y1 + d), min(img.shape[1], x1 + d)
        c = img[y0:y1, x0:x1].astype(np.float32)
        c = np.where(m[y0:y1, x0:x1, None], c, 0.35 * c + 0.65 * 128)
        return Image.fromarray(c.astype(np.uint8))

    def pixels(self, im):
        x = np.asarray(im.resize((self.size, self.size), Image.BILINEAR), np.float32) / 255
        return ((x - 0.5) / 0.5).transpose(2, 0, 1)

    def __call__(self, img, masks, batch=16):
        if not masks:
            return np.zeros(0), []
        probs, best = [], []
        for i in range(0, len(masks), batch):
            x = np.stack([self.pixels(self.thumb(img, m)) for m in masks[i : i + batch]])
            e = self.enc.run(None, {"pixel_values": x}, self.opts)[0]
            p = softmax(100 * norm(e) @ self.texts.T)
            probs += list(p[:, : len(LEAF_LABELS)].sum(1))
            best += [self.labels[j] for j in p.argmax(1)]
        return np.array(probs), best

class PlantClassifier:
    size = 224

    def __init__(self, models):
        self.enc = session(models / "bioclip2_image.onnx")
        self.texts = load_texts(models / "bioclip2_taxa.npz", TAXA)
        self.types = [t for t, taxa in PLANT_TYPES.items() for _ in taxa]
        self.opts = run_options(self.enc)

    def pixels(self, img):
        im = Image.fromarray(img)
        w, h = im.size
        s = self.size / min(w, h)
        im = im.resize((max(self.size, int(w * s)), max(self.size, int(h * s))), Image.BICUBIC)
        w, h = im.size
        x0, y0 = int(round((w - self.size) / 2)), int(round((h - self.size) / 2))
        x = np.asarray(im.crop((x0, y0, x0 + self.size, y0 + self.size)), np.float32) / 255
        return ((x - MEAN) / STD).transpose(2, 0, 1)

    def __call__(self, img):
        e = self.enc.run(None, {"pixel_values": self.pixels(img)[None]}, self.opts)[0]
        p = softmax(100 * norm(e) @ self.texts.T)[0]
        scores = {}
        for t, pi in zip(self.types, p):
            scores[t] = scores.get(t, 0.0) + pi
        best = max(scores, key=scores.get)
        return best, float(scores[best]), TAXA[int(p.argmax())]