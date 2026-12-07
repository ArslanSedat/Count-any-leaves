from tokenizers import Tokenizer
from .masks import to_sparse
from .runtime import run_options, session

import cv2
import numpy as np

SIZE = 1008

class Sam3:
    def __init__(self, models):
        self.image = session(models / "sam3_image.onnx")
        self.text = session(models / "sam3_text.onnx", gpu=False)
        self.decoder = session(models / "sam3_decoder.onnx")
        self.device = self.image.get_providers()[0]
        tok = Tokenizer.from_str(self.text.get_modelmeta().custom_metadata_map["tokenizer"])
        tok.enable_padding(pad_id=tok.token_to_id("<|endoftext|>"), length=32)
        tok.enable_truncation(32)
        self.tok = tok
        self.inputs = {i.name for i in self.decoder.get_inputs()}
        self.cache = {}
        self.opts = run_options(self.image)

    def encode(self, img):
        x = cv2.resize(img, (SIZE, SIZE)).astype(np.float32) / 127.5 - 1
        self.feats = self.image.run(None, {"pixel_values": x.transpose(2, 0, 1)[None]}, self.opts)
        self.size = img.shape[:2]

    def prompt(self, text):
        if text not in self.cache:
            e = self.tok.encode(text)
            ids, mask = np.array([e.ids], np.int64), np.array([e.attention_mask], np.int64)
            self.cache[text] = self.text.run(None, {"input_ids": ids, "attention_mask": mask})[0], mask
        return self.cache[text]

    def find(self, text, min_score=0.5):
        emb, mask = self.prompt(text)
        f = self.feats
        feed = {
            "fpn_hidden_state_0": f[0], "fpn_hidden_state_1": f[1], "fpn_hidden_state_2": f[2],
            "fpn_position_encoding_0": f[4], "fpn_position_encoding_1": f[5], "fpn_position_encoding_2": f[6],
            "text_features": emb, "attention_mask": mask
            }
        masks, _, logits = self.decoder.run(None, {k: v for k, v in feed.items() if k in self.inputs}, self.opts)
        scores = 1 / (1 + np.exp(-logits[0]))
        keep = np.flatnonzero(scores >= min_score)
        keep = keep[np.argsort(-scores[keep])]
        h, w = self.size
        return [cv2.resize(masks[0, i], (w, h)) > 0 for i in keep], scores[keep]

    def search(self, img, n, prompts, min_score=0.4):
        h, w = img.shape[:2]
        th, tw = (h, w) if n == 1 else (min(h, int(1.3 * h / n)), min(w, int(1.3 * w / n)))
        found = {p: [] for p in prompts}
        for y0 in np.linspace(0, h - th, n).astype(int):
            for x0 in np.linspace(0, w - tw, n).astype(int):
                y1, x1 = y0 + th, x0 + tw
                self.encode(img[y0:y1, x0:x1])
                for p in prompts:
                    for m, s in zip(*self.find(p, min_score)):
                        cut = (m[0].any() and y0 > 0) or (m[-1].any() and y1 < h) \
                            or (m[:, 0].any() and x0 > 0) or (m[:, -1].any() and x1 < w)
                        if m.any() and not cut:
                            found[p].append((to_sparse(m, x0, y0), s))
        return found