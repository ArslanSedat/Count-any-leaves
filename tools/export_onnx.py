# Rebuilds the SigLIP 2 and BioCLIP 2 files of models/ (need PyTorch) :
#   pip install -e ".[cpu,export]"
#   python -m tools.export_onnx
from pathlib import Path
from countanyleaves.clip import LEAF_LABELS, OTHER_LABELS, TAXA

import numpy as np
import onnxruntime as ort
import torch

MODELS = Path(__file__).resolve().parents[1] / "models"
SIGLIP = "google/siglip2-so400m-patch16-384"
BIOCLIP = "hf-hub:imageomics/bioclip-2"

class Encoder(torch.nn.Module):
    def __init__(self, model, method):
        super().__init__()
        self.model, self.method = model, method

    def forward(self, x):
        e = getattr(self.model, self.method)(x)
        return torch.nn.functional.normalize(getattr(e, "pooler_output", e), dim=-1)

def export(model, size, path):
    model = model.float().eval()
    torch.onnx.export(model, (torch.randn(1, 3, size, size),), str(path), input_names=["pixel_values"],
                      output_names=["embeds"], dynamic_axes={"pixel_values": {0: "n"}, "embeds": {0: "n"}},
                      opset_version=17, dynamo=False)
    x = torch.randn(3, 3, size, size)
    with torch.no_grad():
        ref = model(x).numpy()
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"pixel_values": x.numpy()})[0]
    cos = float((ref * got).sum(1).min())
    assert cos > 0.9999, f"{path.name} : ONNX differs from PyTorch ({cos})"
    print(f"{path.name} : {path.stat().st_size / 1e9:.2f} GB, cosine {cos:.6f}")

@torch.no_grad()
def siglip():
    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(SIGLIP, dtype=torch.float32).eval()
    proc = AutoProcessor.from_pretrained(SIGLIP)
    labels = LEAF_LABELS + OTHER_LABELS
    t = proc(text=[f"a photo of {x}." for x in labels], padding="max_length", max_length=64, return_tensors="pt")
    e = model.get_text_features(**t)
    e = torch.nn.functional.normalize(getattr(e, "pooler_output", e), dim=-1)
    np.savez(MODELS / "siglip2_labels.npz", labels=np.array(labels), embeds=e.numpy().astype(np.float32))
    export(Encoder(model, "get_image_features"), 384, MODELS / "siglip2_image.onnx")

@torch.no_grad()
def bioclip():
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(BIOCLIP)
    model = model.float().eval()
    e = model.encode_text(open_clip.get_tokenizer(BIOCLIP)([f"a photo of {t}." for t in TAXA]))
    e = torch.nn.functional.normalize(e, dim=-1)
    np.savez(MODELS / "bioclip2_taxa.npz", labels=np.array(TAXA), embeds=e.numpy().astype(np.float32))
    export(Encoder(model, "encode_image"), 224, MODELS / "bioclip2_image.onnx")

if __name__ == "__main__":
    siglip()
    bioclip()