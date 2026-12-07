# Builds the 3 SAM 3 files of models/ from the ONNX export of huggingface.co/danilobukvic/sam3-text-onnx :
#   pip install -e ".[export]"
#   hf download danilobukvic/sam3-text-onnx --include "vision_encoder.onnx*" --include "text_encoder.onnx*" \
#     --include "decoder.onnx" --include "tokenizer.json" --local-dir sam3_onnx
#   python -m tools.pack_sam3 sam3_onnx            (optional 2nd argument : output folder, default models/)
from pathlib import Path

import sys
import onnx

MODELS = Path(__file__).resolve().parents[1] / "models"
PARTS = [("vision_encoder", "sam3_image"), ("text_encoder", "sam3_text"), ("decoder", "sam3_decoder")]

def main(src, dst=MODELS):
    src, dst = Path(src), Path(dst)
    for name, out in PARTS:
        m = onnx.load(str(src / f"{name}.onnx"), load_external_data=True)
        if name == "text_encoder":
            onnx.helper.set_model_props(m, {"tokenizer" : (src / "tokenizer.json").read_text()})
        path = dst / f"{out}.onnx"
        onnx.save(m, str(path))
        print(f"{path.name} : {path.stat().st_size // 2**20} MB")

if __name__ == "__main__":
    main(*sys.argv[1:3])