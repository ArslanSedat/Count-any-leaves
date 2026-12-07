# Count-any-leaves

![Count any leaves on 24 different plants](assets/demo.gif)

Finds every plant in a photo and segments each of its leaves, whatever the species and without training.
It runs with ONNX Runtime on CPU or GPU (without PyTorch).

1. Download the 7 model files from the [latest release](../../releases/latest) into `models/`.
2. Install and run :

```bash
pip install ".[gpu]"        # or ".[cpu]"
countanyleaves --input data --output results
```

About 5 s per photo on a 12 GB GPU (tested on RTX 4000 Ada). On CPU it takes a few minutes per photo (tested on i7 13th).

## How it works

| Step       | Model     | Role                                                                                                 |
| ---------- | --------- | ---------------------------------------------------------------------------------------------------- |
| Plants     | SAM 3     | prompt `plant` on the whole image and on 2 x 2 tiles, loose leaves are grouped into plants         |
| Plant type | BioCLIP 2 | rosette, grass, conifer, succulent... and the matching prompts (`grass blade`, `pine needle`...) |
| Leaves     | SAM 3     | on 4 views of each plant (flips, rotation), a leaf must be found in 3 views (2 for some types)       |
| Check      | SigLIP 2  | drops stems, stones, pots and masks covering a whole plant                                           |
| Clean-up   | rules     | duplicates, leaf pieces, groups of leaves                                                            |

## Outputs

- `<image>_leaves.jpg` : leaves colored and numbered, box and leaf count of each plant
- `<image>_labels.png` : 16-bit labels, 0 = background, i = leaf i
- `plants.csv` : one row per plant (box, leaves, plant type, time)
- `leaves.csv` : one row per leaf (plant, area in pixels, score)

Options : `--one-plant` (the whole image is one plant), `--masks <folder>` (plant masks, white = plant).

## Models

| File                                                           | Model           |
| -------------------------------------------------------------- | --------------- |
| `sam3_image.onnx`, `sam3_text.onnx`, `sam3_decoder.onnx` | SAM 3 (Meta)    |
| `siglip2_image.onnx`, `siglip2_labels.npz`                 | SigLIP 2 so400m |
| `bioclip2_image.onnx`, `bioclip2_taxa.npz`                 | BioCLIP 2       |

They are attached to the [GitHub release](../../releases/latest). To check a download :
`cd models && sha256sum -c SHA256SUMS`.
`python -m tools.export_onnx` rebuilds the SigLIP 2 and BioCLIP 2 files, `python -m tools.pack_sam3` the SAM 3 files (both need `.[export]`).

## Docker

```bash
docker build -t countanyleaves .
docker run --rm -v "$PWD/data:/data" -v "$PWD/results:/results" countanyleaves
```
