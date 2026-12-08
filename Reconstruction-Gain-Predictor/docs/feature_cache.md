# Prepare and cache backbone inputs

Run the commands from the predictor directory.

## DINOv2

```bash
python dinov2_features.py --dataset data/fastgs/all-with-cd.jsonl \
  --output data/fastgs/dinov2/features.pt --batch-size 16 --device cuda
```

This uses the pinned `facebook/dinov2-base` revision. Each RGB image is resized to 224 by 224 with bilinear interpolation and ImageNet-normalized. DINOv2's normalized output patch tokens are averaged into one 768-dimensional global embedding per image. The backbone stays frozen; no candidate image or pose is used in extraction.

The cache is keyed by image content and records the model, configuration, weight, and preprocessing identities. Compatible existing images are reused, and progress is saved every ten batches. The compatible DINOv2 cache already in this workspace can be extended for the larger manifest. The model is downloaded when needed; `--dinov2-checkpoint` accepts a local directory containing the matching `config.json` and `model.safetensors`. A complete cache can be used without model weights. Decrease `--batch-size` if extraction runs out of GPU memory, or use `--device cpu`.

For patch-level PRoPE, add `--feature-type patches` and use a **new directory** for `--output`, as in the [README](../README.md#dinov2-experiment). It stores the 16×16 DINOv2 patch tokens in row-major order as float16, without averaging. These tokens cannot be recovered from the global cache and require a new extraction. The memory-mapped cache takes about 384 KiB per distinct image (roughly 4.2 GiB for 11,371 images); only needed images are loaded into GPU memory during training and evaluation. Progress is saved every ten batches and interrupted extraction can be resumed with the same manifest. A cache can serve a subset of its original images, but a manifest with additional images needs a new cache directory. Do not run multiple extractors against the same directory concurrently.

## LVSM

```bash
python dataset.py --results-root /path/to/results --views-root /path/to/views \
  --output data/processed/objects.jsonl

python lvsm_features.py --dataset data/processed/objects.jsonl \
  --output data/features/objects --device cuda --precision bf16
```

The builder records measured base and candidate PSNR, camera calibration, and reconstruction provenance. It skips failed or skipped experiments and experiments awaiting base PSNR. The manifest's `.audit.json` lists the skipped experiments and their reasons. The cache maps each input to its frozen, candidate-conditioned LVSM embedding. Extraction encodes a context once, decodes the candidate cameras in batches, and resumes from saved context and candidate tensors.

Use an existing `features.pt` directly for training and evaluation. Cache identity checks include camera metadata, RGB contents, LVSM settings, and the weight digest. For imported manifests, `--views-root` points at the local views directory containing the object subdirectories. Current 34-object manifests and caches use the same format.

LVSM defaults to 512-pixel inputs and 3,072 latent tokens. It downloads the official checkpoint if needed. Use `--lvsm-checkpoint` for an existing weight file and `--candidate-batch-size` to control decoder memory. A complete cache can be reused without the checkpoint when its recorded weight path matches. `--image-size` and `--lvsm-latent-tokens` can reduce extraction cost for smoke tests. The pose-only classifier uses camera metadata and skips LVSM extraction.
