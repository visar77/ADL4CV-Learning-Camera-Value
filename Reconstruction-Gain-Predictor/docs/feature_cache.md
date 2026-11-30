# Prepare and cache LVSM inputs

Run the commands from the predictor directory.

```bash
python dataset.py --results-root /path/to/results --views-root /path/to/views \
  --output data/processed/objects.jsonl

python lvsm_features.py --dataset data/processed/objects.jsonl \
  --output data/features/objects --device cuda --precision bf16
```

The builder records measured base and candidate PSNR, camera calibration, and reconstruction provenance. It skips failed or skipped experiments and experiments awaiting base PSNR. The manifest's `.audit.json` lists the skipped experiments and their reasons. The cache maps each input to its frozen, candidate-conditioned LVSM embedding. Extraction encodes a context once, decodes the candidate cameras in batches, and resumes from saved context and candidate tensors.

Use an existing `features.pt` directly for training and evaluation. Cache identity checks include camera metadata, RGB contents, LVSM settings, and the weight digest. For imported manifests, `--views-root` points at the local views directory containing the object subdirectories. Current 34-object manifests and caches use the same format.

LVSM defaults to 512-pixel inputs and 3,072 latent tokens. It downloads the official checkpoint if needed. Use `--lvsm-checkpoint` for an existing weight file and `--candidate-batch-size` to control decoder memory. A complete cache can be reused without the checkpoint when its recorded weight path matches. `--image-size` and `--lvsm-latent-tokens` can reduce extraction cost for smoke tests. The pose-only classifier uses camera metadata and skips LVSM extraction.
