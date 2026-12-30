# Prepare and cache LVSM inputs

Run the commands from the predictor directory.

```bash
python dataset.py --results-root /path/to/results --views-root /path/to/views \
  --output data/processed/objects.jsonl

python lvsm_features.py --dataset data/processed/objects.jsonl \
  --output data/features/objects --device cuda --precision bf16
```

The builder records measured base and candidate PSNR, camera calibration, and reconstruction provenance. It skips failed or skipped experiments and experiments awaiting base PSNR. By default the PSNR is averaged over the eight cube-corner test views. Pass `--metrics-key metrics_14view` to use all 14 views (corners and cube faces), as in the [baseline benchmark](../baselines/BASELINES.md). Do not mix the two in one dataset. The manifest's `.audit.json` lists the skipped experiments and their reasons. The cache maps each input to its frozen, candidate-conditioned LVSM embedding. Extraction encodes a context once, decodes the candidate cameras in batches, and resumes from saved context and candidate tensors.

Add `--no-context-cache` to leave the encoded contexts out of the cache. They take several MB each, and a resumed run then encodes unfinished contexts again. For all sweeps at once, `sbatch da3_geometry/features_all.sbatch` builds the manifest and both feature caches, see [context features](../da3_geometry/README.md).

Use an existing `features.pt` directly for training and evaluation. Cache identity checks include camera metadata, RGB contents, LVSM settings, and the weight digest. For imported manifests, `--views-root` points at the local views directory containing the object subdirectories. To combine several sweeps, link their object folders into one views root and one results root before running `dataset.py`.

LVSM defaults to 512-pixel inputs and 3,072 latent tokens. It downloads the official checkpoint if needed. Use `--lvsm-checkpoint` for an existing weight file and `--candidate-batch-size` to control decoder memory. A complete cache can be reused without the checkpoint when its recorded weight path matches. `--image-size` and `--lvsm-latent-tokens` can reduce extraction cost for smoke tests. The pose-only classifier uses camera metadata and skips LVSM extraction.

## Proposed spatial pooling

The current LVSM decoder sees the context latents and the rays of the
candidate camera. At 512×512 with 8×8 patches, it produces a 64×64 grid
of 768-dimensional candidate patch features. The current readout averages
that grid into one 768-dimensional vector, so the classifier receives the
same vector for any arrangement of the same patch features.

The proposed readout averages patches inside four image quadrants and
keeps their spatial order. A **shared** linear layer maps each of the
four 768-dimensional region vectors to 32 channels. Each channel learns
four logits, one per region. A softmax over the regions gives a weighted
sum of the four responses for that channel. GELU, dropout, and the final
six logits follow the weighted sum.

```text
context RGB + context poses + candidate rays
  -> frozen LVSM -> candidate patch grid [64, 64, 768]
  -> ordered quadrant averages [4, 768]
  -> shared linear projection [4, 32]
  -> learned weighted sum over quadrants [32]
  -> GELU -> dropout -> six gain logits
```

The 128 extra weights start at zero, yielding uniform region weights.
Because the projection is shared and linear, this starts from the
global-mean head's computation when the head weights match. The learned
weights are shared across examples, while each candidate camera produces
its own region features. A view with useful structure concentrated in
one region can then contribute differently from a view whose features
are spread uniformly. The candidate input consists of its rays, so no
candidate RGB is needed.
