# Frozen features of the context views (DA3, DINOv3, LVSM)

This folder extracts the inputs of the models that use more than one LVSM vector per candidate. Three frozen networks see the
context images and cameras. For each candidate camera, their features are read out where the candidate would look. The candidate image
and the gains are never read, so all objects are extracted, including validation and test.

- **[DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1)** (Depth Anything 3) takes all context views with their known cameras in one pass. It gives patch
  tokens, depth and confidence.
- **DINOv3 ViT-L/16** (LVD-1689M) encodes each context view on its own.
- **LVSM** is the scene encoder of `lvsm_features.py`. Here its tokens at the context image patches are used.

The features feed the models in [fastgs_ijkl_split](../experiments/fastgs_ijkl_split/README.md). The [baselines](../baselines/BASELINES.md) can take their hull, depth and texture features from this cache.
They also have their own smaller job for them.

Run all commands from `Reconstruction-Gain-Predictor/`.

## Extract the features

**1. Install DA3 and DINOv3**, once, on the login node in the predictor environment:

```bash
bash da3_geometry/prepare.sh /scratch/vc15/$USER/da3-runtime-1.1 dinov3
```

This downloads the pinned DA3 code and weights (1.64 GB, checksum verified) and the DINOv3 weights (1.21 GB). DINOv3 is gated: accept its
licence on Hugging Face and log in with `huggingface-cli login`, or set `HF_TOKEN`. Hugging Face publishes no checksum for gated files, so
the checksum of the first download is recorded and checked from then on. Without the `dinov3` argument only DA3 is installed.

**2. Run the job:**

```bash
sbatch da3_geometry/features_all.sbatch
```

It needs the run folders of all 14 sweeps on scratch, the LVSM weights (`lvsm_scene_encoder_decoder_res512.pt` here or in `data/weights/`,
or `LVSM_CHECKPOINT`) and 16 GB of free space. If it stops, submit it again and it resumes. It writes to `/scratch/vc15/$USER/fastgs-ijkl/`:

| Step | Script | Result | Copy to `data/fastgs-ijkl-full/` as |
| --- | --- | --- | --- |
| Manifest of all sweeps | `all_sweeps_manifest.py` | `all-psnr.jsonl` | not needed |
| LVSM vector per candidate | `../lvsm_features.py` | `lvsm512-bf16/features.pt` | `lvsm-features.pt` |
| Features in the table below | `tokens.py` (`tokens.sbatch`) | `da3-tokens/tokens.pt` (7 GB) | `tokens-v3.pt` |

| Variable | Effect |
| --- | --- |
| `DA3_EXTRAS` | Networks next to DA3. Default `dinov3,lvsm`; empty for DA3 alone. One added later reuses the finished DA3 shards. |
| `REBUILD_MANIFEST=1` | Builds the manifest again after new reconstructions |
| `MIN_FREE_GB` | Required free space, default 16. Lower it to resume a run that has already written part of the cache. |

The manifest holds eight-view PSNR gains, but the features do not depend on them. The 14-view labels come from
`python -m baselines.build_data`. Caches are matched by image contents and cameras, so different paths in the two manifests do not matter.

## What is stored (`tokens.pt`)

`V` is the number of context views. All tokens have unit length before they are averaged.

| Field | Shape | Content |
| --- | --- | --- |
| **Per candidate** | | |
| `visible` | `[2, 1024]` | DA3 tokens of layers 15 and 23, averaged over the patches the candidate would see. Zero if it sees none. |
| `view_visible`, `view_share`, `view_cells` | `[V, 2, 1024]`, `[V]`, `[V]` | The same average for each context view, its share of the total weight, and the fraction of candidate cells it covers |
| `geometry` | `[20]` | DA3 depth projected into the candidate view: unknown, single-view and multi-view fractions, confidence and depth spread per image quadrant |
| `hull` | `[10]` | Visual hull from the silhouettes: how much of the surface the candidate sees is new, seen once or seen often (`HULL_COLUMNS` in `hull.py`) |
| `texture` | `[8]` | Six gradient and colour statistics of the context images, two of the seen surface in the candidate view (`TEXTURE_COLUMNS` in `texture.py`) |
| **Per context** | | |
| `context_tokens` | `[2, 1024]` | Average DA3 token over the object |
| `context_view_tokens` | `[V, 2, 1024]` | The same for each view |
| `context_view_grid`, `context_view_grid_foreground` | `[V, 4, 4, 1024]`, `[V, 4, 4]` | Last-layer tokens of each view pooled to a 4×4 grid, and the object fraction of each cell |

The token fields exist again with the suffix `_dinov3` (`[2, 1024]`, layers 12 and 24) and `_lvsm` (`[1, 768]`, last encoder layer).
Fields with one entry per view are concatenated: `view_offsets` gives the rows of a candidate and `context_view_offsets` those of a
context. `context_index` maps a candidate to its context.

**How the readout works.** DA3 depth is scaled to the known distances between the cameras. The resulting surface points of all context views
are projected into a 32×32 grid of the candidate camera. In each cell, every view keeps its frontmost point if it lies within 2 % of the
nearest surface. The patches of these points share the weight of the cell equally. DINOv3 and LVSM use the same projection on their own patch grids.

**Image sizes.** DA3 runs at 504 pixels (36×36 patches), DINOv3 at 512 (32×32) and LVSM at 512 (64×64), all with BF16 on the GPU.

**Speed on the RTX 5090** (complete run over 4,200 contexts and 42,000 candidates, 1 h 54 min for this step):

| Network | 2 context views | 14 context views | Readout per candidate (CPU) |
| --- | --- | --- | --- |
| DA3 | 0.07 s | 0.50 s | 24 ms, with depth, hull and texture features |
| DINOv3 | 0.03 s | 0.22 s | 10 ms |
| LVSM encoder | 0.08 s | 1.58 s | 8 ms |

`stats` in `tokens.pt` holds the measured times.

## Files

| File | Role |
| --- | --- |
| `prepare.sh`, `check_runtime.sh` | Install DA3 and DINOv3; repair and check the installation |
| `features_all.sbatch`, `tokens.sbatch` | The complete job; its last step alone |
| `all_sweeps_manifest.py` | One manifest over the run folders of all sweeps |
| `tokens.py` | Extraction and readout, one shard per context |
| `backbone.py`, `views.py` | DA3; DINOv3 and the LVSM encoder |
| `geometry.py`, `hull.py`, `texture.py` | Depth projection, visual hull and texture statistics |
| `cv_tokens.py` | Reads the cache and reduces it for the models. Its own command is an older five-fold comparison on [earlier data](../experiments/fastgs_extended_data/README.md). |
| `patch_tokens.py` | All DA3 patch tokens of the object, PCA-reduced, for the cross-attention model (`patch_attention.sbatch`) |
| `extract.py` | Older extraction of the 20 `geometry` values alone. `tokens.py` uses its helper for small test runs. |

**Do not edit** `tokens.py`, `hull.py`, `texture.py`, `geometry.py`, `backbone.py` or `views.py` without need. Their checksums are part of the cache
identity, so any change, even to a comment, makes the job extract everything again.

## "not a git repository"

This error from `backbone.py` means that the scratch cleanup has removed the empty folders inside the DA3 checkout. The jobs repair this
before they start. To do it by hand:

```bash
bash da3_geometry/check_runtime.sh /scratch/vc15/$USER/da3-runtime-1.1 dinov3
```

New jobs that use this installation should call the script first.
