# DA3 token, geometry and visual-hull features for FastGS view-gain prediction

The question: does a frozen, object-trained geometry backbone give the gain-tier
classifier candidate-specific information that the pose-only set encoder lacks?
DA3 (Depth Anything 3) is DINOv2-based and was trained on object data as well as
scenes: Objaverse, Trellis, OmniObject3D and Co3Dv2. It takes our known cameras
as a per-view camera token. We use the
[DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1) weights, which
were retrained after an upstream training-bug fix. Its config is identical to the
deprecated DA3-LARGE that the earlier 20-value experiment used.

Run all commands from `Reconstruction-Gain-Predictor/`.

## What is cached (`tokens.py`)

There is one pose-conditioned DA3 forward per context at 504 px; with GPUs it runs in BF16. Only
the context renders are read. The candidate image, FastGS outputs and labels never
enter extraction. G/H test objects are dropped from the raw manifest before any path
rebasing, and the job refuses to run if none match. (From 2026-12-16 nothing is excluded by default; the
cohort split is I/J validation, K/L test, see `experiments/fastgs_ijkl_split/`. `--exclude-sweeps` restores the skip.)

| Field | Shape | Content |
| --- | --- | --- |
| `visible` | per action `[2, 1024]` | Unit-normalized patch tokens of layers 15 and 23. DA3 depth (scaled to corpus units by the known camera baselines) and the known cameras project context surfaces into a 32×32 candidate grid. The frontmost source sample per cell picks its patch token; cells are weighted equally. Zero if nothing projects. |
| `geometry` | per action `[20]` | The earlier projected-depth descriptor: unknown, single-view and multi-view fractions, confidence and depth spread per quadrant, on a 64×64 grid. |
| `hull` | per action `[10]` | Visual hull carved from context alpha masks (`hull.py`, 64³ voxels, 32×32 z-buffer). Columns: hull silhouette area, the novel fraction of silhouette pixels, of candidate-visible surface and of all surface, the seen-surface fraction, the candidate-visible fraction, mean log seen-view count, the multi-view fraction, occupancy and a cube-boundary check. "Novel" means no context camera sees that surface voxel. |
| `texture` | per action `[8]` | Image statistics without a model (`texture.py`). Only interior object pixels count; the mask is shrunk by 2 px so outline edges are not texture. Six values per base-view set: mean and 90th-percentile luminance gradient, mean absolute Laplacian, luminance spread, colour spread, textured-pixel share (gradient > 0.05). Two per candidate: gradient and Laplacian energy of the already-seen surfaces projected into the candidate, using the same weights as `visible`. |
| `context_tokens` | per context `[2, 1024]` | Foreground mean of the unit-normalized patch tokens (object appearance, like LVSM's context). |
| `visible_dinov3`, `context_tokens_dinov3` | `[2, 1024]` | With `--extra dinov3`: DINOv3 ViT-L/16 (LVD-1689M), each base view encoded on its own at 512 px (32×32 patches). Final-norm outputs of layers 12 and 24, read out with the same DA3 projection. |
| `visible_lvsm`, `context_tokens_lvsm` | `[1, 768]` | With `--extra lvsm`: the production LVSM encoder's last-layer outputs at the base-view patches (64×64 at 512 px). The candidate is never decoded. The images are loaded as in the LVSM cache. |

The extra backbones (`views.py`) only encode the base views, so a scene-trained or
single-view model is used within what it was trained on. DA3 depth then supplies the
candidate-specific part: the projection weights are recomputed for each token grid
(36, 32 and 64). Every backbone writes its own shards under
`shards/<identity>/`; an extra's identity includes the DA3 one. So an extra can be
added to a finished run later. DA3 then runs again only for the projection, and its
shards are reused. `tokens.pt` is rebuilt from the shards.

The artifact is keyed by the same image-and-camera fingerprints as the LVSM cache.
It therefore joins the local manifest even if path spellings differ. It also records
the median forward time per view count, for the inference-speed requirement.

## Cluster run

On the **login node**, provision the runtime, which downloads the pinned 1.64 GB weights and checks their SHA-256:

```bash
cd /rhome/pr26nl00/project/ADL4CV-Learning-Camera-Value/Reconstruction-Gain-Predictor
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate adl4cv-learning
bash da3_geometry/prepare.sh /scratch/vc15/pr26nl00/da3-runtime-1.1 dinov3
sbatch da3_geometry/tokens.sbatch
```

The `dinov3` argument installs pinned `transformers==4.57.6` (with its dependencies)
into `RUNTIME/hf_deps` and downloads the gated DINOv3 weights from the pinned
Hugging Face commit. That needs a login with the licence accepted (`huggingface-cli login`
once, or `HF_TOKEN`). Hugging Face does not publish checksums of gated files, so
the SHA-256 of the first download (1,212,559,808 bytes) is recorded next to the weights.
That checksum is verified on later runs and stored in the cache identity.

The job extracts both extras by default. `DA3_EXTRAS=lvsm sbatch …` limits them, and
`DA3_EXTRAS= sbatch …` gives the DA3-only cache. The LVSM weights are found like
`cache_lvsm_sweeps.sbatch` finds them (`lvsm_scene_encoder_decoder_res512.pt` or
`data/weights/…`), or set `LVSM_CHECKPOINT`.

The job defaults to the LVSM input directory `/scratch/vc15/$USER/fastgs-lvsm-all` and
writes to `/scratch/vc15/$USER/fastgs-da3-tokens/tokens.pt`. Each finished context is a
shard, so resubmitting resumes. The log is `da3-tokens-<job>.out`. The earlier DA3-Large
job needed 450 s for 1,735 contexts. This run adds about 0.1 s of CPU readout per context.
On the CPU smoke test (2 views) the DINOv3 and LVSM readouts added 1–3 ms per candidate.
The LVSM encoder pass is the same one the production LVSM cache runs per context.

### "not a git repository" in `backbone.py`

This stopped jobs on both vc15 and vc17 in December 2026 (job 6558 after 72 minutes). The error is
`git -C …/da3-runtime-1.1/source rev-parse HEAD` returning status 128. `.git/refs` had vanished while the
commit, the files and the weights were intact. In the pinned, detached checkout that folder tree is empty,
and something on scratch, most likely an automatic cleanup, removes empty folders. Git does not accept a
repository without `refs/`.

`check_runtime.sh` restores the folders, puts `.keep` files in them so they are no longer empty, and checks
the revision, weights and imports. `features_all.sbatch`, `tokens.sbatch` and `patch_attention.sbatch` run it
before any GPU work, and `prepare.sh` writes the `.keep` files for new runtimes. To run it by hand:

```bash
bash da3_geometry/check_runtime.sh /scratch/vc15/$USER/da3-runtime-1.1 dinov3
```

Do not rely on empty folders on scratch. New jobs that use this runtime should call the script first.

## Local cross-validation (`cv_tokens.py`)

```bash
rsync -avP pr26nl00@student-login.vc.cit.tum.de:/scratch/vc15/pr26nl00/fastgs-da3-tokens/tokens.pt \
  da3_geometry/outputs/tokens/tokens.pt
~/ad4cv/.venv/bin/python -m da3_geometry.cv_tokens --tokens da3_geometry/outputs/tokens/tokens.pt \
  --output da3_geometry/outputs/cv-tokens
```

It uses the five development-object folds of
`experiments/fastgs_extended_data/cv_fusion.py`. The folds are rebuilt and checked
against `cv-fusion-20261213/folds.json`, and G/H are excluded. It also shares that
runner's seeds 77–79, fixed 6- and 5-tier cutoffs, 32-unit heads and validation-RPS
checkpointing. Arms:

| Arm | Inputs |
| --- | --- |
| `pose` | Relative-pose set encoder; reproduces cv_fusion `pose` |
| `pose_hull` | Pose encoder plus 30 hull and geometry features in its correction MLP |
| `pose_da3` | Plus PCA-64 of each token block (visible L15, visible L23, context L23), fitted on the fold's training rows |
| `da3` | MLP-32 on the `pose_da3` extras alone |
| `lvsm` | MLP 768-32 on the production LVSM cache; reproduces cv_fusion `lvsm` |

`--extra dinov3,lvsm` (either or both; the cache must contain them) adds `pose_dino` and
`pose_lvsmtok`. Each is the pose encoder plus the 30 hull and geometry values plus PCA-64 of
that backbone's visible and context blocks. It also adds `pose_all`, which has the `pose_da3`
extras plus every requested extra's PCA blocks. Each is compared with `pose`,
`pose_da3` and `lvsm`.

`--texture` adds two arms: `pose_texture` (pose encoder plus the 8 texture values) and
`pose_da3_texture` (the `pose_da3` extras plus texture). It reports paired deltas
against `pose`, `pose_da3` and `lvsm`. Without the flag the texture field is ignored.

It also ranks two training-free scores, the hull novel-pixel and novel-surface fractions.
Outputs: `cv_summary.csv`, `cv_by_seed.csv` and `cv_paired_deltas.csv`
(paired object bootstrap, for `pose_hull`/`pose_da3` against `pose`, `pose_da3`/`da3`
against `lvsm`, and `lvsm` against `pose`).
`--synthetic` replaces the DA3 features with noise to test the pipeline. The `pose` and
`lvsm` rows must then reproduce the cv_fusion reference.

Tests: `python -m unittest da3_geometry.test_views da3_geometry.test_hull da3_geometry.test_texture da3_geometry.test_geometry`.
The DINOv3 wrapper test is skipped unless `transformers` is importable (for example with
`PYTHONPATH=RUNTIME/hf_deps`).

## Earlier 20-value descriptor (`extract.py`, `compare.py`)

`extract.py`/`extract.sbatch` still build the 20-value descriptor alone, now with the
1.1 weights. On the old split it scored 42.4% top-1 against 57.0% for LVSM (diary
2026-12-09). That run used the deprecated checkpoint, and its 112-px token pilot used
only 356 objects.
