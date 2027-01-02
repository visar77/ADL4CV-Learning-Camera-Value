# Methods of the I/J/K/L split experiment (`fastgs_ijkl_split`)

> **Old label rules, do not compare with current results.** Since 2027-01-02 the classes are 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2
> and > 2 dB, candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB
> ([rules](../../src/data/gain_rules.py), [current results](../../baselines/BASELINES.md)). Everything below was made before that, with other classes, with the
> candidates at or below 0 dB in the rankings, and with seeds 77–79. The networks and training recipes described here are still used; the class boundaries are not.

This file describes what each experiment on this split does: what each backbone receives, what it
outputs, how features are read from those outputs, and what each classification head looks like.
Results are in [RESULTS.md](RESULTS.md), all baselines in [BASELINES.md](../../baselines/BASELINES.md), and the commands in
[README.md](README.md#reproduce-the-results). Paths are relative to `Reconstruction-Gain-Predictor/`.

**The best model of this folder, `hl_reg_wide`,** is the context-first head without attention between the views (`ctx_pool_da3`, §11), trained with
the HL-Gauss loss, dropout .4, feature noise .5 and pose jitter (§13).

| Sections | Experiment | Script | Output folder |
| --- | --- | --- | --- |
| 0–7 | Backbone comparison | `run.py` | `output/run-20261216/` |
| 8 | Pose-only hyperparameter search | `search_pose.py` | `output/pose-search-20261217/` |
| 9 | Attention between context views, pose tokens | `run.py`, `attention_study.py` | `output/attn-20261217/`, `output/attn-study-20261217/` |
| 10 | Per-view feature cache | `src/features/tokens.py` | `data/fastgs-ijkl/tokens-v3.pt` |
| 11 | Context-first head, with and without grids | `context_first.py` | `output/context-first-20261218/`, `output/context-first-grid-20261218/` |
| 12 | Comparisons across runs | `compare_runs.py` | `output/cross-run-deltas.csv` |
| 13 | Boundaries at 0, .25, .5, 1 and 1.5 dB, class weighting | `balanced_tiers.py` | `output/balanced-tiers-20261220/`, `output/middle-tier-jitter-20261220/`, `output/regularize-hlgauss-20261220/`, `output/hlgauss-combined-20261220/`, `output/rank-loss-20261221/` |
| 14 | Task difficulty: FisherRF and an oracle that sees the candidate image | `baselines/fisherrf/`, `fisherrf_compare.py`, `candidate_dinov3.py` (`.sbatch`), `candidate_view.py`, `balanced_tiers.py` | `output/fisherrf-compare/`, `output/candidate-view/` |

---

## 0. Shared setup

### Task and unit of prediction

The unit is an **action**: an object, a *context* (the base view set the base FastGS model was
trained on, 2–15 views), and one *candidate* camera. The question is how much adding that one
candidate view to the base set improves the reconstruction.

- **Inputs available to every method.** The context RGBA renders (512×512), the context camera
  poses and intrinsics, and the candidate pose and intrinsics. The candidate image is **never**
  used. Labels are never used during feature extraction.
- **Data.** Sections 1–12 use 39,799 actions on 1,333 objects in 3,982 contexts, about 10 candidates per context.
  Context sizes are 2, 3, 4, 5, 6, 8, 10, 12, 14 and 15 views, each with about 4.7k actions.
- **Split, by cohort.** Train is `fastgs-100`, `fastgs-20-original-80-new` and A–H (959 objects,
  28,629 actions). Validation is I and J (191 / 5,725). Test is K and L (183 / 5,445).
  Sections 13 and 14 use the complete data: 42,000 actions on 1,400 objects in 4,200 contexts, split 1,000 / 200 / 200 objects.
- **Label.** The signed PSNR gain in dB, `metrics_14view` of the candidate minus that of the base.
  `metrics_14view` is the mean PSNR over 14 held-out views: 8 cube corners and 6 face views.

### Six gain tiers (two schemes, each arm is fitted with both)

Tier 0 is a gain of 0 or less. Tiers 1–5 are positive intervals with the upper edge inclusive.

| Scheme | Cutoffs (dB) | Train class counts (tier 0…5) |
| --- | --- | --- |
| dynamic (primary) | 0, then the 20/40/60/80 % quantiles of the **positive train** gains = 0, .227, .415, .733, 1.445 | 188, 5,688, 5,688, 5,689, 5,688, 5,688 |
| fixed | 0, .5, 1, 1.5, 2 | 188, 13,306, 6,560, 3,182, 1,978, 3,415 |

Results are compared primarily with the **dynamic** scheme. The fixed scheme is secondary and is
reported in the appendix of [RESULTS.md](RESULTS.md).

Each tier also has a *representative gain*: the mean train gain within that tier.

### Training recipe (identical for every arm of `run.py`)

Sections 8, 9 and 11 state where they use a different recipe.

Training is in `fastgs_six_class_head_capacity/run.py::fit` and `train.py::fit_classifier`.

- **Loss.** Softmax cross-entropy over the 6 tiers with label smoothing 0.1.
- **Optimizer.** AdamW with lr 3e-3 and weight decay 0.1, batch size 128, 100 epochs.
  ReduceLROnPlateau on validation RPS (factor 0.5, patience 20).
- **Initialization.** The bias of the final output layer starts at the log class prior of the
  training set (counts + 0.5).
- **Checkpoint.** The epoch with the lowest **validation ranked probability score (RPS)**.
- **Seeds.** 77, 78 and 79. Every reported number is the mean over the 3 seeds.
- **Preprocessing of non-pose inputs.** Each column is standardized with the train mean and std.
  The relative-pose block is fed in raw.
- **Pose jitter.** On by default since 2026-12-20 for every model with camera inputs, see below.

### Pose jitter (default training regularization, `src/data/pose_jitter.py`)

**Idea.** All cameras come from the same 100 lattice positions, so a head can memorize positions. Moving
each camera a little in every batch makes it learn from the geometry instead.

- **What moves.** For every training batch, each lattice camera is rotated about the object by a new
  random angle. Its distance to the object and its aim at the object stay the same. A camera gets the
  same rotation wherever it occurs in the batch, as context view or as candidate.
- **How far.** The angle is uniform in a spherical cap of **half the lattice radius**. The lattice
  radius is half the angle to the nearest neighbouring camera, so a camera never leaves its own cell.
  The cap is 4.8° on average.
- **What follows the jitter.** Every pose input: relative poses, poses in the context frame, the
  candidate pose and, in `patch_attention.py`, the patch rays.
- **What does not.** Images, backbone features, hull and depth features and labels stay those of the
  original cameras. Validation and test are never jittered.
- **Where it applies.** `run.py` (arms starting with `pose`), `context_first.py`, `attention_study.py`,
  `search_pose.py`, `patch_attention.py` and `grid_attention.py`. `lvsm` and `da3` have no pose input.
  `learning_curve.py` uses the setting of the run it compares with.
- **Options.** `--pose-jitter <lattice radii>`, default 0.5, 0 switches it off. The value is stored in
  `protocol.json` (patch and grid attention: in each checkpoint). A run directory trained with another
  value is refused, so the two cannot be mixed.

**All results dated before 2026-12-20, and the runs on the complete data from 2026-12-19/20, were trained
without jitter.** Refit a reference before comparing a new run with it.

The older LVSM command line (`train.py`, `docs/training.md`) has its own jitter of at most 1.5°. It
recomputes the LVSM features for the moved cameras, and `train.sh` switches it on.

### Decoding and how a prediction is used

Training uses only the logits. At inference:

```
p        = softmax(logits)                      # [6]
tier     = argmax p                             # top-1 / top-2 classification
E[tier]  = Σ_k k · p_k                          # ranking score within a context
E[gain]  = Σ_k rep_gain_k · p_k                 # dB estimate (not used for ranking here)
```

Candidates of the same context are ranked by `E[tier]`. This ranking gives two metrics:

- **Within-context Spearman** between the ranking and the true gains.
- **Selection regret**: the best true gain in the context minus the true gain of the
  top-scored candidate.

Both metrics are averaged per object, then over objects. Comparisons between arms use a paired
bootstrap over objects with 10,000 draws.

### The relative-pose set encoder (`PoseGainHead`, `src/models/heads/basic.py`)

This encoder is part of every arm whose name starts with `pose`, so it is described once here.

**Idea.** How much a new view adds depends mostly on where it sits relative to the views you
already have. A view right next to an existing camera adds little. A view looking at an unseen
side adds a lot. The context is a *set* of cameras of varying size, so the encoder handles each
context camera separately, expressed in the candidate's frame, and then pools over the set with
order-invariant pooling.

**Input per context view** (`relative_camera_poses`, `src/utils/geometry.py`). The 10 numbers
for one view:

- **Translation (3).** The context camera centre in the candidate camera frame,
  `R_candᵀ (c_ctx − c_cand)`, divided by the RMS spread of the context camera centres and passed
  through `asinh`.
- **Rotation (6).** The first two columns of the context rotation, expressed in the candidate
  frame (a continuous 6-D rotation encoding).
- **Validity flag (1).** Marks real views apart from padding. Contexts are padded to the largest
  context in the batch.

Cameras are converted to the OpenCV convention first.

**Architecture.**

```
per view:   φ(r_i) = GELU(Linear(9 → 16)(r_i))                       shared over views
pool:       s = [ mean_i φ(r_i) (16) ‖ max_i φ(r_i) (16) ‖ log(#views) (1) ]   → 33-D
output:     logits = Linear(33 → 6, no bias)(s)                       "pose_gain" path
                   + MLP([x_extra (D) ‖ s (33)])                      "correction" path
MLP:        Linear(D+33 → 32) → GELU → Dropout(0.2) → Linear(32 → 6)
```

`x_extra` is the arm's standardized feature vector. For the `pose` arm it is empty (D = 0), and
the correction MLP then sees only the 33-D pose summary. The extra features therefore enter
**only through the correction MLP**, together with the pose summary. They are not mixed into
the per-view pose tokens.

### The plain MLP head (`build_head`, arms `lvsm` and `da3`)

```
Linear(D → 32) → GELU → Dropout(0.2) → Linear(32 → 6)
```

This head has no pose encoder. Its only input is the feature vector.

### Feature-vector dimensions per arm (D, before the pose summary)

| Arm | Head | Extra features (D) |
| --- | --- | --- |
| `pose` | pose encoder | none (0) |
| `pose_hull` | pose encoder | hull 10 + DA3 projected-depth 20 = **30** |
| `pose_texture` | pose encoder | texture **8** |
| `pose_da3` | pose encoder | 30 + DA3 tokens PCA 3×64 = **222** |
| `da3` | plain MLP | the same 222 as `pose_da3` |
| `pose_da3_texture` | pose encoder | 222 + 8 = **230** |
| `pose_dino` | pose encoder | 30 + DINOv3 tokens PCA 3×64 = **222** |
| `pose_lvsmtok` | pose encoder | 30 + LVSM image tokens PCA 2×64 = **158** |
| `pose_all` | pose encoder | 30 + DA3 192 + DINOv3 192 + LVSM-token 128 = **542** |
| `lvsm` | plain MLP | LVSM candidate embedding **768** |
| `pose_lvsm` | pose encoder | LVSM candidate embedding **768** |

`pose_lvsm` was run as well (see `protocol.json`), but the README results table leaves it out.
The run also scores two training-free hull scores (§3) as rankings with no head.

---

## 1. `pose`: relative camera geometry only

**Idea.** This is the baseline: how much can be predicted from camera placement alone, with no
image content? Novelty of the viewpoint relative to the context explains much of the gain:
angular distance to the nearest view, whether the candidate fills a gap in the coverage, and how
many views exist already.

- **Backbone.** None.
- **Input.** Only the context and candidate poses, as the 10-D relative tokens described in §0.
- **Head.** `PoseGainHead` with D = 0:
  `Linear(33→6)` + `MLP(33 → 32 → 6)` on the pooled pose summary.

---

## 2. `lvsm` and `pose_lvsm`: the LVSM "imagined candidate" embedding

**Idea.** LVSM is a large novel-view-synthesis transformer. From the posed context images it
builds a scene representation, then decodes a target camera into an image. Its decoder state
for the candidate camera is a learned summary of *what the model expects to see from there,
given the context*. That summary should reflect how well the context explains the candidate,
for example whether the region is unseen or ambiguous. We take that state before it becomes
pixels and pool it into one vector.

**Backbone.** LVSM scene encoder–decoder (`lvsm_scene_encoder_decoder_res512.pt`), frozen,
in bf16 at 512 px. Code: `src/models/backbones/lvsm.py`, `lvsm_features.py`.

**Encoder input** (context only):
- Every context image is the RGBA render converted to RGB (PIL drops alpha), resized to 512²
  and scaled to [−1, 1].
- Every pixel also gets its 6-D Plücker ray `(o × d, d)`. The context cameras are first moved
  into a canonical frame: the first camera's frame, with a scale set by the context.
- Per view, the 9-channel image is cut into 8×8 patches (9·64 = 576 → `Linear` → 768). That
  gives 64×64 = 4,096 tokens per view.
- These are concatenated with **3,072 learned latent tokens**.
- A 12-layer bidirectional transformer runs over latents and image tokens together, with
  padding views masked.
- **Encoder output kept:** the 3,072 × 768 latent tokens, the scene representation.

**Decoder input** (candidate pose only):
- The candidate's Plücker rays at 512² are patchified (6·64 = 384 → 768), giving 4,096 target
  tokens.
- They are concatenated with the 3,072 context latents.
- A LayerNorm and a 12-layer transformer follow.
- **Decoder output:** the 4,096 target tokens × 768. Normally the image head would turn these
  into RGB, but that head is not loaded.

**Feature extraction.** The candidate embedding is the mean of the 4,096 decoder target tokens:
**768-D per action**. These are cached in `data/fastgs-ijkl/lvsm-features.pt` and keyed by
hashes of the images and cameras.

**Heads.**
- `lvsm`: standardize the 768 values, then the plain MLP `768 → 32 → 6`. The poses enter only
  implicitly, through LVSM's own ray conditioning.
- `pose_lvsm`: the pose encoder, with the standardized 768-D embedding as `x_extra` in the
  correction MLP: `(768 + 33) → 32 → 6`, plus `Linear(33→6)`.

---

## 3. `pose_hull`: explicit 3-D coverage geometry (visual hull + DA3 depth)

**Idea.** Give the classifier a handcrafted, physically meaningful answer to two questions:
*how much of the object surface the candidate would see that no context view has seen*, and
*how well the context already constrains what the candidate looks at*. Two complementary
estimates are used.
- **Visual hull.** Carved from the context silhouettes alone. This needs no learned model.
- **DA3 depth.** The DA3 depth maps are projected into the candidate view. This recovers
  concavities and actual surface coverage.

### 3a. Visual-hull features (10-D, `src/features/hull.py`)

- **Input.** The context alpha masks (alpha ≥ 128 at 504 px, any-pooled 4×4 to 126²), the
  context cameras and the candidate camera. No neural network is involved.
- **Carving.**
  - A 64³ voxel cube is placed around the origin. Its half-side is 1.1× the object bounding
    radius, which is recovered from the renderer's framing rule (camera distance and FOV).
  - A voxel is kept if it projects inside every context silhouette (silhouettes dilated by
    1 px).
  - Surface voxels are the occupied voxels with an empty 6-neighbour.
  - For each surface voxel, the number of context views that see it is computed with a 32×32
    z-buffer per camera and a depth tolerance of 3 voxels.
- **Per-candidate features.** The candidate camera is z-buffered against the hull, which gives
  these 10 features:

| Column | Meaning |
| --- | --- |
| `hull_area` | Fraction of the candidate image covered by the hull silhouette |
| `novel_pixel_fraction` | Silhouette pixels whose frontmost hull surface no context sees |
| `novel_visible_fraction` | Candidate-visible surface voxels seen by no context ÷ candidate-visible voxels |
| `novel_surface_fraction` | The same count ÷ all surface voxels |
| `seen_surface_fraction` | Hull surface seen by at least one context view (context-level) |
| `candidate_surface_fraction` | Candidate-visible surface ÷ all surface |
| `mean_log1p_seen_views` | Mean log(1 + #context views) over the candidate-visible surface |
| `multi_view_fraction` | Candidate-visible surface seen by two or more contexts |
| `hull_occupancy` | Occupied fraction of the cube (context-level) |
| `boundary_fraction` | Occupied voxels on the cube boundary (a framing sanity check) |

`novel_pixel_fraction` and `novel_surface_fraction` are also evaluated directly as training-free
ranking scores, listed in `summary.csv` as `heuristic:*`.

### 3b. DA3 projected-depth descriptor (20-D, `src/features/depth.py`)

- **Backbone input and output.** DA3-LARGE-1.1, as described in §4. Only the **depth** and
  **depth confidence** maps are used here.
- **Building the point clouds.**
  - Each context depth map is back-projected (stride 2, foreground only) into a world-space
    point cloud.
  - Each point gets a local normal from one-sided differences. Normals that cross an alpha edge
    or a depth jump of more than 10 % are rejected, and every normal is oriented toward its
    source camera.
  - Each point keeps its DA3 confidence.
- **Projection into the candidate.**
  - Points that are in front of the candidate camera and face it are projected onto a 64×64
    candidate grid.
  - Each source view casts at most one vote per cell, its frontmost point.
  - A source counts as *supporting* a cell if its depth lies within 2 % of the nearest depth
    in that cell.
- **Features.** For each of the 4 image quadrants (TL, TR, BL, BR) there are 5 values:
  - fraction of cells with no support (`unknown`),
  - fraction with exactly one supporting view,
  - fraction with two or more,
  - mean log(1 + confidence) over supported cells,
  - mean relative depth spread `z_far/z_near − 1` over multi-view cells.

  That gives 4 × 5 = **20**.

**Head.** The 30 features (10 + 20) are standardized and form `x_extra` of the pose encoder:
`(30 + 33) → 32 → 6`, plus `Linear(33→6)`.

---

## 4. `pose_da3` and `da3`: DA3 transformer tokens read out at the candidate's footprint

**Idea.** A multi-view geometry transformer forms internal tokens that encode surface shape,
cross-view correspondence and semantics. If we know *which context patches the candidate camera
would look at*, we can pool the tokens of exactly those patches. The result is a
candidate-specific descriptor of "what is already known about the surface this candidate sees"
without rendering anything. A context-level token adds what kind of object it is. The geometric
features from §3 are kept alongside.

### Backbone: Depth Anything 3 (DA3-LARGE-1.1)

The model is frozen, runs in bf16 on the GPU, and makes **one forward pass per context**,
shared by all of that context's candidates. Code: `src/models/backbones/da3.py`.

- **Inputs.**
  - Context renders resized to 504×504, with alpha premultiplied (black background) and
    ImageNet normalization.
  - **Known camera extrinsics** of the context views, relative to the first camera, with
    translations normalized by the median camera distance.
  - **Known intrinsics**, scaled to pixels.

  DA3 therefore runs **pose-conditioned**. The candidate is not an input.
- **Outputs used.**
  - Per-view depth (504²), rescaled to corpus units (below).
  - Per-view depth confidence (504²).
  - Predicted extrinsics, used only to recover the metric scale: the median ratio of known to
    predicted camera baselines rescales depth into corpus units.
  - Intermediate patch tokens of transformer **layers 15 and 23**, each
    `[views, 36, 36, 1024]` (504 / 14 = 36 patches per side). They are L2-normalized per token.

### Readout: projecting tokens into the candidate (`src/features/tokens.py::projected_weights`)

1. Build the DA3 surface point clouds as in §3b.
2. Project every context point into a **32×32 grid over the candidate image**. Per candidate
   cell, keep the frontmost point of each source view. Across sources, keep the points within
   2 % of the nearest depth: the surface the candidate would actually see.
3. Map every kept point back to **the context patch (36×36 grid) it came from**.
4. Weight the patches: each covered candidate cell distributes a total weight of 1 equally over
   its contributing patches. The weights are then divided by the number of covered cells. Every
   covered candidate cell therefore counts equally, however many context patches feed it.
5. `visible[layer] = Σ_patches w · token`, a weighted mean of the unit tokens, giving
   **[2 layers, 1024] per action**.

The context token is computed once per context: the mean of the layer-23 tokens over all
foreground patches (patches more than 50 % object) of all context views, **[1024]**.

### Reduction

There are 3 blocks: visible L15, visible L23 and context L23, each 1024-D. Each block is
projected separately onto its **top 64 PCA components**, fitted on the train actions only (exact
eigendecomposition), giving 192-D. Concatenated with the 30 hull and depth features from §3,
that makes **222-D**, which is then standardized.

### Heads

- `pose_da3`: the pose encoder with the 222-D vector as `x_extra`:
  `(222 + 33) → 32 → 6`, plus `Linear(33→6)`.
- `da3`: the plain MLP `222 → 32 → 6` with **no pose encoder**. Candidate-pose information still
  enters through the projection weights and the hull and depth features, which are all
  candidate-specific. This arm is the like-for-like comparison with `lvsm`: a single feature
  vector into a single MLP.

---

## 5. `pose_texture` and `pose_da3_texture`: image texture statistics

**Idea.** Gaussian splatting needs more views for strongly textured or high-frequency surfaces
than for smooth, uniform ones. Two objects with identical coverage can therefore gain very
differently from a new view. Simple image statistics of the observed foreground, plus the
texture energy specifically under the candidate's footprint, are meant to capture that.

**Backbone.** None for the statistics themselves. The two "visible" values reuse the DA3
projection weights from §4. Code: `src/features/texture.py`.

- **Input.** The context renders at 504 px (alpha-premultiplied RGB) and their alpha masks. Only
  *interior* foreground pixels are used (the mask eroded by 2 px), so silhouette edges do not
  dominate.
- **Context-level features (6).** Computed on luminance:
  - mean central-difference gradient magnitude,
  - 90th-percentile gradient,
  - mean |4-neighbour Laplacian|,
  - std of luminance,
  - mean per-channel colour std,
  - fraction of pixels with gradient > 0.05 ("textured").
- **Candidate-level features (2).** Per 14×14 patch, the mean gradient and mean Laplacian over
  interior pixels are computed. These are then averaged with the **same candidate projection
  weights** as the DA3 visible tokens: the texture of the context surface that the candidate
  would see.

That gives **8-D**, standardized.

**Heads.**
- `pose_texture`: the pose encoder with `x_extra` = 8: `(8 + 33) → 32 → 6`, plus `Linear(33→6)`.
- `pose_da3_texture`: the `pose_da3` vector plus texture (230-D) into the pose encoder.

---

## 6. `pose_dino`, `pose_lvsmtok`, `pose_all`: other backbones, same readout

**Idea.** These arms test whether the gain of `pose_da3` comes from DA3's tokens specifically or
from the *candidate-projected token readout* in general. Other frozen backbones' patch tokens are
pooled through **exactly the same DA3-depth projection** (the candidate grid stays 32×32; only
the context-patch grid that points map back to changes to each backbone's patch grid), with the same context token and PCA. Then:
- a purely semantic, single-view model (DINOv3), and
- the multi-view NVS encoder (the LVSM image tokens)

are compared with DA3 on the same geometric footing. In all three arms the 30 hull and depth
features (§3) are included as well.

### DINOv3 ViT-L/16 (`facebook/dinov3-vitl16-pretrain-lvd1689m`, `src/models/backbones/dinov3.py`)

- **Input.** Each context view is processed **independently**: there is no cross-view attention
  and no poses. Images are 512², alpha-premultiplied and ImageNet-normalized.
- **Output used.** The hidden states after blocks **12 and 24**, passed through the final
  LayerNorm, with the CLS and register tokens dropped. Per view that is `[32, 32, 1024]`, then
  L2-normalized.
- **Readout.** The DA3 projection weights, mapped back to the 32×32 DINOv3 patch grid, give visible `[2, 1024]`. The
  foreground mean of layer 24 gives a context token `[1024]`.
- **Reduction.** PCA-64 per block (3 blocks) gives 192, plus the 30 geometry features, for
  **222-D**.
- **Head.** `pose_dino` is the pose encoder with `(222 + 33) → 32 → 6`.

### LVSM image tokens (`LVSMImageTokens`, `src/models/backbones/lvsm.py`)

- **Input.** The same LVSM *encoder* input as in §2: posed context images with Plücker rays, plus
  the 3,072 latents.
- **Output used.** The **last encoder layer's outputs at the context image-patch positions**
  (not the latents and not the decoder), `[views, 64, 64, 768]`, then L2-normalized.
- **Readout.** The DA3 projection weights, mapped back to the 64×64 LVSM patch grid, give visible `[1, 768]`. The
  foreground mean gives a context token `[768]`.
- **Reduction.** PCA-64 per block (2 blocks) gives 128, plus the 30 geometry features, for
  **158-D**.
- **Head.** `pose_lvsmtok` is the pose encoder with `(158 + 33) → 32 → 6`.

This differs from §2. There, LVSM's own decoder is asked about the candidate. Here, the
candidate footprint is located explicitly with DA3 depth, and LVSM's context-image tokens are
pooled over it.

### `pose_all`

This arm concatenates geometry (30), DA3 (192), DINOv3 (192) and LVSM tokens (128) into 542-D,
standardized and fed into the pose encoder: `(542 + 33) → 32 → 6`, plus `Linear(33→6)`.

---

## 7. What differs between arms, at a glance

| Arm | Sees context pixels? | Cross-view backbone? | Candidate-specific features come from | Pose encoder? |
| --- | --- | --- | --- | --- |
| `pose` | no | – | the relative poses | yes |
| `lvsm` | yes | LVSM enc+dec | LVSM decoder at the candidate rays (mean-pooled) | no |
| `pose_lvsm` | yes | LVSM enc+dec | the same as `lvsm` | yes |
| `pose_hull` | silhouettes + DA3 depth | DA3 (depth only) | hull z-buffer + depth projection | yes |
| `pose_texture` | yes | – (DA3 weights for 2 dims) | texture under the projected footprint | yes |
| `pose_da3` / `da3` | yes | DA3 | DA3 tokens pooled at the projected footprint + geometry | yes / no |
| `pose_dino` | yes | none (per-view DINOv3) | DINOv3 tokens at the DA3-projected footprint + geometry | yes |
| `pose_lvsmtok` | yes | LVSM encoder | LVSM image tokens at the DA3-projected footprint + geometry | yes |
| `pose_all` | yes | DA3 + LVSM (+ DINOv3) | all of the above | yes |

Rules shared by every arm of `run.py`:
- The candidate image and the labels are never used in feature extraction.
- PCA and standardization are fitted on train only.
- The training recipe, 6-tier targets, seeds and checkpoint rule are identical for all arms.
- Each arm is trained twice, with the dynamic (primary) and the fixed cutoffs.

---

## 8. Pose-only hyperparameter search (`search_pose.py`)

**Question.** Is the `pose` arm weak because its head is small and untuned?

- **Search.** 48 configurations per cutoff scheme: the `run.py` default plus 47 random draws. Each
  is fitted with seeds 77–79 for 100 epochs.
- **Space.** Learning rate {1e-3, 3e-3, 1e-2}, weight decay {.01, .1}, label smoothing
  {0, .05, .1, .2}, batch size {64, 128, 256}, dropout {0, .1, .2, .3}, MLP width
  {16, 32, 64, 128}, per-view token width {16, 32, 64}, MLP hidden layers {1, 2}.
- **Selection.** Highest mean validation top-1. Only the selected configuration and the default
  are scored on test.

| Scheme | lr | Weight decay | Smoothing | Batch | Dropout | MLP width | Token width | MLP layers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default (both) | 3e-3 | .1 | .1 | 128 | .2 | 32 | 16 | 1 |
| selected, dynamic | 1e-3 | .1 | .2 | 256 | 0 | 128 | 32 | 2 |
| selected, fixed | 3e-3 | .01 | 0 | 128 | .3 | 128 | 64 | 2 |

---

## 9. Attention between context views, on the pose tokens

**Idea.** `PoseGainHead` encodes every context view separately and then pools. A view's token
therefore cannot depend on the other views, for example on whether two views are redundant.
Self-attention before the pooling allows that.

**Block** (`ViewSelfAttention`, `src/models/heads/basic.py`). A pre-norm transformer block with padding
masked out:

```
x = x + MultiheadAttention(LayerNorm(x))
x = x + MLP(LayerNorm(x))            MLP: width → 2·width → width, GELU
```

The last layer of each residual branch starts at zero, so a new block is the identity. With the same
seed, the attention arm and its pooling-only twin start from the same shared weights and the same
output.

### 9a. Attention arms of `run.py`

`pose_attn`, `pose_da3_attn`, `pose_dino_attn` and `pose_lvsmtok_attn` are the arms of §1, §4 and §6
with **one block (2 heads, width 16)** between the per-view pose encoder and the pooling. Everything
else is unchanged. The twins without attention were refitted in the same run.

The attention sees **pose tokens only**. The image features still enter after pooling, as one
merged vector per candidate.

### 9b. Attention with more capacity and training time (`attention_study.py`)

The token arms reach their best validation RPS after a few epochs, which leaves a block that
starts as the identity little time to train. This study removes that limit in two stages.

| Stage | Arm | Setup |
| --- | --- | --- |
| A, pose only | `wide` | The tuned recipe of §8, 200 epochs, pooling only |
| A, pose only | `wide_attn` | The same plus two blocks with 4 heads |
| B, DA3 features | `da3_xfer` | Pose encoder loaded from `wide` and **frozen**; the `pose_da3` features and the output layers train with the `run.py` recipe |
| B, DA3 features | `da3_xfer_attn` | The same, with the pose encoder and attention from `wide_attn`, frozen |

Stage B takes the stage-A checkpoint of the same seed and cutoff scheme.

---

## 10. Per-view feature cache (`tokens-v3.pt`, `src/features/tokens.py`)

The first cache (`tokens.pt`) stores one merged vector per candidate, or one per context. Relations
between the *contents* of the views cannot be learned from it. Format `fastgs_da3_tokens_v3` keeps
the merged features and adds two sets of per-view features for DA3, DINOv3 and the LVSM encoder.

| Set | Depends on the candidate? | Content | Used in a head so far? |
| --- | --- | --- | --- |
| Per-view encodings | no | For each context view, the mean token over its foreground patches, and a 4×4 grid of foreground-pooled last-layer tokens with each cell's foreground fraction | yes, §11 |
| Per-view readouts | yes | The candidate-footprint readout of §4 split by source view, with each view's share of the weight and of the 32×32 candidate cells | no |

- The cache covers 39,799 actions, 3,982 contexts and 31,542 context views.
- The LVSM tokens come from the last *encoder* layer at the image-patch positions. The decoder and
  the latents are not used, so the candidate is not involved.
- DA3 and LVSM tokens have already exchanged information across the context views inside the
  backbone. DINOv3 tokens have not.
- Checks on a random sample: the merged features are identical to the first cache (3,000 actions),
  and the per-view readouts weighted by their shares give back the merged readout to about 2e-4
  relative error (500 actions).

---

## 11. Context-first head (`ContextFirstHead`, `context_first.py`)

**Idea.** Describe and relate the context views *before* the candidate is known, and bring the
candidate in afterwards.

### Input per context view

| Block | Dimensions | With `--grid` |
| --- | --- | --- |
| Foreground-mean token of DA3 (layer 23), DINOv3 (layer 24) and LVSM (last encoder layer), PCA to 64 each | 192 | 192 |
| 4×4 grid per backbone, PCA to 8 per cell, empty cells set to zero | – | 3 × 128 = 384 |
| Foreground fraction of the 16 cells, per backbone | – | 3 × 16 = 48 |
| Pose of the view in the context frame (translation 3, rotation 6) | 9 | 9 |
| **Total** | **201** | **633** |

PCA and standardization are fitted on the views of training contexts. The context frame has the
orientation of the first camera, its origin at the mean camera centre, and a scale of 1.35 × the
camera extent. It uses context cameras only.

### Architecture (width 64, 4 heads)

```
view stage       h_i = MLP_view(LayerNorm(view_i))              no candidate information
                 h   = ViewSelfAttention × L (h)                L = 0 or 2
candidate stage  k_i = LayerNorm(h_i + MLP_rel(pose of view i relative to the candidate))
                 a   = CrossAttention(query = MLP_q(candidate pose in the context frame), keys = k)
output           logits = MLP([a ‖ mean_i k_i ‖ max_i k_i ‖ x_extra])     hidden width 32
```

| Arm | Self-attention blocks L | `x_extra` |
| --- | --- | --- |
| `ctx_pool` | 0 | none |
| `ctx_attn` | 2 | none |
| `ctx_pool_da3` | 0 | the 222-D `pose_da3` vector of §4 |
| `ctx_attn_da3` | 2 | the same |

The `_pool` arms still use cross-attention from the candidate to the views. What they lack is
attention *between* the views.

**Recipe.** AdamW with lr 1e-3 and weight decay .05, label smoothing .1, batch size 128, dropout .2,
gradient clipping at 1, 100 epochs, and the pose jitter of §0 (not in the runs up to 2026-12-20). Seeds, split, cutoffs, learning-rate schedule and checkpoint
rule are those of §0. The recipe was set by hand and not tuned.

**Check that the head can learn relations.** On a synthetic task (does the context contain two views
with the same content?) it reaches 71 % accuracy with L = 0 and 99.8 % with L = 2.

**What the comparison with `pose_da3` does not isolate.** `ctx_pool_da3` differs from `pose_da3` in
several ways at once: per-view content from three backbones, a wider head with cross-attention, and
another recipe. `pose_all` (§6) also sees all three backbones, but only as merged features.

---

## 12. Comparisons across runs (`compare_runs.py`)

Each script compares only arms of its own run. `compare_runs.py` replays the saved checkpoints of
different runs on validation and test, checks the replays against each run's `summary.csv`, and
applies the paired object bootstrap of §0.

The bootstrap resamples objects. It averages over the three seeds first, so its intervals do not
include the variation from retraining.

---

## 13. Class weighting with boundaries 0, .25, .5, 1 and 1.5 dB (`balanced_tiers.py`)

Model: `ctx_pool_da3` (§11) on the complete data (`data/fastgs-ijkl-full`), seeds 77–79, checkpoints by validation RPS.
`balance` and `middle` train for 60 epochs, all other experiments for 100.

**`--experiment balance`**, six classes, no pose jitter. Loss weighting and oversampling each use
1/√(class count), so the arm with both gives every class the same total weight.

**`--experiment middle`**, five classes: 0–.25, .25–.5, .5–1, 1–1.5 and above 1.5 dB.
- Actions with a gain of 0 dB or less (197 of 30,000 in training) are dropped from training, from
  checkpoint selection and from all class metrics.
- Spearman and regret still rank **every** candidate of a context, because nobody knows in advance
  which candidates bring nothing.
- The arms multiply the loss weight of the 1–1.5 dB class by 1, 1.5, 2 or 3, with pose jitter of half the lattice
  radius. `plain` and `x2` are controls without jitter, `jitterfull` uses the whole radius.

**`--experiment regularize`**, the five classes of `middle` with unweighted classes and pose jitter.
- **Dropout** .4 or .6 instead of .2, on the per-view input and on the hidden layer of the output MLP.
- **Feature noise**: Gaussian noise of .5 or 1 standard deviation on the standardized DA3, DINOv3 and LVSM features
  of the views and on the candidate's DA3 features, new for every batch. Poses, hull and depth features stay clean.
- **HL-Gauss** (`src/models/hlgauss.py`): 32 outputs for bins from −.2 to 3 dB. The target is a Gaussian (σ = .12 dB)
  around the true gain, integrated over the bins. Larger gains are clamped to 3 dB. Candidates are
  ranked by the predicted dB. For the class metrics and the checkpoint choice, bin probabilities are summed into
  the five classes, and a bin that contains a boundary is split in proportion. `hlgauss_all` also trains on the actions at or
  below 0 dB.

**`--experiment hlgauss`** combines HL-Gauss with dropout .4 and feature noise .5 (`hl_reg`), widens its range to 8.2 dB
with the same bin width (`hl_wide`, 84 bins), does both (`hl_reg_wide`), and also trains on the actions at or below 0 dB
(`hl_reg_wide_all`).

**`--experiment hlbalance`** adds oversampling (sampling power .5) and tier factors to `hl_reg` and `hl_reg_wide`
(`hl_reg_bal`, `hl_reg_wide_bal`): the per-action HL-Gauss loss is multiplied by the weight of the tier its gain falls in,
1.5 for 1–1.5 dB and 1.2 for .25–.5 dB, normalized to a mean of 1 over the drawn actions. The output bias starts at the bin
prior of the drawn and weighted actions.

**`--experiment rank`** adds a listwise ranking loss to `hl_reg_wide`. Within each context of a batch, the softmax of the predicted
dB divided by .25 dB is trained toward the softmax of the true gains divided by .25 dB (ListNet). The target puts most weight on the best
candidates, so the loss stresses the top of the ranking. It is averaged over the contexts of the batch and added to the HL-Gauss loss
with weight 1 (`hl_rank1`) or 3 (`hl_rank3`). The loss needs several candidates of one context per batch, so these arms draw whole
contexts in random order until a batch holds at least 128 actions. `hl_ctxbatch` uses the same batches without the ranking loss.
Checkpoints are chosen by validation RPS, as for every other arm.

---

## 14. How hard is the task? FisherRF and a candidate-image oracle

Both compare with `hl_reg_wide` of §13 (HL-Gauss with bins to 8.2 dB, dropout .4, noise .5, five tiers, pose jitter),
the best ranking model of [RESULTS.md](RESULTS.md). Both inputs come from cluster jobs: `baselines/fisherrf/fisherrf.sbatch` and
`candidate_dinov3.sbatch`.

**FisherRF** (`baselines/fisherrf/score.py` on the cluster, `fisherrf_compare.py` locally). Upstream FisherRF at `b747328` scores
each candidate camera on the saved 30k-step FastGS base of its context: the diagonal Fisher information of the candidate
view (positions, SH, scales, opacities) divided by that of the base views, summed. The largest score is its choice.
FisherRF needs the fitted base, which the
predictor does not use, and predicts no gain, so only Spearman and regret are compared. Every candidate of a context is
ranked, also those without gain, and only contexts that FisherRF scored completely enter, for all methods. Two
references without learning are added: the candidate farthest from its nearest context camera, and a random pick.
Each scored context also records the PSNR of the base rendered by FisherRF at its first training camera, as a check
that the FastGS file is read correctly.

**Candidate-image oracle** (`candidate_dinov3.py` on the cluster, `balanced_tiers.py --experiment candview` locally).
`hl_reg_wide_cand` is `hl_reg_wide` plus 85 features of the image the candidate would capture, appended to the
candidate-specific inputs (`candidate_view.py`):

| Block | Dimensions |
| --- | --- |
| DINOv3 foreground-mean token of the candidate image (layer 24), on the 64 principal components of the context views' DINOv3 block | 64 |
| Foreground fraction of its 4×4 cells | 16 |
| Cosine with the most similar context view, and mean cosine over the views | 2 |
| Per foreground cell of the candidate, the best cosine with any foreground cell of any context view; mean, minimum and lower quartile over the cells | 3 |

The candidate image is encoded exactly like a context view (§10), so both lie in one space. Images that are also
context views elsewhere (7,926 of 36,727) must match the cached encodings. Same recipe and seeds as `hl_reg_wide`,
100 epochs. It is compared with the saved `hl_reg_wide` checkpoints and the control by paired object bootstraps.
