# DA3 geometry for FastGS view-gain prediction

Extract a frozen 20-value geometry descriptor for each scored physical action on the cluster. Download the final `features.pt` and fit the LVSM-only, DA3-only and fused six-tier classifiers locally. The classifier consumes that file, the matching LVSM cache and the exact label manifest. It can train on CPU with the images, DA3 source and backbone weights absent.

Run the commands below from `Reconstruction-Gain-Predictor/`. The experiment uses the shared predictor's manifest reader, camera conventions, LVSM fingerprints, gain-tier calibration and head training loop. All DA3-specific code lives here.

## Small local run

Use an existing predictor Python with the packages from `requirements.txt`. On this workstation the interpreter is `$HOME/ad4cv/.venv/bin/python`. Preparation installs the inference dependencies into a dedicated runtime directory, fetches the pinned DA3 source and verifies the SHA-256 of the 1.64 GB official DA3-Large weights. Preparation needs internet access. Extraction and head training run offline.

```bash
export PREDICTOR_PYTHON="$HOME/ad4cv/.venv/bin/python"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
bash da3_geometry/prepare.sh da3_geometry/runtime

"$PREDICTOR_PYTHON" -m da3_geometry.extract --device cpu \
  --runtime da3_geometry/runtime --resolution 140 --stride 2 --grid 32 \
  --smoke-objects 6 --output da3_geometry/outputs/smoke

"$PREDICTOR_PYTHON" -m da3_geometry.compare --smoke --epochs 2 --seeds 77 \
  --da3 da3_geometry/outputs/smoke/features.pt \
  --output da3_geometry/outputs/smoke-heads
```

The smoke subset includes all scored candidates from one small context per object. It verifies the real model forward, cache join and head training. Its single held-out object is too small to estimate generalization. Run the geometry regression tests with `python -m unittest -v da3_geometry.test_geometry`.

## Full extraction on Slurm

DA3 defaults to the directory used by the completed six-sweep LVSM job, `/scratch/vc15/$USER/fastgs-lvsm-all`. The job created an `all-psnr.jsonl` symlink pointing to an `inputs-*` snapshot. DA3 follows it so relative image paths resolve against that snapshot and reach the original sweep renders. A valid snapshot and its source images let you run directly from the cluster's existing files. Use `FASTGS_SCRATCH_ROOT` to change the scratch root or pass a different corpus directory as the first Slurm argument.

After pulling the code, run on the **cluster login node**:

```bash
cd /rhome/pr26nl00/project/ADL4CV-Learning-Camera-Value/Reconstruction-Gain-Predictor
root=/scratch/vc15/pr26nl00
data="$root/fastgs-lvsm-all"
readlink -e "$data/all-psnr.jsonl"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate adl4cv-learning
bash da3_geometry/prepare.sh "$root/da3-runtime"
sbatch da3_geometry/extract.sbatch "$data" "$root/da3-runtime" "$root/fastgs-da3-cache"
```

If the original cluster files have expired, stage the workstation manifest and views into a separate directory. Run this from the workstation and pass the resulting `fastgs-all` directory as the first Slurm argument. The launcher detects its `views/` directory and rebases all image paths there.

```bash
remote=pr26nl00@student-login.vc.cit.tum.de
data=/scratch/vc15/pr26nl00/fastgs-all
rsync -aL --mkpath --partial data/fastgs-all/all-psnr.jsonl "$remote:$data/"
rsync -aL --mkpath --partial --include='*/' --include='*.png' --exclude='*' \
  data/fastgs-all/views/ "$remote:$data/views/"
```

The job requests one RTX 5090 for six hours and processes full contexts at 504×504 with BF16 backbone inference. Each completed context is saved atomically under `shards/`. If the job reaches its time limit, resubmit the same command. One allocation's duration and peak GPU memory have not been measured. A lock prevents overlapping extractors writing the same directory. The final `features.pt` appears once all selected descriptors have been checked. Use a separate output directory for different settings. The Slurm log is `da3-extract-<job-id>.out` in the submission directory.

## Download and fit the three heads

Run on the **workstation** after extraction completes:

```bash
mkdir -p da3_geometry/outputs/full
rsync -avP pr26nl00@student-login.vc.cit.tum.de:/scratch/vc15/pr26nl00/fastgs-da3-cache/features.pt \
  da3_geometry/outputs/full/features.pt

OMP_NUM_THREADS=2 "$HOME/ad4cv/.venv/bin/python" -m da3_geometry.compare \
  --dataset data/fastgs-all/all-psnr.jsonl --lvsm data/fastgs-all/features.pt \
  --da3 da3_geometry/outputs/full/features.pt --output da3_geometry/outputs/full-heads
```

The three heads take 768, 20 and 788 inputs respectively with the existing LVSM cache. The classifier joins by the same ordered context-image-content and camera fingerprint as LVSM. The DA3 bundle also maps manifest action IDs to fingerprints, allowing local training without re-reading images. A manifest hash mismatch, missing LVSM key or incomplete full cache stops training.

The comparison uses clean cached poses in every arm. The global tiers and feature normalization are fitted only on training objects. All three arms share the seed-77 object split, training seeds 77/78/79, 32-unit GELU head, dropout 0.20, softmax CE with smoothing 0.10, batch 128, AdamW at 0.003 with weight decay 0.1, and 100 epochs with validation RPS checkpoint selection. `results.json` includes per-seed validation/test top-1 and top-2, test means, and paired test differences with object-bootstrap intervals. Each head checkpoint contains its normalization, gain calibration, cache identities and selected weights.

Fresh per-epoch camera jitter changes both the DA3 context geometry and the LVSM candidate embedding. Reproducing that augmentation would require matched extraction for those poses, either online or in a separately prepared augmentation cache.

## What DA3 contributes

The extractor reads only observed RGBA renders. It composites them over black, converts the calibrated Blender cameras to OpenCV, and runs pose-conditioned DA3-Large on the whole context. It converts predicted depth to the corpus length unit using the median ratio of known to predicted camera baselines. This works for two-view contexts. It then uses the known cameras for projection. The pinned upstream network supplies depth, depth confidence and predicted cameras. [DA3 source](https://github.com/ByteDance-Seed/Depth-Anything-3) · [Official DA3-Large weights](https://huggingface.co/depth-anything/DA3-LARGE)

Foreground samples use alpha ≥ 0.5. Local normals reject surfaces facing away from the candidate and samples spanning an alpha edge or a depth jump of 10% or more. At full resolution the extractor samples every fourth depth pixel and projects into a 64×64 candidate grid. Each source view contributes its frontmost sample per cell. Source depths within 2% of the frontmost candidate depth count as supporting the same surface.

Each quadrant (top-left, top-right, bottom-left, bottom-right) contributes five values:

| Value | Meaning |
| --- | --- |
| Unknown fraction | Fraction of quadrant cells without a projected observation. This includes background, missing depth and potentially unseen surfaces. |
| Single-view fraction | Fraction of cells supported by exactly one context view. |
| Multi-view fraction | Fraction supported by two or more distinct context views. |
| Mean log confidence | Average of log(1 + DA3 confidence) over supporting views per observed cell, then across observed cells. |
| Mean relative depth spread | Average of (furthest supporting depth / nearest depth − 1) over multi-supported cells. |

The first three values sum to one per quadrant. An empty conditional average is zero. Each cached row is a CPU float32 tensor of shape `[20]`. The cache contains pooled descriptors for the supplied candidate poses. No candidate RGB, candidate alpha, FastGS checkpoint, PSNR or tier enters the descriptor.

## Local verification on 2026-12-07

The complete local manifest contains 17,347 deduplicated scored actions in 1,735 contexts. All action fingerprints exist in the existing LVSM cache. The 11,371 distinct observed image paths are 512×512 RGBA. The fixed split has 13,909 training, 1,719 validation and 1,719 test actions.

A pretrained CPU extraction produced 60 finite 20-value descriptors from six two-view contexts at 140 pixels. Reconstructing the final bundle from its six completed shards reproduced every tensor exactly. The three two-epoch smoke heads trained using only the two caches and manifest in a clean checkout of the predictor. Separate real forwards also produced nonempty candidate projections with 15 context images at 140 pixels and two images at the production resolution of 504 pixels. Full-corpus DA3 accuracy and RTX 5090 throughput await the cluster run.
