# ObjaverseRenderer

ObjaverseRenderer renders shared multi-view corpora from `.glb` objects, trains
FastGS reconstructions from selected views, and compares reconstruction quality
and training time. Each candidate reconstruction adds **one view to the same
base view set**; candidates are independent, not a cumulative acquisition path.

**Collaborators: follow [BENCHMARK_NEXT_STEPS.md](BENCHMARK_NEXT_STEPS.md) for the
current execution plan, expected outputs, and decisions.** This README is the
functionality reference.

| Entry point | Purpose |
| --- | --- |
| [renderer.py](renderer.py) | Render an object's complete train/test corpus through Blender. |
| [orchestrator.py](orchestrator.py) | Optionally render missing corpora, then train base and candidate reconstructions. |
| [comparison_base_cloud_and_fresh_candidates.py](benchmarks/comparison_base_cloud_and_fresh_candidates.py) | Compare fresh candidate training with 3k-step adaptation from a shared base cloud. |
| [evaluate_metrics.py](evaluate_metrics.py) | Score saved reconstructions on held-out views with PSNR and SSIM. |
| [experiment_viewer.py](experiment_viewer.py) | Visualize an experiment's selected training cameras. |

## Requirements and setup

Use the existing FastGS Python/CUDA environment for training and evaluation.
It supplies NumPy, Pillow, plyfile, PyTorch, torchvision, and the native FastGS
CUDA extensions. The login-node setup still downloads the VGG LPIPS weights,
and `prepare_reconstruction.sh --check-scratch` still checks that cache.
The renderer launcher, sampling, configuration, and reporting use the Python
standard library. The camera viewer additionally needs NumPy and Matplotlib.
No FastGS source modifications are required.

FastGS defaults to the sibling checkout `../FastGS`. Training/evaluation commands
accept `--fastgs-dir /path/to/FastGS` and `--python /path/to/gpu-env/bin/python`.
Update the whole
repository checkout, including the helper modules, rather than copying a single
entry-point script.

Blender is needed only to generate or regenerate views. `renderer.py` finds
`blender` on `PATH`; otherwise set `blender_exe` in `config.json`. It launches
`blender_worker.py` with `--background --factory-startup --python-exit-code 1`
and propagates worker failures. Existing rendered corpora need neither Blender
nor the source GLBs for training or benchmarking.

All example commands below run from `ObjaverseRenderer/`. Relative data paths
are examples; script defaults resolve from the repository directory.

## Objects and rendered corpora

Place GLBs in `objects/`; the filename without `.glb` becomes the object ID.
Quote IDs containing spaces. Alternatively, download source GLBs with
[download_gbuffer_objaverse.py](download_gbuffer_objaverse.py):

```bash
python download_gbuffer_objaverse.py --count 5 --seed 77
python download_gbuffer_objaverse.py --object-name 148/753974
```

The downloader retrieves source assets from the G-buffer Objaverse mapping,
uses their Objaverse names, and resumes existing GLBs. `--object-name` accepts
an ID or unique substring; duplicate names receive ID suffixes. `--output-dir`,
`--index`, and `--mapping` override the destination and metadata sources.
Metadata is streamed/held in memory rather than retained as a local dataset.

### Selecting new cohorts

[select_cohort.py](select_cohort.py) builds the disjoint 100-object rosters in
`objects/` that production sweeps reconstruct. Cohorts A–L were made with this
procedure, and the script reproduces the I–L rosters byte for byte.

```bash
python select_cohort.py --cohorts m n --seed 20261214 --write-sweeps
```

The script builds the eligible pool from the pinned Objaverse++ annotations
(score 3, realistic/cartoon/stylized, no multi-object/scene/transparent/
single-color flag) and the G-buffer mapping, and checks both SHA-256 hashes.
It removes every asset in a prior roster by source ID or UID; by default
every roster in `objects/` counts, `--exclude` names a subset. It shuffles the
rest with the seed and screens candidates in that order: Objaverse name,
animation count, 120–350k faces, GLB at most 30 MB, self-contained buffers and
images, and no glTF animations. GLB size and SHA-256 come from Hub HEAD
headers and the GLB header from HTTP range requests, so no GLB is downloaded.
Names and hashes may not repeat a prior roster or an earlier pick. Cohorts
are consecutive ranges of the accepted sequence.

The pinned files (about 260 MB) and metadata shards are cached under
`~/.cache/objaverse_cohort_selection` (`--cache-dir`). The script refuses to
overwrite a roster or reuse a cohort label. `--dry-run` selects and reports
without writing; `--rejections` records per-asset rejection reasons. With
`--write-sweeps` it also writes `sweeps/fastgs-new100-<cohort>-<seed>.json`
with three experiments per object.

Render one object by passing its GLB explicitly:

```bash
python renderer.py --glb-path objects/gamecube.glb --object-id gamecube
```

`--object-id` is required. If `--glb-path` is omitted, the renderer uses
`objects_root/<object-id>.glb` from `config.json`:

```bash
python renderer.py --object-id gamecube
```

`--output-root` selects a separate corpus root. Edit `config.json` to change
renderer settings without modifying the scripts. It controls the source-object
root, output root, Blender executable, image dimensions, lattice size,
horizontal field of view, trajectory elevation, camera-distance scale,
blend-file saving, and GPU use. The worker is always `blender_worker.py`.
Relative config paths are resolved from `ObjaverseRenderer/`. The experiment
viewer uses the configured output root, lattice size, and trajectory elevation
(object metadata still takes precedence when available). Defaults produce
512 × 512 RGBA PNGs and 100 Fibonacci-lattice training cameras, with 50°
horizontal field of view, trajectory elevation 20°, and camera-distance scale
1.15. The test set consists of **eight fixed cube-corner directions**,
independent of the training lattice. Cycles uses CUDA when available and
otherwise falls back to CPU.

### Scene coordinates

New renders center the imported object's world-space bounding box at the
origin and apply a uniform scale so its half-diagonal is one. Blender applies
the transform to the entire imported hierarchy before placing cameras. All
train and test poses share that normalized frame, with the same camera
directions, FOV, and framing relative to object size. The renderer writes a
`points3d.ply` using the bounding-box initializer. It samples 50,000 points
uniformly within the object's tight normalized bounds, using FastGS's random
color model and RNG seed 77. FastGS uses it for scratch reconstruction, and
base-cloud candidates start from the trained base Gaussians.

For an object you already rendered, choose a separate corpus root, for example
`python renderer.py --object-id gamecube --output-root views_normalized`.
Use a new run root in `orchestrator_config.json` for a full reconstruction
batch so its views, seed clouds, reconstructions, and results stay together.
A prepared run records its normalization and seed settings in
`run_manifest.json`. Earlier prepared runs keep their original protocol,
including when rendering missing objects. To render explicitly in source
coordinates outside a prepared run, pass `--no-normalize-scene` to the renderer
or orchestrator. To render an earlier normalized corpus with the previous
FastGS initialization, pass `--no-bounding-box-init` to the renderer.
An existing object directory can only be rendered with its recorded protocol.

```text
views/<object>/
  images/train/000.png ...
  images/test/000.png ...
  global_transforms/transforms_train.json
  global_transforms/transforms_test.json
  metadata.json
  points3d.ply
  _worker_config.json
  rendered_scene.blend
```

`rendered_scene.blend` is optional (`save_blend_file`). `metadata.json` records
the object, lattice size, trajectory elevation, lighting mode, light energies,
and, for normalized scenes, the method, source center, source radius, and
applied scale. For a bounding-box seed it also records the initialization
parameters. The orchestrator uses these to regenerate a missing seed for
scratch training. Global manifests contain `camera_angle_x` and `frames`. Each
frame has a relative `file_path` without `.png` and a 4×4 camera-to-world
`transform_matrix`. All experiments on an object reuse these images/cameras.

### Lighting and regeneration

The renderer uses the supplied Objaverse-XL four-SUN rig: white key, fill, rim,
and bottom lights, reference rotations/energy choices, shadows disabled, and
specular factor 1.0. It retains original GLB materials and the factory world.
Cycles uses 128 samples, diffuse/glossy bounces 1, transparent/transmission
bounces 3, filter width 0.01, denoising, and transparent film. See
[LIGHTING.md](LIGHTING.md) for the reference.

Lighting is sampled once per object and fixed across that object's views.
There is **no explicit lighting RNG seed**: rerendering may change energies.
Reuse one unchanged corpus across methods and timing repeats. Render to a new
views root when changing geometry, camera settings, lattice size, or lighting;
the renderer does not remove stale images. `orchestrator.py --rerender` forces
regeneration, whereas changing experiment definitions only changes view subsets.

FastGS requires `transforms_train.json` and `transforms_test.json` temporarily
at the object root. Training/evaluation create these from the global manifests
and restore their previous contents afterward, including on failure; files
absent before the call are removed. Do not run concurrent jobs against the
same object's root manifests or the same output namespace. Use separate corpus
copies and output roots for parallel allocations.

## Experiments and candidate views

An experiment JSON in [experiments/](experiments/) defines base-view selection:

```json
{
  "id": "random_3_seed_77",
  "train": {"strategy": "random", "count": 3, "seed": 77},
  "candidates": [
    {"strategy": "blindspot"},
    {"strategy": "next", "count": 1},
    {"strategy": "random", "count": 1}
  ]
}
```

The file stem supplies `id` if omitted. IDs must be unique, single directory
names. The standalone orchestrator uses the experiment's candidate settings;
without candidates it trains only the base. The benchmark overrides candidates
with its config so every method receives matched actions.

| Base strategy | Selection |
| --- | --- |
| `random` | Seeded sampling without replacement from the training lattice. |
| `furthest` | Seeded farthest-point sampling over the sphere. |
| `trajectory` | A seeded ring, mapped to the nearest unused lattice points. More views preserve the earlier trajectory prefix. |

Trajectory orientation/start phase use the experiment seed; elevation comes
from renderer metadata, defaulting to 20°. The seed controls camera selection,
not training randomness.

| Candidate strategy | Action |
| --- | --- |
| `blindspot` | One unused lattice point with the largest minimum distance to the base views. |
| `random` | Seeded sampling of unused lattice points. |
| `next` | Continue the seeded trajectory after a trajectory base; otherwise start at the beginning and skip base cameras. |
| `redundancy` | Base-view aliases used as controls; excluded from matched candidate comparisons. |

A candidate `count` of 6 means six independent base-plus-one-view actions, not
one reconstruction adding six views. Standalone reconstruction directories use
strategy and action number, such as `random-4`. Candidate indices are the
matching identity across methods, not their labels.

View the base cameras without rendering or training:

```bash
python experiment_viewer.py \
  --experiment random_3_seed_77 --object-id gamecube \
  --show-lattice --show-test-views
```

`--experiment` accepts an ID or JSON path. The viewer saves a PNG by default;
`--output` selects its path and `--show` opens an interactive window. It uses
object metadata for lattice size/elevation when available; `--lattice-size`
overrides size. Candidate cameras are not displayed. Trajectory plots show
the seeded ring and mark the first/most recent base camera.

## Matched benchmarking

Reports use PSNR and SSIM. The saved report under
`benchmarks/comparison_base_cloud_and_fresh_candidates/report/` is from an
earlier version and also contains LPIPS. Use `--dry-run` to validate a new plan.

The benchmark entry point is
[comparison_base_cloud_and_fresh_candidates.py](benchmarks/comparison_base_cloud_and_fresh_candidates.py).
Its matching configuration is
[comparison_base_cloud_and_fresh_candidates.json](benchmarks/comparison_base_cloud_and_fresh_candidates.json).
Each benchmark's generated data is kept in a same-named subfolder under
[benchmarks/](benchmarks/).

The comparison trains a shared base once (30,000 iterations by default), then
trains each selected candidate in two ways:

| Method | Candidate initialization | Candidate steps |
| --- | --- | ---: |
| `fresh` | Scratch | 30000 |
| `base-cloud-3k` | The exact shared base PLY, with a fresh optimizer | 3000 |

Both candidates use exactly the same base views, added view, and held-out test
corpus. The report includes absolute PSNR/SSIM, gains over the shared base,
paired gains versus fresh training, and training times. Candidate rankings and
selection regret are also reported when the context has multiple candidates.
Candidates are paired by their deterministic strategy/action IDs (for example
`random-1`); the benchmark verifies that both runs used the same training
cameras for each ID.

Validate a selected context from `ObjaverseRenderer/`.

```bash
python benchmarks/comparison_base_cloud_and_fresh_candidates.py \
  --object-id "Table" --experiment-id random_3_seed_77 --dry-run
```

Without filters, the `objects` and `experiments` lists in the matching config
are selected. The config must list only the experiments you want to run; by
default it lists two objects and six experiments. Repeat `--object-id` or
`--experiment-id` to select more than one and override the corresponding config
list. The script accepts `--views-root`,
`--experiments-dir`, `--fastgs-dir`, and `--python` when the standard paths
differ. A dry run validates the selected corpora and prints the planned matrix
without writing outputs or starting training.

Edit the matching JSON config to change `base_iterations`,
`fresh_candidate_iterations`, `adapted_candidate_iterations`, the candidate
actions, the `objects` and `experiments` lists, and adaptation schedule. The
benchmark rejects redundant-view controls because they are not candidate
comparisons. Different settings should use a separately named benchmark script
and matching config rather than mixing runs in one output folder.

### FastGS run-to-run variability

[fastgs_reconstruction_variability.py](benchmarks/fastgs_reconstruction_variability.py)
repeats selected `base` or candidate reconstructions using the orchestrator's
tight-bounding-box initialization. Configure `repetitions`, `objects`,
`experiments`, and `candidate_ids` in
[fastgs_reconstruction_variability.json](benchmarks/fastgs_reconstruction_variability.json).
The repetition count applies to every selected object/experiment/candidate for
the `random-bb-init` method. FastGS uses its existing default RNG initialization
for every training process; this benchmark does not set per-repetition training
seeds. Inputs must use normalized views and the tight-bounding-box seed protocol;
the orchestrator restores a missing seed from recorded metadata.

Each object/experiment gets one base reconstruction, which is preserved and
reused to initialize every selected candidate adaptation and repetition. It is
evaluated once. Selecting `base` includes this shared model as the first base
repetition. Base and candidate iteration counts follow `training_config.json`.
The report summarizes Gaussian counts and PSNR/SSIM means, population
standard deviations, and ranges for each selected target and method.

Preview the run plan.

```bash
python benchmarks/fastgs_reconstruction_variability.py --dry-run
```

Each execution writes to a new timestamped run directory under
`benchmarks/fastgs_reconstruction_variability/`. Reconstructions, per-run
`results.json` files, the config snapshot, `report.json`, and `report.txt` are
kept in that directory; an existing run directory is never reused or
overwritten.

Outputs are written under
`benchmarks/comparison_base_cloud_and_fresh_candidates/`:

```text
methods/<method>/reconstructions/<object>/<experiment>/...
methods/<method>/results/<object>/<experiment>/results.json
report/comparison.{json,csv,txt}
benchmark_config.json
benchmark_manifest.json
```

Rerunning the same command reuses complete checkpoints and metrics. Use
`--retrain` to rebuild checkpoints; changing the saved configuration is
rejected so that results from different protocols cannot be mixed. Evaluation uses the same test corpus and records checkpoint/camera provenance.
Rerunning the benchmark with the same configuration reuses completed training
and evaluation outputs and regenerates the report.

Positive PSNR/SSIM gain means improvement. The comparison's `delta_gain` is adapted gain minus fresh gain, so
negative values indicate worse gains after adaptation. Training times exclude
evaluation and rendering. Inspect rendered test images as well as metrics;
measured speed does not imply acceptable reconstruction quality or equivalent
fresh-training view-selection fidelity.

## Orchestration and evaluation

`orchestrator.py` reads its data/output paths from
[orchestrator_config.json](orchestrator_config.json). The configured `run_root`
contains the run manifest. The four data directories are relative to
`run_root` unless given as absolute paths. Relative `run_root`,
`experiments_dir`, `objects_manifest`, and `base_cloud_ply` paths resolve from
`ObjaverseRenderer/`.
The bundled configuration uses `/scratch/vc15/${USER}/fastgs-20-original-80-new`.
Set `FASTGS_SWEEP` to a name from [sweeps/](sweeps/) to use another one.
To preview the full schedule on the login node, run these from the repository root.

```bash
bash prepare_reconstruction.sh
bash reconstruct.sbatch --check-order
```

Preparation downloads a standalone roster of 100 screened G-buffer Objaverse
assets from the configured object manifest. It saves three distinct
experiments per object, sampled from the 10 definitions with seed 77, in
`run_manifest.json`. All 300 assignments are fixed across retries. Candidate
camera planning still uses the full suite, preserving camera assignments for
each experiment. The batch renders missing corpora and runs the assigned
experiments for one object before moving to the next.

For standalone runs, set the run root to your local data directory. With
no prepared assignments, the orchestrator discovers all GLBs and
experiments. An explicit experiment filter in a prepared sweep selects
the objects assigned that experiment.

```bash
python orchestrator.py \
  --object-id gamecube \
  --experiment_id random_3_seed_77 \
  --candidate_id random-1
```

The supported switches include `--retrain`, `--rerender`,
`--use-candidate-base [base-3k]`, `--do-not-evaluate`, `--redo`,
`--continue-on-error`, `--skip-failed-object`, and `--retries` (default: 2
retries after the initial attempt). Every completed reconstruction is evaluated
automatically. `--do-not-evaluate` disables evaluation and `--redo` recomputes
the scores. On resume, the evaluator reuses compatible results for the same
checkpoint, training cameras, and test data, including older results that
contain LPIPS. Existing reconstructions are reused unless
`--retrain` is specified;
missing or incomplete reconstructions are trained. `--rerender` forces corpus
generation. FastGS training and metric evaluation are retried up to the
configured count.
After retries are exhausted, the job is recorded as failed in its
`results.json`. Use `--continue-on-error` to proceed to other reconstructions
or `--skip-failed-object` to skip the object's remaining work and proceed to
the next object. A full prepared batch with `--skip-failed-object` saves and
reuses exclusions in `skipped_objects.json`. Remove an entry while the batch
is stopped to include that object again. Individual outcomes are recorded
with `status` and `evaluation_status` in `results.json`.
Candidate-base mode trains/reuses the regular `base/` reconstruction, then
adapts candidates for 3k steps from its PLY. If `base/` is missing, it is trained
first; a candidate-only run does not retrain an existing base. If the required
internally trained base still fails after retries, that experiment is marked
`status: "skipped"` in `results.json` and its candidate reconstructions are not
attempted. If
`base_cloud_ply` is set in `orchestrator_config.json`, that external PLY is used
directly instead and is never copied into the output tree or recorded in result
files. Without candidate-base mode, each candidate trains from scratch.

The result layout is:

```text
reconstructions/<object-id>/<experiment-id>/
  base/
    train/ours_<iteration>/renders/00000.png ...
    test/ours_<iteration>/renders/00000.png ...
  random-1/
  next-1/
  ...
results/<object-id>/<experiment-id>/results.json
```

FastGS locations, training budgets, and the small set of optimizer defaults
are in [training_config.json](training_config.json). `training_fastgs.py` uses
FastGS's native trainer for scratch training and the FastGS adapter for
PLY-initialized training. `evaluate_metrics.py` can also be run independently
to evaluate saved reconstructions. It runs FastGS's `render.py` on the selected
training cameras and the held-out cameras, then uses
[fastgs_metrics.py](fastgs_metrics.py) to score the held-out predictions
against their references. PNG numbering follows the order of the saved
training indices or the held-out camera manifest. New evaluations store PSNR
and SSIM as both per-view scores and averages in `results.json`.

### Supplementary cube-face test views

The eight held-out cameras sit on the cube corners. Six supplementary cameras
sit on the same orbit at the cube-face centers (+x, -x, +y, -y, +z, -z), so
held-out scores depend less on particular view directions. They are added to
existing corpora without changing any corpus file, the eight-view test
fingerprint, or the eight-view `metrics`:

```text
views/<object-id>/images/test_faces/000.png ... 005.png
views/<object-id>/global_transforms/transforms_test_faces.json
views/<object-id>/face_views.json   # receipt, written last
```

`render_face_views.py` reopens each object's saved `rendered_scene.blend`, so
lights, materials, normalization and Cycles settings are the corpus's own.
Without it, the scene is rebuilt from the GLB with the light energies recorded
in `metadata.json`. It renders on the recorded device (`render_device`).
Every object also re-renders stored corner view 000. If that render misses the
stored PNG by more than `--min-parity-psnr` (35 dB), the object is recorded
as failed in its receipt and gets no face views. The orbit center and distance
come from the stored corner cameras. The +z/-z cameras use world +Y as image up,
because the corpus's world-+Z-up rule is undefined at the poles.

`score_face_views.py` renders the face cameras from every complete checkpoint
in `results.json` with the pipelined evaluator's renderer and PSNR/SSIM code.
It adds `face_metrics[<name>]` (`averages`, `per_view` keyed `00000`–`00005`
in the face order above) and `face_metrics_provenance[<name>]`. It also stores
`metrics_14view[<name>]`: PSNR and SSIM averaged over all eight corner and six
face per-view scores, with their `view_counts`. These are recomputed from the
stored per-view scores on every run, so a training run can choose between
`metrics` (8 views) and `metrics_14view` (14 views). Redundant
candidates copy the base scores. Scores are reused while the checkpoint hash,
face-view fingerprint and scorer tag match, so reruns resume. Checkpoints are
read from `<run-root>/reconstructions/`, falling back to the recorded path.
Both stages take the run root's sync lock, so they refuse to run beside a
reconstruction batch or export of the same run. The orchestrator keeps these
fields when it resumes a run and drops them with retrained checkpoints. The Hub
export includes face scores and recomputed 14-view averages in result archives
when they match the current face views. View archives do not include the face images.

Submit one array job from the repository root. Each task takes one run root,
so up to four run roots (one per node) proceed in parallel. Rerun the same
command to resume:

```bash
runs=(fastgs-100-objects fastgs-20-original-80-new
      fastgs-new100-{a,b}-20261205 fastgs-new100-{c,d}-20261206
      fastgs-new100-{e,f}-20261207 fastgs-new100-{g,h}-20261208)
sbatch --array=0-$(( ${#runs[@]} - 1 ))%4 face_views.sbatch "${runs[@]/#//scratch/vc15/$USER/}"
```

Rendering is CPU-only (Cycles uses all 16 cores of a task); scoring needs the
GPU because the FastGS rasterizer is CUDA-only. For a quick check, run one run
root interactively on a GPU node with `--limit 2` on `render_face_views.py`.

`FACE_VIEWS_STAGE=render` or `score` runs one stage only. Whether the gain
labels use eight or fourteen held-out views is decided downstream.

### Sync views and scores from Slurm

Use the launcher from the cluster login node to prepare the configured sweep
and submit both jobs.

```bash
bash run_reconstruction_sync.sh
```

The launcher prints both job IDs. The sync job requests one CPU and zero GPUs
on the cluster's GPU partition. Its `afterany` dependency triggers export of
finished views and scored candidates when the GPU job exits, including on
timeout. After both jobs finish, run the same command to resume the sweep.
Run `bash run_reconstruction_sync.sh --help` to see the configured partition,
Hub repository, and dataset ID.

#### Two new 100-object sweeps

From the cluster checkout, launch both sweeps with their named configurations.

```bash
FASTGS_SWEEP=fastgs-new100-a-20261205 FASTGS_PIPELINED=1 bash run_reconstruction_sync.sh &
FASTGS_SWEEP=fastgs-new100-b-20261205 FASTGS_PIPELINED=1 bash run_reconstruction_sync.sh &
wait
```

Each sweep uses the corresponding directory under `/scratch/vc15/${USER}/`
and Hub prefix `runs/<sweep-name>/`. The two rosters contain 100 distinct
objects each and exclude the two preceding 100-object rosters and the
30-object extension. Each new sweep schedules 300 object/experiment pairs
and submits its own one-GPU job and dependent CPU sync job. Rerun the same
command for a sweep to resume it after its jobs exit.

#### Cohorts I–L

Cohorts I, J, K, and L use seed 20261212 and the same screening. They are
consecutive 100-asset ranges of one shuffled, screened sequence. They exclude
every earlier roster in `objects/`, including cohorts A–H. Launch them the same
way. Each one submits its own GPU job and sync job.

```bash
for cohort in i j k l; do
  FASTGS_SWEEP=fastgs-new100-${cohort}-20261212 FASTGS_PIPELINED=1 bash run_reconstruction_sync.sh &
done
wait
```

#### Cohorts M–R

Cohorts M to R (600 objects, seed 20261230) use the same screening and exclude
every earlier roster. `run_cohorts.sh` queues their six GPU jobs without sync
jobs. One job uploads all six at the end.

```bash
bash run_cohorts.sh         # six GPU jobs; run again after they end to resume
bash run_cohorts.sh faces   # six extra test views for 14-view labels
bash run_cohorts.sh sync    # one upload job for all six sweeps
```

Start each step after the jobs of the previous one have ended. Earlier
100-object sweeps reached 92 to 98 objects within the six-hour limit, so plan
a second `run_cohorts.sh` round. Each sweep is published under
`runs/<sweep-name>/`.

#### Reconstructions from scratch on a 300-view lattice

`bash full_reconstruction.sh` reconstructs 10 objects of cohort L with three
experiments each. Unlike the production sweeps, every candidate is trained
from scratch for 30,000 iterations instead of 3,000 iterations from the base,
and the training lattice has 300 views. The gains of the two protocols are
not interchangeable. All 14 test views are scored.

#### Every remaining pose as a candidate

`bash run_sphere_inference_sync.sh` takes 10 random objects of cohort L with
their three experiments and reconstructs one candidate for every lattice pose
outside the base views. Candidates start from the base like in the production
sweeps. All 14 test views are scored. `--dry-run` shows the selection.

Both scripts submit a GPU job and a sync job. Run the same command again to
resume, and use `--help` for the options.

#### Pipelined reconstruction

`FASTGS_PIPELINED=1 bash run_reconstruction_sync.sh` opts into the pipeline
for a prepared sweep. Blender renders one object ahead on six CPU threads.
FastGS trains the current object and renders train and test predictions on the
GPU. The CPU stage saves the prediction PNGs and scores the held-out views
while the next model trains. The queue holds at most two pending checkpoints.
Canonical train and test PNGs are stored once in the object’s view directory.
The resume path backfills missing predictions from existing checkpoints and
reuses compatible scores. For a targeted backfill, run the standalone
`evaluate_metrics.py` with its object, experiment, and reconstruction filters.

The pipeline records the renderer device in new view metadata and reuses
complete corpora on resume. It publishes model directories and score receipts
atomically. The sync job publishes the finished scores and shared view corpora.

#### Hugging Face environment

The sync job uses the login shell's `python`. Set `FASTGS_SYNC_PYTHON` to
an absolute interpreter path to use a specific environment. Install `zstd`
and `huggingface_hub` in the sync environment, and run
`hf auth login` with a [fine-grained token](https://huggingface.co/settings/tokens)
with write access to the private dataset. The sync job needs access to the
saved token, run directory, and Hub storage over HTTPS.

```bash
python -m pip install 'huggingface_hub>=1,<2'
hf auth login
```

#### Single-object cluster pilot

Choose a GLB already present in the configured `objects_root`, using its
filename stem as the object ID. `--experiment-id` limits the pilot to one
experiment. Omit it to run the full experiment suite for that object.

```bash
python3 -B submit_reconstruction_sync.py \
  --cpu-partition PARTITION --repo YOUR_ORG/fastgs-data \
  --dataset-id wood-box-sync --object-id 'Wood Box' \
  --experiment-id random_3_seed_77
```

A fresh pilot renders with scene normalization and bounding-box initialization
under `<run_root>/.fastgs-sync/pilots/pilot-wood-box-sync/`. It reads the source
GLB from the configured location. The export only scans that pilot's outputs
and publishes under `runs/pilot-wood-box-sync/`. To pull it, use
`--dataset-id pilot-wood-box-sync`. Use a new dataset ID to test a new renderer
change from scratch. Reusing the same ID resumes the same pilot.

The submission prints both Slurm job IDs. To check the pilot, verify that the
GPU log finishes the selected experiment and the CPU log records a Hub
revision with one views archive and one scores archive. For a `--stage-only`
pilot, use the staging directory printed at submission with the `publish`
command below.

#### Manual export

Copy the `views` and `results` trees into a local run directory, keeping the
relative paths. Only PNGs, global transforms, scene metadata, and
`results.json` files are needed. Include `run_manifest.json` for a prepared
sweep so the exporter can apply its saved assignments. From the workstation,
run the exporter with the copied paths and the job ID. Use `stage` without `--repo` to stop
after packaging, or `sync` with `--repo` to upload.

```bash
python3 -B ObjaverseRenderer/sync_reconstruction.py sync \
  --run-root "$local_run" --views-root "$local_run/views" \
  --results-root "$local_run/results" --staging-dir "$local_run/staging" \
  --dataset-id "$dataset_id" --job-id "$job_id" --repo "$hf_repo"
```

#### Archives and workstation pulls

The CPU job writes a staged index and `.tar.zst` archives to
`.fastgs-sync/<dataset-id>/` under the GPU job's output root. Each object has
independent view and score archives. The export includes camera manifests,
referenced train and test PNGs, scene metadata, and predictor-ready PSNR and
SSIM scores. Older records can also carry LPIPS scores through export.
Cluster-local source paths are omitted or made relative in the exported
JSON. Reconstruction directories, including prediction PNGs and point clouds,
stay on the cluster. The uploader
uses the Hub index to skip unchanged payloads and publishes the index and
changed archives in one commit. The CPU job log records the revision and the
number and size of the archives submitted.

Use `submit_reconstruction_sync.py --stage-only` with its partition and dataset
arguments when the sync node has no outbound HTTPS. Run the following from the
transfer host with access to the staged directory.
The same command retries a failed upload from an earlier CPU job. For automatic
transfer, schedule it on that host after `index.json` exists. Repeated runs
are safe, and the uploader skips data already present on the Hub.

```bash
python3 -B ObjaverseRenderer/sync_reconstruction.py publish \
  --repo "$hf_repo" \
  --staging-dir "$run_root/.fastgs-sync/$dataset_id"
```

On a workstation with `zstd` and `huggingface_hub`, authenticate with a read
token and pull into a dedicated directory. Add `--revision COMMIT_SHA` for a
specific snapshot, or schedule the same command on the workstation to follow
`main`. The pull command verifies archives and switches `current` only after
the requested revision is ready. It retains previous revisions and hard-links
unchanged files. Treat this directory as a read-only dataset and write training
outputs elsewhere.

```bash
python3 -B ObjaverseRenderer/sync_reconstruction.py pull \
  --repo "$hf_repo" --dataset-id "$dataset_id" --destination "$HOME/fastgs-data"

cd Reconstruction-Gain-Predictor
python dataset.py --views-root "$HOME/fastgs-data/current/views" \
  --results-root "$HOME/fastgs-data/current/results" --output data/manifest.jsonl
```

## Implementation layout

| Module | Responsibility |
| --- | --- |
| `orchestrator.py`, `orchestrator_config.json` | Dataset discovery, candidate selection, manifests, paths, and experiment execution. |
| `training_fastgs.py`, `training_config.json` | FastGS scratch/adaptation training launcher and defaults. |
| `benchmarks/` | One executable script per benchmark, matching JSON config, report helpers, and same-named output folders. |
| `fastgs_adapter.py`, `fastgs_schedule.py` | PLY initialization and the adaptation loop/schedule. |
| `gaussian_initialization.py` | Optional cached extra-Gaussian initialization. |
| `sampling.py` | Training lattice, fixed test directions, base/candidate selection. |
| `select_cohort.py` | Screened, seeded selection of new object rosters disjoint from every prior roster, plus sweep configs. |
| `face_views.py`, `render_face_views.py`, `face_views_blender.py`, `score_face_views.py` | Supplementary cube-face test views: cameras, Blender rendering with parity check, checkpoint scoring. |

Generated objects, corpora, reconstruction/results trees, benchmark outputs,
and Python caches are excluded by `.gitignore` for the standard output names.

## Limits

The current implementation does not resume intermediate optimization states,
expose independent optimizer seeds, or create a separate validation split.
It evaluates one held-out test corpus. Parameter tuning and a final unbiased
quality assessment require separate validation/test data. Warm quality and
faithfulness to fresh candidate rankings must be assessed separately before
using warm gains as labels for fresh-training view selection.
