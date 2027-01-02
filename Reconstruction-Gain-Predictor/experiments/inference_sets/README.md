# Inference on the two extra test sets

> **Old label rules, do not compare with current results.** Since 2027-01-02 the classes are 0 (redundant views only), 0–.25, .25–.5, .5–1, 1–2
> and > 2 dB, candidates with an average gain below 0 dB are dropped everywhere, and models of single test views ignore views below 0 dB
> ([rules](../../src/data/gain_rules.py), [current results](../../baselines/BASELINES.md)). Everything below was made before that, with other classes, with the
> candidates at or below 0 dB in the rankings, and with seeds 77–79. It uses the old checkpoints.

Runs the saved best models on two sets from the Hub dataset `NiklasKoch/reconstruction_gains`
(folder `runs/`, revision `8c128617a430fc88380c3283f3e34e363b3d72e4`). Nothing is trained.
Both sets hold the same 10 objects of test cohort L, with 30 contexts.

| Set | Hub folder | Candidates | Labels |
| --- | --- | --- | --- |
| `sphere` | `sphere-inference-new100-l-seed78-n10` | 2,747: every other camera of the 100-camera lattice | base 30k steps, candidate 3k steps from the base (as in training) |
| `full` | `full-reconstruction-inference-set` | 300: 10 per context, new renders on a 300-camera lattice | base and candidate 30k steps from scratch |

The two protocols differ, so results are never pooled. The 60 redundant candidates of `full` are
0 dB by definition and are left out. `cohort` in the outputs is a reference: the usual ten
candidates of cohort L in the same contexts as `sphere`.

## Files

- `projection.py` rebuilds the training PCA and standardization (`output/projection.pt`).
- `score.py` scores all models and simple rules, and checks labels, features and saved predictions.
- `output/` (local only): `summary.csv`, `paired_deltas.csv`, `per_context.csv`, `score.log`.

## Run

From `Reconstruction-Gain-Predictor/`. The saved models of [fastgs_ijkl_split](../fastgs_ijkl_split/README.md#reproduce-the-results),
[per_view_gain](../per_view_gain/README.md) and [ssim_gain](../ssim_gain/README.md) have to exist. Install DA3 and DINOv3 with
`bash cluster/prepare.sh experiments/inference_sets/output/runtime-1.1 dinov3` and put the LVSM weights into `output/`.

`data/inference-sets/<set>/` holds the `results/` and `views/` of each set and its manifest:

```bash
pull() {    # set, Hub folder
  python3 -B ../ObjaverseRenderer/sync_reconstruction.py pull --repo NiklasKoch/reconstruction_gains --dataset-id "$2" \
    --revision 8c128617a430fc88380c3283f3e34e363b3d72e4 --destination "data/inference-sets/hf/$1"
  mkdir -p "data/inference-sets/$1"
  ln -s "../hf/$1/current/results" "../hf/$1/current/views" "data/inference-sets/$1/"
}
pull sphere sphere-inference-new100-l-seed78-n10
pull full full-reconstruction-inference-set
for set in sphere full; do
  D=data/inference-sets/$set
  python dataset.py --results-root $D/results --views-root $D/views --metrics-key metrics_14view --output $D/view14.jsonl
done
```

```bash
O=experiments/inference_sets/output
python -m src.features.tokens --dataset data/inference-sets/sphere/view14.jsonl \
  --runtime $O/runtime-1.1 --output $O/tokens-sphere --device cpu    # view tokens come from data/fastgs-ijkl-full/tokens-v3.pt
python -m src.features.tokens --dataset data/inference-sets/full/view14.jsonl \
  --runtime $O/runtime-1.1 --output $O/tokens-full --device cpu --extra dinov3,lvsm \
  --lvsm-checkpoint $O/lvsm_scene_encoder_decoder_res512.pt   # about 1.8 h on the CPU
python experiments/inference_sets/projection.py
python experiments/inference_sets/score.py
```

## Results, PSNR gain

Means over contexts, objects and seeds 77-79. Top-1 uses the dynamic tiers.

| Method | Sphere Spearman | Sphere regret (dB) | Sphere top-1 | Full Spearman | Full regret (dB) | Full top-1 |
| --- | --- | --- | --- | --- | --- | --- |
| `views_poses` | .629 | .286 | 62.8 % | .550 | .226 | 43.7 % |
| `hl_reg_wide` | .513 | .340 | 58.9 % | .514 | .230 | 43.0 % |
| `mean` | .511 | .353 | 59.1 % | .492 | .255 | 45.8 % |
| Unseen hull surface | .366 | .361 | - | .478 | .283 | - |
| Farthest camera | .378 | .495 | - | .425 | .506 | - |
| Random | 0 | .637 | - | 0 | .790 | - |

With 10 objects the intervals are wide. On `full` the lead of `views_poses` over the hull rule is
not significant in PSNR. The hull rule scores all candidates the same in 6 contexts; tied top candidates
count with their expected gain, and a fully tied ranking has Spearman 0. `views_poses` is given the test cameras.
