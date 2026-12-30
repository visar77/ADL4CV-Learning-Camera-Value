"""Reads tokens.pt (tokens.py) for a list of samples and reduces its features with PCA fitted on training rows."""
import torch

from lvsm_features import context_identity, feature_identity
from src.utils.file_io import image_hashes
from src.utils.geometry import RELATIVE_POSE_DIM
from .hull import HULL_COLUMNS
from .texture import TEXTURE_COLUMNS
from .tokens import CHANNELS, COMPATIBLE_FORMATS, EXTRA_SHAPES, FORMAT, LAYERS, VIEW_GRID

HEURISTICS = ("novel_pixel_fraction", "novel_surface_fraction")  # hull columns that rank without training
PCA_DIM = 64  # per token block of a candidate
VIEW_PCA, GRID_PCA = 64, 8  # per context view and backbone, per grid cell


def load_da3(path, samples, rows, synthetic, extra=()):
    """Per-sample DA3 (and extra-backbone) blocks, zeros outside `rows`, joined by image-and-camera fingerprint."""
    hashes = image_hashes([samples[i] for i in rows])
    keys = {i: feature_identity(samples[i], hashes) for i in rows}
    n = len(samples)
    d = dict(hull=torch.zeros(n, len(HULL_COLUMNS)), geometry=torch.zeros(n, 20),
             texture=torch.zeros(n, len(TEXTURE_COLUMNS)), visible=torch.zeros(n, len(LAYERS), 1024),
             context=torch.zeros(n, 1024))
    for name in extra:
        d[f"visible_{name}"], d[f"context_{name}"] = torch.zeros(n, *EXTRA_SHAPES[name]), torch.zeros(n, EXTRA_SHAPES[name][1])
    if synthetic:
        generator = torch.Generator().manual_seed(0)
        target = torch.tensor(rows)
        for field, block in d.items():
            draw = torch.rand if field in ("hull", "geometry", "texture") else torch.randn
            block[target] = draw(len(rows), *block.shape[1:], generator=generator)
        return d, {"synthetic": True, "extras": list(extra)}
    cache = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)  # v3 caches are several GB
    if cache.get("format") not in COMPATIBLE_FORMATS:
        raise ValueError(f"{path} is not a {FORMAT} cache. Re-run src.features.tokens.")
    absent = [name for name in extra if name not in cache["extras"]]
    if absent:
        raise ValueError(f"{path} has no {', '.join(absent)} tokens. Extract them with tokens.py --extra.")
    index = {k: j for j, k in enumerate(cache["keys"])}
    missing = sum(keys[i] not in index for i in rows)
    if missing:
        raise ValueError(f"DA3 cache misses {missing} development actions (images or cameras differ).")
    order = torch.tensor([index[keys[i]] for i in rows])
    target = torch.tensor(rows)
    contexts = cache["context_index"][order]
    for field in ("hull", "geometry", "visible", "texture"):
        d[field][target] = cache[field][order].float()
    d["context"][target] = cache["context_tokens"][contexts, -1].float()
    for name in extra:
        d[f"visible_{name}"][target] = cache[f"visible_{name}"][order].float()
        d[f"context_{name}"][target] = cache[f"context_tokens_{name}"][contexts, -1].float()
    return d, {"identity": cache["identity"], "identities": cache["identities"], "spec": cache["spec"],
               "extra_specs": cache["extra_specs"], "stats": cache["stats"], "extras": list(extra)}


VIEW_BACKBONES = ("da3", "dinov3", "lvsm")


def load_view_contexts(path, samples, rows, names=VIEW_BACKBONES, grid=False, synthetic=False):
    """Candidate-independent per-view encodings (tokens.py v3) for the contexts of `rows`.

    Returns a dict with context_of [n] (row -> context, -1 outside rows), views [C] (views per context),
    offsets [C + 1] into the flat per-view arrays, and per backbone name: tokens [sum V, channels] (last
    layer) and, with grid, grid [sum V, VIEW_GRID**2, channels] (half precision) and grid_foreground
    [sum V, VIEW_GRID**2].
    Views follow each sample's context order, the order of its relative pose tokens."""
    hashes = image_hashes([samples[i] for i in rows])
    first = {}
    for i in rows:
        first.setdefault(context_identity(samples[i], hashes), i)
    local = {key: j for j, key in enumerate(first)}
    context_of = torch.full((len(samples),), -1, dtype=torch.long)
    for i in rows:
        context_of[i] = local[context_identity(samples[i], hashes)]
    views = torch.tensor([len(samples[i].context_poses) for i in first.values()])
    out = dict(context_of=context_of, views=views, offsets=torch.cat((torch.zeros(1, dtype=torch.long), views.cumsum(0))))
    channels = {"da3": CHANNELS, **{n: shape[1] for n, shape in EXTRA_SHAPES.items()}}
    cells = VIEW_GRID * VIEW_GRID
    if synthetic:
        generator = torch.Generator().manual_seed(0)
        total = int(views.sum())
        for name in names:
            out[name] = dict(tokens=torch.randn(total, channels[name], generator=generator))
            if grid:
                out[name].update(grid=torch.randn(total, cells, channels[name], generator=generator).half(),
                                 grid_foreground=torch.rand(total, cells, generator=generator))
        return out
    cache = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    if "context_view_offsets" not in cache:
        raise ValueError(f"{path} has no per-view context encodings. Re-run src.features.tokens (format v3).")
    index = {k: j for j, k in enumerate(cache["keys"])}
    actions = [index.get(feature_identity(samples[i], hashes)) for i in first.values()]
    if None in actions:
        raise ValueError(f"View cache misses {actions.count(None)} contexts (images or cameras differ).")
    contexts = cache["context_index"][torch.tensor(actions)]
    cached = cache["context_view_offsets"]
    if not torch.equal(cached[contexts + 1] - cached[contexts], views):
        raise ValueError("View cache and samples disagree on the number of context views.")
    flat = torch.cat([torch.arange(int(cached[c]), int(cached[c + 1])) for c in contexts])
    for name in names:
        suffix = "" if name == "da3" else f"_{name}"
        out[name] = dict(tokens=cache[f"context_view_tokens{suffix}"][flat, -1].float())
        if grid:
            out[name].update(grid=cache[f"context_view_grid{suffix}"][flat].reshape(len(flat), cells, -1),
                             grid_foreground=cache[f"context_view_grid_foreground{suffix}"][flat].reshape(len(flat), cells).float())
    return out


def pca(blocks, training):
    """Project each token block on its top PCA_DIM training components (exact eigendecomposition)."""
    out = []
    for block in blocks:
        x = block.double()
        center = x[training].mean(0)
        centered = x[training] - center
        _, vectors = torch.linalg.eigh(centered.T @ centered)
        out.append(((x - center) @ vectors[:, -PCA_DIM:].flip(1)).float())
    return torch.cat(out, 1)


def token_blocks(d, name):
    """Visible blocks per layer plus the last-layer context block."""
    visible = d["visible" if name == "da3" else f"visible_{name}"]
    return [visible[:, j] for j in range(visible.shape[1])] + [d["context" if name == "da3" else f"context_{name}"]]


def fit_pca(x, training, dim, chunk=65536):
    """Project x [n, c] on the top `dim` principal components of x[training], in chunks (x may be half)."""
    rows = training.nonzero().squeeze(1)
    center = torch.zeros(x.shape[1], dtype=torch.float64)
    for part in rows.split(chunk):
        center += x[part].double().sum(0)
    center /= len(rows)
    covariance = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64)
    for part in rows.split(chunk):
        centered = x[part].double() - center
        covariance += centered.T @ centered
    vectors = torch.linalg.eigh(covariance)[1][:, -dim:].flip(1)
    return torch.cat([((x[part].double() - center) @ vectors).float() for part in torch.arange(len(x)).split(chunk)])


def view_inputs(view_contexts, train_contexts, context_pose, vmax, grid=False):
    """Per-context padded view features [C, Vmax, F] and masks [C, Vmax]: PCA blocks, grid blocks, context-frame pose."""
    views, offsets = view_contexts["views"], view_contexts["offsets"]
    owner = torch.repeat_interleave(torch.arange(len(views)), views)
    training = train_contexts[owner]
    blocks = []
    for name in VIEW_BACKBONES:
        block = view_contexts[name]
        blocks.append(fit_pca(block["tokens"], training, VIEW_PCA))
        if grid:
            cells = block["grid_foreground"]
            reduced = fit_pca(block["grid"].flatten(0, 1), (training[:, None] & (cells > 0)).flatten(), GRID_PCA)
            reduced = reduced.reshape(*cells.shape, GRID_PCA) * (cells > 0)[..., None]  # empty cells stay zero
            blocks += [reduced.flatten(1), cells]
    features = torch.cat(blocks, 1)
    center, std = features[training].mean(0), features[training].std(0).clamp_min(1e-5)
    features = (features - center) / std
    padded = torch.zeros(len(views), vmax, features.shape[1] + RELATIVE_POSE_DIM)
    mask = torch.arange(vmax)[None] < views[:, None]
    padded[mask] = torch.cat((features, context_pose[mask]), 1)
    return padded, mask
