"""Image texture statistics of the observed context foreground (no model involved).

Silhouette edges against the black background would dominate gradients, so only
interior foreground pixels (the alpha mask eroded by EROSION pixels) are measured.
"""
import numpy as np

CONTEXT_COLUMNS = ("fg_gradient_mean", "fg_gradient_p90", "fg_laplacian_mean",
                   "fg_luminance_std", "fg_color_std", "fg_textured_fraction")
VISIBLE_COLUMNS = ("visible_gradient_mean", "visible_laplacian_mean")
TEXTURE_COLUMNS = CONTEXT_COLUMNS + VISIBLE_COLUMNS
EROSION = 2
TEXTURED = .05  # gradient magnitude (luminance in [0, 1] per pixel) counted as textured
LUMA = np.array([.299, .587, .114], np.float32)


def erode(masks, steps=EROSION):
    out = masks.copy()
    for _ in range(steps):
        padded = np.pad(out, ((0, 0), (1, 1), (1, 1)))
        out = out & padded[:, :-2, 1:-1] & padded[:, 2:, 1:-1] & padded[:, 1:-1, :-2] & padded[:, 1:-1, 2:]
    return out


def texture_maps(colors, masks, patch):
    """Context statistics [6] and per-patch gradient/Laplacian energy [2, views * side * side].

    colors: [V, R, R, 3] alpha-premultiplied RGB in [0, 1]; masks: [V, R, R] bool; R divisible by patch.
    """
    views, size = masks.shape[:2]
    side = size // patch
    luminance = colors @ LUMA
    padded = np.pad(luminance, ((0, 0), (1, 1), (1, 1)), mode="edge")
    gx = (padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]) / 2
    gy = (padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1]) / 2
    gradient = np.sqrt(gx * gx + gy * gy)
    laplacian = np.abs(4 * luminance - padded[:, 1:-1, 2:] - padded[:, 1:-1, :-2]
                       - padded[:, 2:, 1:-1] - padded[:, :-2, 1:-1])
    interior = erode(masks)
    if interior.any():
        g, lap = gradient[interior], laplacian[interior]
        context = (g.mean(), np.quantile(g, .9), lap.mean(), luminance[interior].std(),
                   colors[interior].std(0).mean(), (g > TEXTURED).mean())
    else:
        context = (0.,) * len(CONTEXT_COLUMNS)
    count = interior.reshape(views, side, patch, side, patch).sum((2, 4))
    energy = [np.where(count > 0, (m * interior).reshape(views, side, patch, side, patch).sum((2, 4))
                       / np.maximum(count, 1), 0.).reshape(-1) for m in (gradient, laplacian)]
    return np.asarray(context, np.float32), np.stack(energy).astype(np.float32)


def visible_texture(weights, energy):
    """Projection-weighted patch energy; weights sum to one over covered cells, else zero."""
    return energy @ weights
