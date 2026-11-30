"""Predict reconstruction gain from context images and candidate cameras."""

__all__ = ["GainEstimator"]


def __getattr__(name):
    if name in __all__:
        import predict

        return getattr(predict, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
