__all__ = ("Hydra", "Label", "load_model")


def __getattr__(name: str):
    if name == "Label":
        from .label import Label

        return Label
    if name in ("Hydra", "load_model"):
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
