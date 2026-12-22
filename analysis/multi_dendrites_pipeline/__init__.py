"""Multi-dendrites pipeline package."""


def main(*args, **kwargs):
    from .multi_dendrites_pipeline import main as _main
    return _main(*args, **kwargs)


__all__ = ["main"]
