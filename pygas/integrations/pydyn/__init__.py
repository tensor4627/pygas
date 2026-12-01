"""Optional PyDyn sampling plugin. Engine modules load only when requested."""

from importlib import import_module


_EXPORTS = {
    "PyGASForceModel": "._adapter",
    "BiasedForceEvaluator": "._adapter",
    "save_checkpoint": "._checkpoint",
    "load_checkpoint": "._checkpoint",
    "PairedCheckpointWriter": "._checkpoint",
    "MaskedMeanDistanceUmbrella": "._masked",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
