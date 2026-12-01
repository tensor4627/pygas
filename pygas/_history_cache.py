"""Track the committed histories observed by pyGAS's derived model caches."""

from .base.bias import (MetaDGaussianGridBias, MetaDGaussianNeighborListBias,
                        WTMetaDGaussianCachedHistoryBias, WTMetaDGaussianCachedWeightsBias)


class HistoryCaches:
    def __init__(self, model):
        self.callbacks = []
        self.history = ()
        for module in model.modules():
            name = getattr(module, "original_name", type(module).__name__)
            if isinstance(module, (WTMetaDGaussianCachedHistoryBias, WTMetaDGaussianCachedWeightsBias)) or name in (
                "WTMetaDGaussianCachedHistoryBias", "WTMetaDGaussianCachedWeightsBias",
            ):
                self.callbacks.append(module.reset_cache)
            elif isinstance(module, MetaDGaussianNeighborListBias) or name in (
                "MetaDGaussianNeighborListBias", "WTMetaDGaussianNeighborListBias",
            ):
                self.callbacks.append(lambda module=module: self._reset_neighbor_list(module))
            elif isinstance(module, MetaDGaussianGridBias) or name in (
                "MetaDGaussianGridBias", "WTMetaDGaussianGridBias",
            ):
                if module.cached_history_size != 0:
                    raise ValueError("Python runtime requires a MetaD grid built with zero initial hills")
                initial_grid = module.grid.detach().clone()
                self.callbacks.append(lambda module=module, grid=initial_grid: self._reset_grid(module, grid))

    @staticmethod
    def _reset_neighbor_list(module):
        module.cache_valid = False
        module.cached_history_size = -1
        module.cached_indices = module.cached_indices.new_empty((0,))
        module.cached_center.zero_()
        module.rebuild_count = 0

    @staticmethod
    def _reset_grid(module, grid):
        module.grid.copy_(grid)
        module.cached_history_size = 0
        module.grid_update_count = 0

    def reset(self):
        for reset in self.callbacks:
            reset()

    def record(self, state):
        self.history = tuple((name, value, value._version) for name, value in state.items())

    def changed(self, state):
        return len(state) != len(self.history) or any(
            state.get(name) is not value or value._version != version
            for name, value, version in self.history
        )
