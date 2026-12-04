from typing import Dict

import torch

from pygas.base.neighbor import PCVectorLB

class Bias(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @staticmethod
    def _float_buffer(buffer: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return buffer.to(device=ref.device, dtype=ref.dtype)

    @staticmethod
    def _index_buffer(buffer: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return buffer.to(device=ref.device)

class MetaDGaussianBias(Bias):
    def __init__(self,sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor):
        super().__init__()
        self.register_buffer("sigma",sigma.flatten())
        self.register_buffer("weight",weight.flatten())
        self.register_buffer("scale",scale.flatten())
        self.register_buffer("sigma2",self.sigma**2)
        self.register_buffer("valuable_cv_idx", self.scale.nonzero().reshape(-1))
        self.register_buffer("val_sigma", self.sigma[self.valuable_cv_idx])
        self.register_buffer("val_sigma2", self.val_sigma**2)

    def get_sigma(self):
        return self.sigma
    
    def calculate_ord_bias(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        weight = self._float_buffer(self.weight, cv)
        safe_val_delta_cv = safe_delta_cv[:,valuable_cv_idx]

        multi_dim_gaussians = safe_val_delta_cv**2/(2*val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        ord_biases = weight*(torch.exp(-gaussians))
        return ord_biases
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        return ord_biases.sum()
class MetaDPDGaussianBias(MetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,pdl:torch.Tensor):
        super().__init__(sigma,weight,scale)
        self.register_buffer("pdl",pdl.reshape(-1,2))
        self.register_buffer("s0",torch.mean(self.pdl,1))
        self.register_buffer("smax",self.pdl[:,1]-self.pdl[:,0])

    def calculate_ord_bias(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        s0 = self._float_buffer(self.s0, cv)
        smax = self._float_buffer(self.smax, cv)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        weight = self._float_buffer(self.weight, cv)
        safe_delta_cv_pd = safe_delta_cv-smax*torch.round((safe_delta_cv-s0)/smax)
        safe_val_delta_cv = safe_delta_cv_pd[:,valuable_cv_idx]
        multi_dim_gaussians = safe_val_delta_cv**2/(2*val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        ord_biases = weight*(torch.exp(-gaussians))
        return ord_biases
    
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        return ord_biases.sum()
class WTMetaDGaussianBias(MetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,temp,bias_factor:float=1000):
        super().__init__(sigma,weight,scale)
        self.bias_factor = bias_factor
        self.temper = temp
        self.kb = 8.617343E-5 #eV/K


    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        ord_biases = self.calculate_ord_bias(cv,cv_traj)
        well_temper_factors = torch.exp(-bias_traj/(self.kb*self.temper*(self.bias_factor-1)))
        return (well_temper_factors*ord_biases).sum()


class WTMetaDGaussianCachedWeightsBias(MetaDGaussianBias):
    """Exact WTMetaD that refreshes tempering weights only when history grows.

    GPU-Sampling histories are append-only.  Caching removes one exponential
    over the complete history from every MD step without changing the Gaussian
    kernel or the deposited-hill feedback rule.
    """

    def __init__(
        self,
        sigma: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        temp: float,
        bias_factor: float = 1000.0,
    ):
        super().__init__(sigma, weight, scale)
        if temp <= 0.0 or bias_factor <= 1.0:
            raise ValueError("WTMetaD requires temp > 0 and bias_factor > 1")
        self.bias_factor = float(bias_factor)
        self.temper = float(temp)
        self.kb = 8.617343e-5
        self.register_buffer("cached_tempering", torch.empty(0, dtype=sigma.dtype))
        self.cached_history_size = -1
        self.weight_refresh_count = 0

    @torch.jit.export
    def reset_cache(self) -> None:
        """Clear warmed history before saving or starting a different run."""
        self.cached_tempering = self.cached_tempering.new_empty((0,))
        self.cached_history_size = -1
        self.weight_refresh_count = 0

    def forward(
        self, cv: torch.Tensor, cv_traj: torch.Tensor, bias_traj: torch.Tensor
    ) -> torch.Tensor:
        history_size = bias_traj.size(0)
        if self.cached_history_size != history_size:
            self.cached_tempering = torch.exp(
                -bias_traj.detach()
                / (self.kb * self.temper * (self.bias_factor - 1.0))
            )
            self.cached_history_size = history_size
            self.weight_refresh_count += 1
        ord_biases = self.calculate_ord_bias(cv, cv_traj)
        tempering = self.cached_tempering.to(device=cv.device, dtype=cv.dtype)
        return (tempering * ord_biases).sum()


class WTMetaDGaussianCachedHistoryBias(MetaDGaussianBias):
    """Exact WTMetaD with cached internal-dtype CV history and tempering weights.

    Pair this module with ``WTMetaDProcedure`` configured with
    ``cast_history_internal_dtype=False``.  GPU-Sampling keeps its float64 ABI,
    while append-only histories are converted only after a hill is deposited.
    """

    def __init__(
        self,
        sigma: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        temp: float,
        bias_factor: float = 1000.0,
    ):
        super().__init__(sigma, weight, scale)
        if temp <= 0.0 or bias_factor <= 1.0:
            raise ValueError("WTMetaD requires temp > 0 and bias_factor > 1")
        self.bias_factor = float(bias_factor)
        self.temper = float(temp)
        self.kb = 8.617343e-5
        self.register_buffer(
            "cached_cv_traj", torch.empty((0, sigma.numel()), dtype=sigma.dtype)
        )
        self.register_buffer("cached_tempering", torch.empty(0, dtype=sigma.dtype))
        self.cached_history_size = -1
        self.history_refresh_count = 0

    @torch.jit.export
    def reset_cache(self) -> None:
        """Clear warmed history before saving or starting a different run."""
        self.cached_cv_traj = self.cached_cv_traj.new_empty((0, self.sigma.numel()))
        self.cached_tempering = self.cached_tempering.new_empty((0,))
        self.cached_history_size = -1
        self.history_refresh_count = 0

    def forward(
        self, cv: torch.Tensor, cv_traj: torch.Tensor, bias_traj: torch.Tensor
    ) -> torch.Tensor:
        history_size = bias_traj.size(0)
        if self.cached_history_size != history_size:
            self.cached_cv_traj = cv_traj.detach().to(device=cv.device, dtype=cv.dtype)
            self.cached_tempering = torch.exp(
                -bias_traj.detach().to(device=cv.device, dtype=cv.dtype)
                / (self.kb * self.temper * (self.bias_factor - 1.0))
            )
            self.cached_history_size = history_size
            self.history_refresh_count += 1
        ord_biases = self.calculate_ord_bias(cv, self.cached_cv_traj)
        weight = self._float_buffer(self.cached_tempering, cv)
        return (weight * ord_biases).sum()


class MetaDGaussianCutoffBias(MetaDGaussianBias):
    """Fixed-height MetaD with a radial cutoff in sigma-normalized CV space.

    ``cutoff_factor`` is the Mahalanobis radius
    ``sqrt(sum_i((delta_cv_i / sigma_i)**2))``. Hills outside this radius
    contribute zero bias and force.
    """

    def __init__(
        self,
        sigma: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        cutoff_factor: float = 5.0,
    ):
        if cutoff_factor <= 0.0:
            raise ValueError("cutoff_factor must be positive")
        super().__init__(sigma, weight, scale)
        self.cutoff_factor = float(cutoff_factor)
        self.cutoff_arg = 0.5 * self.cutoff_factor * self.cutoff_factor

    def _candidate_indices(self, cv: torch.Tensor, cv_traj: torch.Tensor) -> torch.Tensor:
        return torch.arange(cv_traj.size(0), device=cv_traj.device, dtype=torch.long)

    def _active_terms(
        self, cv: torch.Tensor, cv_traj: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        candidate_indices = self._candidate_indices(cv, cv_traj)
        candidate_cv = torch.index_select(cv_traj, 0, candidate_indices)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        weight = self._float_buffer(self.weight, cv)
        delta = candidate_cv - cv.unsqueeze(0)
        val_delta = delta[:, valuable_cv_idx]
        gaussian_arg = torch.sum(val_delta**2 / (2.0 * val_sigma2), 1)
        local_active = torch.nonzero(gaussian_arg < self.cutoff_arg).reshape(-1)
        active_indices = torch.index_select(candidate_indices, 0, local_active)
        active_arg = torch.index_select(gaussian_arg, 0, local_active)
        return weight * torch.exp(-active_arg), active_indices

    def calculate_ord_bias(self, cv: torch.Tensor, cv_traj: torch.Tensor) -> torch.Tensor:
        ord_biases, _ = self._active_terms(cv, cv_traj)
        return ord_biases

    def forward(
        self, cv: torch.Tensor, cv_traj: torch.Tensor, bias_traj: torch.Tensor
    ) -> torch.Tensor:
        ord_biases, _ = self._active_terms(cv, cv_traj)
        return ord_biases.sum()


class WTMetaDGaussianCutoffBias(MetaDGaussianCutoffBias):
    """Well-tempered MetaD using the same active indices for CV and bias history."""

    def __init__(
        self,
        sigma: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        temp: float,
        bias_factor: float = 1000.0,
        cutoff_factor: float = 5.0,
    ):
        super().__init__(sigma, weight, scale)
        if temp <= 0.0 or bias_factor <= 1.0:
            raise ValueError("WTMetaD requires temp > 0 and bias_factor > 1")
        self.bias_factor = float(bias_factor)
        self.temper = float(temp)
        self.kb = 8.617343e-5

    def forward(
        self, cv: torch.Tensor, cv_traj: torch.Tensor, bias_traj: torch.Tensor
    ) -> torch.Tensor:
        ord_biases, active_indices = self._active_terms(cv, cv_traj)
        active_bias = torch.index_select(bias_traj, 0, active_indices)
        tempering = torch.exp(
            -active_bias / (self.kb * self.temper * (self.bias_factor - 1.0))
        )
        return (tempering * ord_biases).sum()


class MetaDGaussianNeighborListBias(MetaDGaussianCutoffBias):
    """Fixed-height MetaD with a cached Gaussian neighbor list and Verlet skin."""

    def __init__(
        self,
        sigma: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        cutoff_factor: float = 5.0,
        skin_factor: float = 1.0,
    ):
        if skin_factor <= 0.0:
            raise ValueError("skin_factor must be positive")
        super().__init__(sigma, weight, scale)
        self.skin_factor = float(skin_factor)
        self.list_factor = self.cutoff_factor + self.skin_factor
        self.list_arg = 0.5 * self.list_factor * self.list_factor
        self.skin2 = self.skin_factor * self.skin_factor
        self.register_buffer("cached_center", torch.zeros_like(self.sigma))
        self.register_buffer("cached_indices", torch.empty(0, dtype=torch.long))
        self.cached_history_size = -1
        self.cache_valid = False
        self.rebuild_count = 0

    def _cache_needs_rebuild(self, cv: torch.Tensor, history_size: int) -> bool:
        if (not self.cache_valid) or self.cached_history_size != history_size:
            return True
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma = self._float_buffer(self.val_sigma, cv)
        cached_center = self._float_buffer(self.cached_center, cv)
        movement = (cv - cached_center)[valuable_cv_idx] / val_sigma
        return bool(torch.sum(movement * movement) >= self.skin2)

    def _candidate_indices(self, cv: torch.Tensor, cv_traj: torch.Tensor) -> torch.Tensor:
        history_size = cv_traj.size(0)
        if self._cache_needs_rebuild(cv, history_size):
            detached_cv = cv.detach()
            valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, detached_cv)
            val_sigma2 = self._float_buffer(self.val_sigma2, detached_cv)
            delta = cv_traj - detached_cv.unsqueeze(0)
            val_delta = delta[:, valuable_cv_idx]
            gaussian_arg = torch.sum(val_delta**2 / (2.0 * val_sigma2), 1)
            self.cached_indices = torch.nonzero(gaussian_arg < self.list_arg).reshape(-1)
            self.cached_center.copy_(
                detached_cv.to(
                    device=self.cached_center.device, dtype=self.cached_center.dtype
                )
            )
            self.cached_history_size = history_size
            self.cache_valid = True
            self.rebuild_count += 1
        return self.cached_indices


class WTMetaDGaussianNeighborListBias(MetaDGaussianNeighborListBias):
    """Well-tempered MetaD with a cached Gaussian neighbor list and Verlet skin."""

    def __init__(
        self,
        sigma: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        temp: float,
        bias_factor: float = 1000.0,
        cutoff_factor: float = 5.0,
        skin_factor: float = 1.0,
    ):
        super().__init__(sigma, weight, scale, cutoff_factor, skin_factor)
        if temp <= 0.0 or bias_factor <= 1.0:
            raise ValueError("WTMetaD requires temp > 0 and bias_factor > 1")
        self.bias_factor = float(bias_factor)
        self.temper = float(temp)
        self.kb = 8.617343e-5

    def forward(
        self, cv: torch.Tensor, cv_traj: torch.Tensor, bias_traj: torch.Tensor
    ) -> torch.Tensor:
        ord_biases, active_indices = self._active_terms(cv, cv_traj)
        active_bias = torch.index_select(bias_traj, 0, active_indices)
        tempering = torch.exp(
            -active_bias / (self.kb * self.temper * (self.bias_factor - 1.0))
        )
        return (tempering * ord_biases).sum()


class MetaDGaussianGridBias(Bias):
    """Two-dimensional MetaD evaluated from a precomputed regular grid.

    The grid contains the complete bias accumulated by an initial append-only
    history.  New hills are deposited by bilinearly distributing a sampled
    Gaussian kernel to the four grid nodes surrounding the hill centre.  The
    grid stores the bias and both analytic CV derivatives.  Bias and gradient
    are bilinearly interpolated from four nodes, with the interpolated analytic
    gradient supplied to autograd, so cost is independent of hill count.

    This is an explicitly approximate, non-periodic two-CV implementation.  A
    model must be built with the same history prefix that GPU-Sampling will
    load, and the sampled CV must remain inside the supplied grid bounds.
    """

    def __init__(
        self,
        sigma: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        grid_min: torch.Tensor,
        grid_spacing: torch.Tensor,
        initial_grid: torch.Tensor,
        update_offsets: torch.Tensor,
        update_kernel: torch.Tensor,
        initial_history_size: int,
    ):
        super().__init__()
        if sigma.numel() != 2 or scale.numel() != 2:
            raise ValueError("MetaDGaussianGridBias currently requires exactly two CVs")
        if not bool(torch.isfinite(scale).all()) or bool((scale == 0).any()):
            raise ValueError("MetaD grid requires two finite, nonzero scale entries")
        if grid_min.numel() != 2 or grid_spacing.numel() != 2:
            raise ValueError("grid_min and grid_spacing must each contain two entries")
        if (
            not bool(torch.isfinite(grid_min).all())
            or not bool(torch.isfinite(grid_spacing).all())
            or bool((grid_spacing <= 0).any())
        ):
            raise ValueError("MetaD grid requires finite bounds and positive finite spacing")
        if (
            initial_grid.dim() != 3
            or initial_grid.size(0) != 3
            or initial_grid.size(1) < 2
            or initial_grid.size(2) < 2
        ):
            raise ValueError(
                "initial_grid must contain bias, dV/dCV0, and dV/dCV1 channels"
            )
        if update_offsets.dim() != 2 or update_offsets.size(1) != 2:
            raise ValueError("update_offsets must have shape (n, 2)")
        if (
            update_kernel.dim() != 2
            or update_kernel.size(0) != 3
            or update_kernel.size(1) != update_offsets.size(0)
        ):
            raise ValueError("update_kernel must have shape (3, n_offsets)")
        if initial_history_size < 0:
            raise ValueError("initial_history_size must be non-negative")
        self.register_buffer("sigma", sigma.flatten())
        self.register_buffer("weight", weight.flatten())
        self.register_buffer("scale", scale.flatten())
        self.register_buffer("grid_min", grid_min.flatten())
        self.register_buffer("grid_spacing", grid_spacing.flatten())
        self.register_buffer("grid", initial_grid.clone())
        self.register_buffer("update_offsets", update_offsets.to(dtype=torch.long))
        self.register_buffer("update_kernel", update_kernel)
        self.register_buffer(
            "interpolation_offsets", torch.tensor([0, 1], dtype=torch.long)
        )
        self.cached_history_size = int(initial_history_size)
        self.grid_update_count = 0

    def _hill_multiplier(self, bias_value: torch.Tensor) -> torch.Tensor:
        return self._float_buffer(self.weight, bias_value)[0]

    def _check_grid_bounds(self, cv: torch.Tensor) -> None:
        grid_min = self._float_buffer(self.grid_min, cv)
        spacing = self._float_buffer(self.grid_spacing, cv)
        coordinates = (cv - grid_min) / spacing
        invalid = ~torch.isfinite(coordinates) | (coordinates < 0)
        invalid0 = invalid[..., 0] | (coordinates[..., 0] > self.grid.size(1) - 1)
        invalid1 = invalid[..., 1] | (coordinates[..., 1] > self.grid.size(2) - 1)
        if bool(invalid0.any() | invalid1.any()):
            raise RuntimeError("MetaD grid CV is outside the configured grid bounds")

    def _deposit_hill(self, hill_cv: torch.Tensor, multiplier: torch.Tensor) -> None:
        grid_min = self._float_buffer(self.grid_min, hill_cv)
        spacing = self._float_buffer(self.grid_spacing, hill_cv)
        coordinates = (hill_cv - grid_min) / spacing
        lower = torch.floor(coordinates).to(dtype=torch.long)
        fraction = coordinates - lower.to(dtype=coordinates.dtype)
        offsets = self._index_buffer(self.update_offsets, hill_cv)
        kernel = self._float_buffer(self.update_kernel, hill_cv)
        grid_shape0 = self.grid.size(1)
        grid_shape1 = self.grid.size(2)

        for corner0 in range(2):
            for corner1 in range(2):
                centre0 = lower[0] + corner0
                centre1 = lower[1] + corner1
                target0 = offsets[:, 0] + centre0
                target1 = offsets[:, 1] + centre1
                valid = (
                    (target0 >= 0)
                    & (target0 < grid_shape0)
                    & (target1 >= 0)
                    & (target1 < grid_shape1)
                )
                active = torch.nonzero(valid).reshape(-1)
                target0 = torch.index_select(target0, 0, active)
                target1 = torch.index_select(target1, 0, active)
                corner_weight0 = fraction[0] if corner0 == 1 else 1.0 - fraction[0]
                corner_weight1 = fraction[1] if corner1 == 1 else 1.0 - fraction[1]
                corner_weight = multiplier * corner_weight0 * corner_weight1
                for channel in range(3):
                    values = torch.index_select(kernel[channel], 0, active)
                    self.grid[channel].index_put_(
                        (target0, target1), values * corner_weight, accumulate=True
                    )

    def _refresh_grid(self, cv_traj: torch.Tensor, bias_traj: torch.Tensor) -> None:
        history_size = cv_traj.size(0)
        if history_size < self.cached_history_size:
            raise RuntimeError(
                "MetaD grid model contains more hills than the supplied history"
            )
        if history_size > self.cached_history_size:
            self._check_grid_bounds(cv_traj[self.cached_history_size:])
            for hill_index in range(self.cached_history_size, history_size):
                hill_cv = cv_traj[hill_index].detach().to(
                    device=self.grid.device, dtype=self.grid.dtype
                )
                bias_value = bias_traj[hill_index].detach().to(
                    device=self.grid.device, dtype=self.grid.dtype
                )
                self._deposit_hill(hill_cv, self._hill_multiplier(bias_value))
            self.grid_update_count += history_size - self.cached_history_size
            self.cached_history_size = history_size

    def _interpolate(self, cv: torch.Tensor) -> torch.Tensor:
        grid_min = self._float_buffer(self.grid_min, cv)
        spacing = self._float_buffer(self.grid_spacing, cv)
        grid = self._float_buffer(self.grid, cv)
        coordinates = (cv - grid_min) / spacing
        lower = torch.floor(coordinates).to(dtype=torch.long)
        fraction = coordinates - lower.to(dtype=cv.dtype)
        offsets = self._index_buffer(self.interpolation_offsets, cv)
        index0 = torch.clamp(lower[0] + offsets, 0, grid.size(1) - 1)
        index1 = torch.clamp(lower[1] + offsets, 0, grid.size(2) - 1)
        patch = torch.index_select(torch.index_select(grid, 1, index0), 2, index1)
        weights0 = torch.stack((1.0 - fraction[0], fraction[0]))
        weights1 = torch.stack((1.0 - fraction[1], fraction[1]))
        weights = weights0[:, None] * weights1[None, :]
        value = torch.sum(patch[0] * weights)
        gradient = torch.sum(patch[1:] * weights.unsqueeze(0), dim=(1, 2))
        return value.detach() + torch.sum(gradient * (cv - cv.detach()))

    def forward(
        self, cv: torch.Tensor, cv_traj: torch.Tensor, bias_traj: torch.Tensor
    ) -> torch.Tensor:
        self._check_grid_bounds(cv)
        self._refresh_grid(cv_traj, bias_traj)
        return self._interpolate(cv)


class WTMetaDGaussianGridBias(MetaDGaussianGridBias):
    """Well-tempered two-CV grid using stored deposition-time bias values."""

    def __init__(
        self,
        sigma: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        temp: float,
        bias_factor: float,
        grid_min: torch.Tensor,
        grid_spacing: torch.Tensor,
        initial_grid: torch.Tensor,
        update_offsets: torch.Tensor,
        update_kernel: torch.Tensor,
        initial_history_size: int,
    ):
        if temp <= 0.0 or bias_factor <= 1.0:
            raise ValueError("WTMetaD requires temp > 0 and bias_factor > 1")
        super().__init__(
            sigma,
            weight,
            scale,
            grid_min,
            grid_spacing,
            initial_grid,
            update_offsets,
            update_kernel,
            initial_history_size,
        )
        self.bias_factor = float(bias_factor)
        self.temper = float(temp)
        self.kb = 8.617343e-5

    def _hill_multiplier(self, bias_value: torch.Tensor) -> torch.Tensor:
        weight = self._float_buffer(self.weight, bias_value)[0]
        return weight * torch.exp(
            -bias_value / (self.kb * self.temper * (self.bias_factor - 1.0))
        )
    

class FFWTPDMetaDGaussianBias(WTMetaDGaussianBias):
    def __init__(self, sigma:torch.Tensor,weight:torch.Tensor,scale:torch.Tensor,temp,pdl:torch.Tensor,bias_factor:float=1000):
        super().__init__(sigma,weight,scale,temp,bias_factor)
        self.kb = 8.617343E-5 #eV/K
        self.register_buffer("pdl",pdl.reshape(-1,2))
        self.register_buffer("s0", torch.mean(self.pdl,1))
        self.register_buffer("smax", self.pdl[:,1]-self.pdl[:,0])


    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor,bias_traj:torch.Tensor)->torch.Tensor:
        safe_cv_traj = cv_traj
        safe_delta_cv = safe_cv_traj-cv.unsqueeze(0)
        s0 = self._float_buffer(self.s0, cv)
        smax = self._float_buffer(self.smax, cv)
        valuable_cv_idx = self._index_buffer(self.valuable_cv_idx, cv)
        val_sigma2 = self._float_buffer(self.val_sigma2, cv)
        weight = self._float_buffer(self.weight, cv)
        safe_delta_cv_pd = safe_delta_cv-smax*torch.round((safe_delta_cv-s0)/smax) 
        safe_val_delta_cv = safe_delta_cv_pd[:,valuable_cv_idx]

        multi_dim_gaussians = safe_val_delta_cv**2/(2*val_sigma2)
        gaussians = torch.sum(multi_dim_gaussians,1)
        ord_biases = weight*(torch.exp(-gaussians))
        well_temper_factors = torch.exp(-bias_traj/(self.kb*self.temper*(self.bias_factor-1)))
        return (well_temper_factors*ord_biases).sum()


class FlexibleWallBias(Bias):
    def __init__(self, lowerbound:torch.Tensor, upbound:torch.Tensor,lowerk:torch.Tensor, upk:torch.Tensor,lstep:torch.Tensor,rstep:torch.Tensor,interval:int,lgrow:int=0,ugrow:int=0):
        super().__init__()
        self.register_buffer("lowerbound", lowerbound)
        self.register_buffer("upbound", upbound)
        self.register_buffer("lowerk", lowerk)
        self.register_buffer("upk", upk)
        self.register_buffer("lstep", lstep)
        self.register_buffer("rstep", rstep)
        self.interval = interval
        self.lgrow = lgrow
        self.ugrow = ugrow
        self.step_count = 0
        
    def forward(self,cv:torch.Tensor,cv_traj:torch.Tensor)->torch.Tensor:
        lowerbound = self._float_buffer(self.lowerbound, cv)
        upbound = self._float_buffer(self.upbound, cv)
        lowerk_base = self._float_buffer(self.lowerk, cv)
        upk_base = self._float_buffer(self.upk, cv)
        lstep = self._float_buffer(self.lstep, cv)
        rstep = self._float_buffer(self.rstep, cv)
        lower = lowerbound+cv_traj.shape[0]*lstep
        uper = upbound+cv_traj.shape[0]*rstep
        lowerk = lowerk_base*(1+cv_traj.shape[0]*self.lgrow)
        upk = upk_base*(1+cv_traj.shape[0]*self.ugrow)
        biasl = 0.5*lowerk*torch.minimum(cv-lower,torch.zeros_like(cv))**2
        biasr = 0.5*upk*torch.minimum(uper-cv,torch.zeros_like(cv))**2
        return (biasl+biasr).sum()


class MaskedMeanDistanceUmbrella(torch.nn.Module):
    """Mean directed MIC-edge distance with explicitly masked padding."""
    __constants__ = ['neighbor_protocol', 'center', 'stiffness']
    neighbor_protocol: str

    def __init__(self, center: float, stiffness: float):
        super().__init__()
        import math
        if not math.isfinite(center) or not math.isfinite(stiffness) or stiffness < 0:
            raise ValueError('Finite center and nonnegative finite stiffness required')
        self.neighbor_protocol = 'masked_pairs_v1'
        self.center = float(center)
        self.stiffness = float(stiffness)
        self.vectors = PCVectorLB(internal_dtype=None)
        self.register_buffer('virial_order', torch.tensor([0,4,8,1,2,5,3,6,7], dtype=torch.int64))

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pos = inputs['positions'].clone().requires_grad_(True)
        cell = inputs['cell'].clone().requires_grad_(True)
        mask = inputs['pair_mask']
        vector = self.vectors(pos, cell, inputs['side_array'])
        # Mask before taking the norm. Padding must not create a singular norm
        # derivative or sample an arbitrary physical edge.
        safe = torch.cat((torch.ones_like(vector[:, :1]), torch.zeros_like(vector[:, 1:])), dim=1)
        vector = torch.where(mask.unsqueeze(-1), vector, safe)
        lengths = torch.linalg.vector_norm(vector, dim=1)
        total = torch.where(mask, lengths, torch.zeros_like(lengths)).sum()
        count = inputs['pair_count'].to(dtype=pos.dtype).clamp(min=1)
        cv = (total/count).reshape(1)
        bias = .5*self.stiffness*(cv-self.center).square().sum()
        bias = bias + 0.0*(pos.sum()+cell.sum())
        bias = torch.clamp(bias, min=1e-42, max=1e84)-1e-42
        bias.backward()
        pg = pos.grad
        hg = cell.grad
        assert pg is not None and hg is not None
        result = dict(inputs)
        result['cv_now'] = cv.detach()
        result['bias'] = bias.detach().clone()
        result['forces'] = -pg
        result['virial'] = (cell.T @ (-hg)).flatten()[self.virial_order]
        return result
