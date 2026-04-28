from base.bias import *
from base.colvar import *
from base.switch import *
from base.combine import *
from base.neighbor import *
from base.modify import *
from base.utils import *
from base.registry import CV_REGISTRY, BIAS_REGISTRY, NEIGHBOR_REGISTRY, MODEL_REGISTRY
from base.builder import build_and_save, make_example_input

CV_REGISTRY.update({
    "CoordNum": CoordNum,
    "Q4": Q4,
    "Q6": Q6,
    "Q6new": Q6new,
    "Volume": Volume,
    "CellParam6d": CellParam6d,
    "Tetrahedral": Tetrahedral,
    "EnvSim": EnvSim,
    "GeoCenter": GeoCenter,
    "GroupVector": GroupVector,
    "ZoneSelect": ZoneSelect,
    "Torsion": Torsion,
    "PeriodicTorsion": PeriodicTorsion,
    "PairwiseDistanceMean": PairwiseDistanceMean,
    "IdxSelection": IdxSelection,
    "PairEntropy": PairEntropy,
    "Wasserstein1D": Wasserstein1D,
    "NEPDescriptor3b": NEPDescriptor3b,
    "NEPDescriptor3bOptimized": NEPDescriptor3bOptimized,
    "GaussianDiscriminator": GaussianDiscriminator,
})

BIAS_REGISTRY.update({
    "MetaDGaussianBias": MetaDGaussianBias,
    "MetaDPDGaussianBias": MetaDPDGaussianBias,
    "MetaOptGaussianBias": MetaOptGaussianBias,
    "FlexibleWallBias": FlexibleWallBias,
    "FastWTMetaDGaussianBias": FastWTMetaDGaussianBias,
    "FFWTMetaDGaussianBias": FFWTMetaDGaussianBias,
    "FFWTPDMetaDGaussianBias": FFWTPDMetaDGaussianBias,
    "WTMetaDGaussianBias": WTMetaDGaussianBias,
})

NEIGHBOR_REGISTRY.update({
    "PCVectorLB": PCVectorLB,
    "PCVectorTypesFilter": PCVectorTypesFilter,
})

MODEL_REGISTRY.update({
    "MetaD": TorchMetaD,
    "WTMetaD": TorchWTMetaD,
    "MetaDObs": TorchMetaDObs,
    "MetaCell": TorchMetaCell,
    "AddForce": AddForce,
    "PathSampling": TorchPathSampling,
})