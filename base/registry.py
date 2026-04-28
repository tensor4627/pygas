from typing import Type, Dict
import torch

CV_REGISTRY:       Dict[str, Type[torch.nn.Module]] = {}
BIAS_REGISTRY:     Dict[str, Type[torch.nn.Module]] = {}
NEIGHBOR_REGISTRY: Dict[str, Type[torch.nn.Module]] = {}
MODEL_REGISTRY:    Dict[str, Type[torch.nn.Module]] = {}
