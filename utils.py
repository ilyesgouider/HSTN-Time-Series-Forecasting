import numpy as np
import torch

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())