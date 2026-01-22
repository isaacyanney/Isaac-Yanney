from __future__ import annotations

import os
import random
import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    
    Args:
        seed: Random seed value
        deterministic: Enable deterministic CUDA operations (slower but reproducible)
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Backward compatibility alias
def set_seed(seed: int = 42):
    """Legacy function - use seed_everything() instead."""
    seed_everything(seed, deterministic=True)
    print(f"✓ Random seed set to {seed} (reproducible mode enabled)")

