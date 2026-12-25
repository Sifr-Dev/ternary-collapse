import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


# Keep the loader worker pool small so the runs fit a shared GPU host.
def num_workers() -> int:
    return min(2, os.cpu_count() or 2)
