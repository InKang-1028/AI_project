"""
One seed for the whole project (src/constants.py: SEED).

Every random step takes its seed from SEED: data splits, classifier training,
video-like noise, resampling, permutation importance, YOLO fine-tuning.
`set_seed()` also seeds the global generators (random, numpy, torch) at the
start of each entry point, for library code that draws without a seed.
"""

import random

import numpy as np

from src.common.constants import SEED


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def use_all_cores():
    """
    Use every CPU core this process may run on. The server sets OMP_NUM_THREADS=1,
    which leaves torch (YOLO pre/post-processing) on one core of the six we have.
    """
    import os
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        import cv2
        cv2.setNumThreads(cores)
    except ImportError:
        pass
    try:
        import torch
        torch.set_num_threads(cores)
    except ImportError:
        pass
    return cores
