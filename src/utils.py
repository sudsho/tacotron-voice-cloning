"""generic helpers: yaml loader, seeding, simple logging."""
import os
import random
import logging
import yaml

import numpy as np
import torch


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_logger(name="tacotron"):
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        h.setFormatter(fmt)
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def device_auto():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
