import os
import torch
import random
import numpy as np

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def save_model(models: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
    torch.save({k: v.state_dict() for k, v in models.items()}, path)

def load_model(models: dict, path: str, map_location=None):
    state = torch.load(path, map_location=map_location)
    for k, v in models.items():
        if k in state:
            v.load_state_dict(state[k])
    return models
