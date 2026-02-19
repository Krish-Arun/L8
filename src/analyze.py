import numpy as np

def mean_entropy(records):
    ent = [r["entropy"].mean().item() for r in records]
    return np.mean(ent)
