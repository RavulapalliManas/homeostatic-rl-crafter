"""Run identity for summary.json: a hash of the package source and parameter counts per module."""
import hashlib
import os

import numpy as np


def code_sha():
    """sha256 over every .py file of the organism package (sorted by path)."""
    root = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for d, _, files in sorted(os.walk(root)):
        for f in sorted(files):
            if f.endswith(".py"):
                h.update(os.path.relpath(os.path.join(d, f), root).encode())
                h.update(open(os.path.join(d, f), "rb").read())
    return h.hexdigest()[:16]


def param_counts(params, n_seeds):
    """Parameter count per top-level module for one seed (params are stacked over seeds on axis 0)."""
    import jax
    tree = params.get("params", params)
    out = {k: int(sum(np.prod(x.shape) for x in jax.tree.leaves(v)) // n_seeds) for k, v in tree.items()}
    out["total"] = int(sum(out.values()))
    return out
