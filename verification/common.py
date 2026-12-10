"""Shared helpers for the verification cases."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402


def observed_order(errors, sizes):
    e, s = np.asarray(errors, float), np.asarray(sizes, float)
    return np.log(e[:-1] / e[1:]) / np.log(s[:-1] / s[1:])


def save_json(name, data):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))

    with open(os.path.join(RESULTS, name + ".json"), "w") as f:
        json.dump(data, f, indent=2, default=conv)


def report(case, checks):
    """checks: list of (description, passed). Prints and returns overall pass."""
    print(f"\n=== {case} ===")
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {desc}")
    ok = all(c for _, c in checks)
    print(f"  -> {'PASSED' if ok else 'FAILED'}")
    return ok
