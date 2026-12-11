"""Run the verification cases and write results/summary.md.

Usage: python run_all.py [all|fv|fe|3d]
"""
import importlib
import os
import time

from common import RESULTS

CASES = [
    ("v1_infiltration_1d", "1-D transient infiltration (exact solution)"),
    ("v2_unsaturated_2d", "2-D transient/steady unsaturated flow (exact solution)"),
    ("v3_dry_soil_infiltration", "dry-soil infiltration benchmark (mass balance)"),
    ("v4_rectangular_dam", "Rectangular dam, exact discharge (seepage face)"),
    ("fe_v1_infiltration_1d", "FEM: 1-D transient infiltration (exact solution)"),
    ("fe_v2_unsaturated_2d", "FEM: 2-D transient/steady unsaturated flow (exact solution)"),
    ("fe_v3_dry_soil_infiltration", "FEM: dry-soil infiltration benchmark"),
    ("fe_v4_rectangular_dam", "FEM: Rectangular dam vs exact"),
    ("v5_uncertain_boundary", "Uncertain (flux/head switching) boundary, FV + FEM (exact solutions)"),
    ("v6_swcc_models", "SWCC models: vG, Gardner, Haverkamp, Brooks-Corey, Fredlund-Xing (FV + FEM)"),
    ("fe3_v1_unsaturated_3d", "3-D FEM: transient/steady unsaturated flow in a box (exact solution)"),
    ("fe3_v2_boundaries_3d", "3-D FEM: seepage face (dam) and uncertain boundary (column)"),
]


def main(which="all"):
    """which: 'all', 'fv' (finite volume only), 'fe' (2-D and 3-D finite
    elements) or '3d' (3-D finite elements only). Comparison checks against
    other runs (FE vs FV, 3-D vs 2-D) use their saved results if present."""
    if which == "3d":
        cases = [c for c in CASES if c[0].startswith("fe3_")]
    else:
        cases = [c for c in CASES if which == "all" or c[0][:2] in ("v5", "v6")
                 or (which == "fe") == c[0].startswith("fe")]
    lines = ["# Verification summary", "", "| Case | Result | Time [s] |", "|---|---|---|"]
    all_ok = True
    for mod_name, title in cases:
        t0 = time.time()
        ok = importlib.import_module(mod_name).run()
        all_ok &= ok
        lines.append(f"| {title} | {'PASS' if ok else 'FAIL'} | {time.time() - t0:.0f} |")
    lines += ["", f"Overall: **{'ALL PASSED' if all_ok else 'SOME FAILED'}**",
              "", "Figures and per-case JSON metrics are in this folder."]
    fname = "summary.md" if which == "all" else f"summary_{which}.md"
    with open(os.path.join(RESULTS, fname), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    return all_ok


if __name__ == "__main__":
    import sys
    raise SystemExit(0 if main(sys.argv[1] if len(sys.argv) > 1 else "all") else 1)
