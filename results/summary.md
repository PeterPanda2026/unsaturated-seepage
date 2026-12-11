# Verification summary

| Case | Result | Time [s] |
|---|---|---|
| 1-D transient infiltration (exact solution) | PASS | 116 |
| 2-D transient/steady unsaturated flow (exact solution) | PASS | 31 |
| dry-soil infiltration benchmark (mass balance) | PASS | 494 |
| Rectangular dam, exact discharge (seepage face) | PASS | 102 |
| FEM: 1-D transient infiltration (exact solution) | PASS | 57 |
| FEM: 2-D transient/steady unsaturated flow (exact solution) | PASS | 32 |
| FEM: dry-soil infiltration benchmark | PASS | 101 |
| FEM: Rectangular dam vs exact | PASS | 134 |
| Uncertain (flux/head switching) boundary, FV + FEM (exact solutions) | PASS | 18 |
| SWCC models: vG, Gardner, Haverkamp, Brooks-Corey, Fredlund-Xing (FV + FEM) | PASS | 48 |
| 3-D FEM: transient/steady unsaturated flow in a box (exact solution) | PASS | 230 |
| 3-D FEM: seepage face (dam) and uncertain boundary (column) | PASS | 157 |

Overall: **ALL PASSED**

Figures and per-case JSON metrics are in this folder.
