# End-to-End Clinical CT to Adaptive 3D Octree Pipeline (Python + MATLAB)

![Status](https://img.shields.io/badge/Status-Validated%20End--to--End-brightgreen)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![MATLAB](https://img.shields.io/badge/MATLAB-R2020b%2B-0076A8?logo=mathworks&logoColor=white)
![Octree](https://img.shields.io/badge/Octree-Morton%20Hash%20%7C%2026--Nbr%202%3A1-blue)
![Max Depth](https://img.shields.io/badge/Max%20Depth-10%20(1024%C2%B3)-orange)
![License](https://img.shields.io/badge/License-MIT-green)

A two-stage scientific pipeline that converts clinical CT volumes (`.nii`, `.nii.gz`) into millimeter-scale, watertight, outward-oriented binary STL meshes in **Python** (`bone_to_stl.py`), then partitions and validates them as 2:1-balanced, Morton-keyed adaptive 3D octrees up to depth 10 ($1024^3$) in **MATLAB** (`octree.m`).

## Abstract

Dense uniform voxelization of clinical CT bone anatomy scales cubically as $\mathcal{O}(N^3)$, requiring over $1.07 \times 10^9$ cells at $N = 1024$. At the same time, naive surface extraction from medical volumes often introduces anisotropic spacing errors, open/non-manifold edges, speckle noise, and inconsistent triangle winding that break downstream inside-outside spatial queries. This repository delivers a unified, validated two-stage architecture developed at **Ferdowsi University of Mashhad**:

- **Stage 1 (`python_ct_to_stl/`)**: Converts NIfTI CT volumes or masks into clean, watertight, outward-oriented IEEE-754 binary STL files in physical millimeters using Hounsfield Unit (HU) or Otsu segmentation, 26-connected component filtering, affine-aware Marching Cubes, optional Taubin smoothing, and independent NumPy binary STL re-import verification with schema-versioned JSON provenance.
- **Stage 2 (`matlab_octree/`)**: Ingests the binary STL (or `.step`/`.stp`/`.nii`/micro-CT `.tif` stacks) into a pointerless 64-bit Morton-keyed hash-table octree with compact Struct-of-Arrays (SoA) storage, exact 13-axis Separating Axis Theorem (SAT) triangle-box overlap testing, Sutherland-Hodgman clipped area-weighted surface normals, ray-parity / Generalized Winding Number (GWN) classification, verified 26-neighborhood 2:1 balancing, and memory-bounded Y-slab streaming validation with exact point-to-triangle Chamfer and Hausdorff distances.

On the included clinical elbow joint CT bone (`Elbow_Joint_Region_CT.nii` $\rightarrow$ `Elbow_Joint_Region_CT_bone.stl`, `251,502` triangles), the pipeline achieves `IoU = 0.8174` / `Dice = 0.8995` / `98.87%` leaf reduction at depth 8 (`259.56 s`), and `IoU = 0.9435` / `Dice = 0.9709` / `Chamfer = 0.1310 mm` / `Hausdorff = 0.7900 mm` / `99.67%` leaf reduction at depth 10 (`3,551,500` leaves vs. `1,073,741,824` dense voxels) with `0` 2:1 balance violations.

**Keywords:** Adaptive Octree, Medical CT Reconstruction, Hounsfield Unit Segmentation, Marching Cubes, Morton Z-Order Curve, 13-Axis SAT, Generalized Winding Number, 26-Neighbor 2:1 Balancing, Python, MATLAB.

---

## Table of Contents

1. [Installation & Requirements](#1-installation--requirements)
2. [Repository Structure & Operating Modes](#2-repository-structure--operating-modes)
3. [System Architecture](#3-system-architecture)
4. [Stage 1 — HU Segmentation & Connected Component Filtering (Python)](#4-stage-1--hu-segmentation--connected-component-filtering-python)
5. [Stage 1 — Affine-Aware Marching Cubes & Binary STL Verification (Python)](#5-stage-1--affine-aware-marching-cubes--binary-stl-verification-python)
6. [Stage 2 — Morton Bit-Interleaving & Pointerless Hash Table (MATLAB)](#6-stage-2--morton-bit-interleaving--pointerless-hash-table-matlab)
7. [Stage 2 — 13-Axis SAT Overlap & Clipped Area-Weighted Normals (MATLAB)](#7-stage-2--13-axis-sat-overlap--clipped-area-weighted-normals-matlab)
8. [Stage 2 — Ray Parity, GWN & Full 26-Neighbor 2:1 Balancing (MATLAB)](#8-stage-2--ray-parity-gwn--full-26-neighbor-21-balancing-matlab)
9. [Stage 2 — Y-Slab Streaming Validation & Visualization Suite (MATLAB)](#9-stage-2--y-slab-streaming-validation--visualization-suite-matlab)
10. [How to Run](#10-how-to-run)
11. [Results & Media](#11-results--media)
12. [Validation & Reproducibility](#12-validation--reproducibility)
13. [Academic Attribution, Team, License & Citation](#13-academic-attribution-team-license--citation)

---

## 1. Installation & Requirements

### 1.1 Stage 1: Python (`python_ct_to_stl/`)

Requires **Python ≥ 3.11**.

```powershell
cd python_ct_to_stl
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| Package | Role |
| --- | --- |
| `numpy` | Array math, binary STL encoding, independent STL verification |
| `nibabel` | NIfTI reading (affine, `pixdim`, units) and mask writing |
| `scikit-image` | `marching_cubes`, connected components |
| `scipy` | Hole filling, neighborhood statistics |
| `trimesh` | Vertex welding, hole repair, Taubin smoothing, cross-check audit |

### 1.2 Stage 2: MATLAB (`matlab_octree/`)

| Component | Requirement / Notes |
| --- | --- |
| MATLAB release | R2020b or newer recommended (`arguments`, `tiledlayout`, `exportgraphics`) |
| Required toolboxes (core `.stl`) | None (base MATLAB only) |
| Optional toolboxes (`.step`/`.stp`) | Partial Differential Equation Toolbox (`fegeometry`, `generateMesh`) |
| Optional functions (`.nii`/`.nii.gz`) | Image Processing Toolbox (`niftiread`, `niftiinfo`, `graythresh`, `smooth3`) |
| Random seed / determinism | Fully deterministic; no stochastic sampling in tree build or 2:1 balance |

---

## 2. Repository Structure & Operating Modes

### 2.1 Directory Tree

```text
ct-to-adaptive-octree/
├── README.md                                  # Unified end-to-end documentation (this file)
├── LICENSE                                    # MIT License
├── .gitignore                                 # Excludes .venv, caches, .exe, .mat, .fig, backups
├── data/
│   └── Elbow_Joint_Region_CT.nii              # Sample cropped elbow CT volume (171x171x105, NIfTI)
├── python_ct_to_stl/                          # Stage 1: CT NIfTI -> Watertight Binary STL (mm)
│   ├── bone_to_stl.py                         # Core converter CLI + library
│   ├── launcher.py                            # Desktop GUI wrapper for BoneToSTL
│   ├── build_exe.ps1                          # PyInstaller single-file Windows build script
│   ├── pyproject.toml                         # Tooling config (ruff, mypy, pytest)
│   ├── requirements.txt                       # Runtime dependencies
│   ├── README.md                              # Detailed Stage 1 documentation
│   ├── assets/                                # App icons & generator script
│   ├── docs/                                  # Quickstart guide & launcher screenshot
│   └── tests/                                 # Synthetic geometry & STL pytest suite (3 test files)
└── matlab_octree/                             # Stage 2: STL/STEP/CT -> 2:1 Balanced Adaptive Octree
    ├── octree.m                               # Core engine (4,259 lines)
    ├── runOctree.m                            # Guided launcher with auto-discovery & dialog
    ├── findOctreeModel.m                      # Deterministic newest-model staging scanner
    ├── run_bone_octree.m                      # Dual-mode NIfTI / micro-CT TIFF runner script
    ├── TestOctree.m                           # matlab.unittest suite (17 unit tests)
    ├── input/
    │   ├── Elbow_Joint_Region_CT_bone.stl     # Stage 1 output mesh (251,502 triangles, 12.58 MB)
    │   ├── Elbow_Joint_Region_CT_bone_metadata.json # Full provenance & re-import audit JSON
    │   └── README.md                          # Staging folder instructions
    └── output/
        ├── figure1_octree_hierarchy.png       # Fig. 1: CAD mesh, 2:1 lattice, Mixed leaves
        ├── figure2_volumetric_cutaway.png     # Fig. 2: Three-state voxelization & cutaway
        ├── figure3_validation_dashboard.png   # Fig. 3: Depth convergence & scaling summary
        ├── figure3_validation_dashboard.pdf   # PDF export of Fig. 3
        └── figure4_section_scaling_audit.png  # Fig. 4: Cross-section depth map & 2:1 audit
```

### 2.2 Key Operating Modes & Parameters

| Stage | Flag / Option | Default | Meaning / Unit |
| --- | --- | --- | --- |
| Stage 1 (Python) | `--hu-min` | `200` | Lower HU bone threshold (HU) |
| Stage 1 (Python) | `--hu-max` | none | Optional upper HU bound (HU) |
| Stage 1 (Python) | `--otsu` | off | Derive threshold via Otsu's method |
| Stage 1 (Python) | `--label-id` | none | Select single label from a label volume |
| Stage 1 (Python) | `--min-component-mm3` | `1.0` | Speckle removal threshold ($\mathrm{mm}^3$) |
| Stage 1 (Python) | `--taubin-iterations` | `0` | Volume-preserving Taubin smoothing passes |
| Stage 1 (Python) | `--fill-holes` | off | Fill enclosed internal cavities |
| Stage 2 (MATLAB) | `userDepth` | `8` | Target depth $1\dots 10$ (up to $1024^3$ grid) |
| Stage 2 (MATLAB) | `compactTree` | `'auto'` | Omit `tree.nodes` struct array when `numNodes > 500,000` |
| Stage 2 (MATLAB) | `streamMemoryMB` | `128` | Target peak RAM per Y-slab (MB) |
| Stage 2 (MATLAB) | `paddingFrac` | `0.10` | Root-cube padding clearance fraction (-) |
| Stage 2 (MATLAB) | `slicePlane` / `sliceRatio` | `'x'` / `0.50` | Cutaway plane axis and normalized position |
| Stage 2 (MATLAB) | `maxPatchCubes` | `50000` | Display cap per occupancy class in Fig. 2 |
| Stage 2 (MATLAB) | `maxScatterPoints` | `100000` | Display cap for `Mixed` markers in Fig. 1(c) |
| Stage 2 (MATLAB) | `exportMixedForPython` | `false` | Export `Mixed` boundary leaves as `.mat` |

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Clinical CT Volume<br/>NIfTI .nii / .nii.gz"] --> B["Stage 1: bone_to_stl.py<br/>HU Threshold + 26-CC Filter"]
    B --> C["Marching Cubes + Affine<br/>Watertight Binary STL in mm"]
    C --> D["Stage 2: octree.m<br/>Morton Hash + 13-Axis SAT"]
    D --> E["26-Neighbor 2:1 Balancer<br/>Priority Queue & Audit"]
    E --> F["Y-Slab Streaming Validation<br/>IoU, Dice, Chamfer, Hausdorff"]
    F --> G["Outputs<br/>Report, Figs. 1-4, Provenance JSON"]
```

*Legend: `26-CC` denotes 26-connected component filtering. Direct `.step`, `.stp`, `.stl`, `.nii`, and micro-CT `.tif` inputs are also supported in Stage 2.*

The pipeline enforces a strict **compatibility contract** between Python and MATLAB:

1. **Binary IEEE-754 STL:** Little-endian 80-byte header (never starting with `solid`), `uint32` triangle count, 50-byte `float32` records with zero attribute bytes.
2. **Physical Millimeters (mm):** No normalization, centering, or arbitrary rotation; NIfTI RAS coordinates are preserved directly.
3. **Watertight 2-Manifold Winding:** Consistent outward CCW normals (`boundary_edges = 0`, `non_manifold_edges = 0`) so MATLAB can use exact vertical ray parity instead of slower winding-number fallback.

---

## 4. Stage 1 — HU Segmentation & Connected Component Filtering (Python)

1. **Purpose:** Raw clinical CT volumes store X-ray attenuation in Hounsfield Units (HU) containing air, soft tissue, bone, and floating speckle artifacts. Thresholding and 26-connected component filtering isolate the target bone anatomy before meshing.
2. **Theory:** Linear attenuation coefficient $\mu$ is normalized relative to water ($\mu_{\text{water}}$) and air ($\mu_{\text{air}}$):

   $$
   \mathrm{HU} = 1000 \times \frac{\mu_{\text{tissue}} - \mu_{\text{water}}}{\mu_{\text{water}} - \mu_{\text{air}}}
   $$

   A binary mask $M(i, j, k) \in \{0, 1\}$ is formed by applying the configured threshold (user HU bounds, Otsu, or label ID), and any 26-connected component with physical volume below `min_component_mm3` is removed and logged.

3. **Implementation:** Implemented in `load_nifti_volume` and `build_bone_mask` inside `python_ct_to_stl/bone_to_stl.py`. Reads NIfTI `sform`/`qform` affine and converts `meter`/`mm`/`micron` `pixdim` units to millimeters.
4. **Parameters:** Sample run (`Elbow_Joint_Region_CT_bone_metadata.json`): `hu_min = 200.0`, `min_component_mm3 = 10.34` (`29` voxels), `components_total = 14`, `components_kept = 1`, `components_removed = 13` (`67` voxels), `hole_filled_voxels = 872`.
5. **Assumptions:** Automated HU thresholds are convenience starting points, not clinically validated decisions; FOV-clipped masks are closed with 1-voxel zero padding and flagged (`mask_touches_fov_border = true`).
6. **Results:** Reduced `277,594` raw bone voxels to `277,527` clean voxels across the single main elbow joint component.

---

## 5. Stage 1 — Affine-Aware Marching Cubes & Binary STL Verification (Python)

1. **Purpose:** Naive surface extraction applies voxel spacing inside Marching Cubes and again via the affine matrix, distorting anisotropic CT scans. Independent binary re-import verification catches corrupt headers, inverted winding, or non-manifold edges before MATLAB runs.
2. **Theory:** Marching Cubes evaluates each cube's 8 corner mask values ($2^8 = 256$ configurations) on the 1-voxel zero-padded binary mask in **index space**, then maps each vertex $\mathbf{v}_{\text{idx}}$ into physical patient coordinates (mm) via the NIfTI affine matrix $\mathbf{A}$:

   $$
   \mathbf{p} = \mathbf{A}_{1:3, 1:3} \left( \mathbf{v}_{\text{idx}} - \mathbf{p}_{\text{pad}} \right) + \mathbf{A}_{1:3, 4}
   $$

   Physical spacing is therefore applied **exactly once**. Outward CCW winding is enforced by ensuring positive signed enclosed volume.

3. **Implementation:** Implemented in `extract_mesh_index_space`, `audit_mesh`, and `write_binary_stl` in `python_ct_to_stl/bone_to_stl.py`. Optional volume-preserving Taubin ($\lambda = 0.5, \nu = 0.53$) smoothing uses `trimesh`. A standalone NumPy-only parser re-reads the written STL to verify byte size, triangle count, bounds, and watertightness.
4. **Parameters:** Sample run: `iso_level = 0.5`, `zero_padding_voxels = 1`, `taubin_iterations = 1`.
5. **Assumptions:** `float32` STL coordinates preserve sub-micron precision for typical CT extents.
6. **Results:** Produced `Elbow_Joint_Region_CT_bone.stl` (`12,575,184` bytes, `125,191` vertices, `251,502` triangles, `boundary_edges = 0`, `non_manifold_edges = 0`, `watertight = true`, `bounds_match_source_mesh = true`, `signed_volume_mm3 = 99,360.89`).

---

## 6. Stage 2 — Morton Bit-Interleaving & Pointerless Hash Table (MATLAB)

1. **Purpose:** Dense $N^3$ voxel grids scale cubically in memory. A pointerless Morton-keyed hash table enables $\mathcal{O}(1)$ average-case neighbor lookup up to depth $L = 10$ ($1024^3$ equivalent grid) without allocating child/parent pointers.
2. **Theory:** Integer cell coordinates $(i, j, k) \in [0, 2^d - 1]^3$ at depth $d$ are bit-interleaved into a 3D Morton Z-order code:

   $$
   m(i, j, k) = \sum_{b=0}^{d-1} \left( x_b \, 2^{3b} + y_b \, 2^{3b+1} + z_b \, 2^{3b+2} \right), \quad x_b = \lfloor i / 2^b \rfloor \bmod 2
   $$

   Packed into a unique 64-bit location key with depth $d$ in bits `56..63` and Morton code $m$ in bits `0..55`:

   $$
   K(d, m) = \left( d \ll 56 \right) \mid m
   $$

3. **Implementation:** `makeLocationKey`, `encodeMorton3DVec`, `populateOctalCodes`, and `finalizeTreeRepresentation` in `matlab_octree/octree.m`. In `compactTree = 'auto'`, when `numNodes > 500,000`, legacy struct arrays and octal strings are omitted in favor of contiguous columnar Struct-of-Arrays (SoA) fields.
4. **Parameters:** Depth range $d \in [1, 10]$ (default `8`); supports up to $d = 18$ in the 56-bit key payload.
5. **Assumptions:** Indices remain within $[0, 2^d - 1]$.
6. **Results:** Verified at depth 10 (`3,551,500` leaves vs. `1,073,741,824` dense voxels, `99.67%` reduction) and verified for SoA equivalence in `TestOctree.testDepthTenParsingAndCompactSoAEquivalence`.

---

## 7. Stage 2 — 13-Axis SAT Overlap & Clipped Area-Weighted Normals (MATLAB)

1. **Purpose:** Simple AABB overlap tests create false-positive `MIXED` boundary cells near skewed triangles and corners, and unclipped normal averaging biases orientation toward large grazing triangles.
2. **Theory:** Following Akenine-Möller (2001), a triangle with translated vertices $\mathbf{u}_0, \mathbf{u}_1, \mathbf{u}_2$ and box half-size $h$ intersects a cell if and only if no separating axis exists among 13 axes (3 box normals, 1 triangle plane normal, and 9 edge cross products):

   $$
   \min_k (\mathbf{a} \cdot \mathbf{u}_k) \le r + \varepsilon, \quad \max_k (\mathbf{a} \cdot \mathbf{u}_k) \ge -(r + \varepsilon), \quad r = h \left( |a_x| + |a_y| + |a_z| \right)
   $$

   Each intersecting triangle is clipped against the 6 cell half-spaces via Sutherland-Hodgman polygon clipping, and the cell's normal is weighted by its clipped area $A_t^{\text{clip}}$:

   $$
   \bar{\mathbf{n}} = \frac{\sum_t A_t^{\text{clip}} \mathbf{n}_t}{\left\| \sum_t A_t^{\text{clip}} \mathbf{n}_t \right\|_2}
   $$

3. **Implementation:** `intersectBoxTrianglesSAT`, `computeAreaWeightedNormal`, `computeClippedTriangleArea`, and `clipPolygonHalfSpace` in `matlab_octree/octree.m`.
4. **Parameters:** Numerical tolerance `tol = 1e-12` (mm).
5. **Assumptions:** Input triangles are finite and non-degenerate.
6. **Results:** Verified by `testThirteenAxisSATRejectsCornerFalsePositive` and `testClippedAreaNormalPreventsHugeGrazingTriangleBias` in `TestOctree.m`.

---

## 8. Stage 2 — Ray Parity, GWN & Full 26-Neighbor 2:1 Balancing (MATLAB)

1. **Purpose:** Non-intersecting cells must be reliably classified as `FILLED` (interior) or `EMPTY` (exterior), and adjacent leaves across all 26 neighbors must differ by at most 1 refinement level for numerical stability and smooth grading.
2. **Theory:** Watertight meshes use exact vertical ray parity (`insideTestByRayParity`). Open/non-watertight meshes use the Generalized Winding Number (Jacobson et al., 2013) via the Van Oosterom-Strackee solid-angle formula:

   $$
   w(\mathbf{q}) = \frac{1}{4\pi} \sum_{t=1}^{F} 2 \, \mathrm{atan2}\!\left( \det[\mathbf{a}_t, \mathbf{b}_t, \mathbf{c}_t], \; \|\mathbf{a}_t\|\|\mathbf{b}_t\|\|\mathbf{c}_t\| + (\mathbf{a}_t \cdot \mathbf{b}_t)\|\mathbf{c}_t\| + (\mathbf{b}_t \cdot \mathbf{c}_t)\|\mathbf{a}_t\| + (\mathbf{c}_t \cdot \mathbf{a}_t)\|\mathbf{b}_t\| \right)
   $$

   2:1 balancing (Bern & Plassmann, 2000) enforces $|d_a - d_b| \le 1$ across all 26 neighbor directions (6 faces + 12 edges + 8 corners).

3. **Implementation:** `isPointInsideSolid`, `insideTestByRayParity`, `computeGeneralizedWindingNumber`, `computeAcceleratedWindingNumber`, `balanceOctree2to1`, and `verifyOctree2to1Balance` in `matlab_octree/octree.m`.
4. **Parameters:** Winding degeneracy threshold `1e-14`; interior threshold `w > 0.5`; chunked matrix sizing to cap peak memory.
5. **Assumptions:** Consistent outward CCW winding on reference meshes.
6. **Results:** Verified by `testGeneralizedWindingNumberAvoidsRayEdgeDegeneracy`, `testThinWalledHollowShellWindingNumberStability`, and `testFull26NeighborTwoToOneBalancing`, plus `0` violations across `522,502` touching cross-section pairs at depth 10.

---

## 9. Stage 2 — Y-Slab Streaming Validation & Visualization Suite (MATLAB)

1. **Purpose:** Evaluates exact volumetric overlap and exact bidirectional point-to-triangle surface distances without allocating a full $1024^3$ dense grid in RAM, then exports publication-grade figures (Figs. 1–4).
2. **Theory:** Volumetric overlap metrics derive directly from voxel confusion counts (`TP`, `FP`, `FN`, `TN`):

   $$
   \mathrm{IoU} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}, \quad \mathrm{Dice} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}
   $$

   Surface errors compare the exposed octree boundary mesh $\partial O$ against the reference triangle mesh $\mathcal{M}$ using exact BVH-accelerated point-to-triangle distances:

   $$
   d_{\text{Chamfer}} = \frac{1}{2|\partial O|} \sum_{\mathbf{p} \in \partial O} d(\mathbf{p}, \mathcal{M}) + \frac{1}{2|\mathcal{M}|} \sum_{\mathbf{q} \in \mathcal{M}} d(\mathbf{q}, \partial O)
   $$

   $$
   d_{\text{Hausdorff}} = \max\!\left( \max_{\mathbf{p} \in \partial O} d(\mathbf{p}, \mathcal{M}), \; \max_{\mathbf{q} \in \mathcal{M}} d(\mathbf{q}, \partial O) \right)
   $$

3. **Implementation:** `computeValidationMetrics`, `computeStreamingConfusionAndBoundary`, `extractSlabBoundaryQuads`, `pointToTriangleDistancesExact`, `renderVisualizationSuite`, and `renderCrossSectionAuditFigure` in `matlab_octree/octree.m`.
4. **Parameters:** `streamMemoryMB = 128`; halo planes ensure seamless slab boundaries.
5. **Assumptions:** Visual primitive caps (`maxPatchCubes`, `maxScatterPoints`) apply strictly to plotting; all reported metrics are un-subsampled.
6. **Results:** Exact slab-to-full equivalence verified by `testStreamingSlabMatchesFullGridExactly`.

---

## 10. How to Run

### 10.1 Stage 1: Convert CT Volume to Watertight Binary STL (Python)

```powershell
cd python_ct_to_stl
.\.venv\Scripts\python.exe bone_to_stl.py ..\data\Elbow_Joint_Region_CT.nii -o ..\matlab_octree\input\Elbow_Joint_Region_CT_bone.stl --hu-min 200 --taubin-iterations 1
```

Or launch the standalone GUI wrapper:

```powershell
.\.venv\Scripts\python.exe launcher.py
```

### 10.2 Stage 2: Build & Validate Adaptive Octree (MATLAB)

```matlab
cd('matlab_octree');

opts = struct( ...
    'visualize',      true, ...
    'exportFigures',  true, ...
    'outputDir',      fullfile(pwd, 'output'), ...
    'slicePlane',     'x', ...
    'sliceRatio',     0.50, ...
    'annotateSlice',  true, ...
    'verbose',        true, ...
    'compactTree',    'auto', ...
    'streamMemoryMB', 128);

[results, tree, metrics] = octree('input/Elbow_Joint_Region_CT_bone.stl', 10, opts);
```

### 10.3 Run Automated Tests

```powershell
# Stage 1 (Python)
cd python_ct_to_stl
.\.venv\Scripts\python.exe -m pytest -q
```

```matlab
% Stage 2 (MATLAB)
cd('matlab_octree');
disp(table(runtests('TestOctree')));
```

---

## 11. Results & Media

### 11.1 Cross-Model & Multi-Depth Performance Metrics

Values below are transcribed directly from the verified depth-10 validation dashboard (`matlab_octree/output/figure3_validation_dashboard.png`) and the project presentation reports (`Wheel` STEP depth 6, `Elbow_Joint_Region_CT_bone` STL depth 8):

| Model & Format | Depth ($L$) | Dense Voxels ($N^3$) | Leaves (Empty / Filled / Mixed) | Reduction vs. $N^3$ | IoU | Dice | Chamfer (mm) | Hausdorff (mm) | 2:1 Balance | Total Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Wheel` (`.step`, 4,158 tris) | `6` | `262,144` | `29,212` (`12,746` / `6,184` / `10,282`) | `88.86%` | `0.8487` | `0.9182` | `0.0025` | `0.0073` | `Yes` | `44.42 s` |
| `Elbow_Joint_Region_CT_bone` (`.stl`, 251,502 tris) | `8` | `16,777,216` | `190,310` (`67,334` / `46,793` / `76,183`) | `98.87%` | `0.8174` | `0.8995` | `0.5391` | `3.9794` | `Yes` (`95,194` pairs, `0` viol.) | `259.56 s` |
| `Elbow_Joint_Region_CT_bone` (`.stl`, 251,502 tris) | `10` | `1,073,741,824` | `3,551,500` (`1,169,184` / `1,135,454` / `1,246,862`) | `99.67%` | `0.9435` | `0.9709` | `0.1310` | `0.7900` | `Yes` (`522,502` pairs, `0` viol.) | `Not measured` |

### 11.2 Stage 1 Mesh Provenance (`Elbow_Joint_Region_CT_bone.stl`)

| Property | Measured Value |
| --- | --- |
| Source CT shape / spacing | `171 × 171 × 105` / `0.455 × 0.455 × 1.721 mm` |
| HU threshold / components removed | `hu_min = 200.0` / `13` of `14` (`67` voxels) |
| Vertices / triangles | `125,191` / `251,502` |
| File size | `12,575,184` bytes (`12.58 MB`) |
| Boundary / non-manifold / degenerate faces | `0` / `0` / `0` |
| Watertight / outward oriented | `true` / `true` |
| Signed volume / surface area | `99,360.89 mm³` / `40,378.89 mm²` |
| Bounding box extents (`X × Y × Z`) | `51.77 × 76.00 × 180.72 mm` |
| Independent binary STL re-import | `bounds_match_source_mesh = true` |

### 11.3 Baseline Comparison (Adaptive Octree vs. Dense Grid at $N = 1024$)

| Representation | Element Count | Reduction vs. Dense $N^3$ |
| --- | --- | --- |
| Uniform dense grid ($1024^3$) | `1,073,741,824` | `0.00%` (baseline) |
| Adaptive 2:1 octree (`octree.m`, $L = 10$) | `3,551,500` | `99.67%` |

### 11.4 Experimental Interpretation & Reproducibility Status

- **Scaling efficiency:** Increasing the elbow model depth from `8` to `10` ($64\times$ more dense voxels) increases leaf count from `190,310` to `3,551,500` while boosting reduction from `98.87%` to `99.67%`, cutting Chamfer error by `4.1×` (`0.5391 mm` $\rightarrow$ `0.1310 mm`), and cutting Hausdorff error by `5.0×` (`3.9794 mm` $\rightarrow$ `0.7900 mm`).
- **Conservative boundary labeling:** `Recall = 1.0000` on all runs while `Precision` equals `IoU` because every `MIXED` surface cell enclosing triangles is treated as occupied during binary confusion scoring.

### 11.5 Limitations & Threats to Validity

- Automated HU thresholds are not clinically validated; this pipeline is for engineering and research use, **not clinical diagnosis or surgical manufacturing**.
- Binary STL is unitless; millimeters are preserved only by convention across Stage 1 and Stage 2.
- Figures 1(c) and 2(a) subsample rendered primitives (`100k` points / `50k` cubes per class) to keep interactive plotting responsive; metrics are computed on the full tree.

### 11.6 Computational Performance

| Run | Load | Build | Validate | Total | Hardware / OS |
| --- | --- | --- | --- | --- | --- |
| `Wheel` (depth 6) | `1.80 s` | `15.52 s` | `26.71 s` | `44.42 s` | `Not measured` |
| `Elbow` (depth 8) | `0.94 s` | `144.20 s` | `111.59 s` | `259.56 s` | `Not measured` |
| `Elbow` (depth 10) | `Not measured` | `Not measured` | `Not measured` | `Not measured` | `Not measured` |

### 11.7 Troubleshooting

| Symptom / Error | Cause | Fix |
| --- | --- | --- |
| `bone_to_stl` exit code `2` | Output STL not watertight | Check `--hu-min` or remove `--no-repair` |
| `octree:InputNotFound` | Empty `matlab_octree/input/` | Run Stage 1 first or pass an explicit path |
| High RAM at depth 9–10 | Legacy struct array enabled | Keep `compactTree = 'auto'` (default) |
| Slow Fig. 2 rendering | High cube count | Lower `maxPatchCubes` or set `visualize = false` |

### 11.8 Visual Evidence

![Fig. 1: Reference CAD mesh, 2:1 balanced lattice, and Mixed surface leaves](matlab_octree/output/figure1_octree_hierarchy.png)

*Fig. 1: Adaptive octree hierarchy on `Elbow_Joint_Region_CT_bone.stl` at depth $L = 10$ ($1024^3$): (a) reference watertight mesh, (b) 2:1 balanced lattice, and (c) surface `MIXED` leaf centers colored by depth (subsampled to `100k / 1,247k` for rendering).*

![Fig. 2: Three-state voxelization and interior cutaway](matlab_octree/output/figure2_volumetric_cutaway.png)

*Fig. 2: Three-state volumetric partitioning of `Elbow_Joint_Region_CT_bone.stl` at depth $L = 10$: (a) `Filled` interior and `Mixed` surface cubes (capped at `50k` per class), and (b) longitudinal cutaway at $X \le 225.6\ \mathrm{mm}$.*

![Fig. 3: Quantitative validation dashboard](matlab_octree/output/figure3_validation_dashboard.png)

*Fig. 3: Validation dashboard for `Elbow_Joint_Region_CT_bone.stl` across depths $l = 1\dots 10$: (a) volumetric IoU and Dice score, (b) boundary Chamfer distance convergence against the $\frac{1}{2} h_l$ reference slope, (c) element-count scaling vs. dense $N^3$, and (d) final summary statistics.*

![Fig. 4: Cross-section depth scaling and 2:1 balance audit](matlab_octree/output/figure4_section_scaling_audit.png)

*Fig. 4: Cross-section audit at $X = 225.56\ \mathrm{mm}$ (`67,733` cells): (a) adaptive depth distribution with cell-width annotations, and (b) occupancy classes (`Empty`, `Filled`, `Mixed`) with verified 26-neighbor 2:1 balance audit (`522,502` pairs, `0` violations).*

### 11.9 Nomenclature

| Symbol | Description | Unit |
| --- | --- | --- |
| $\mathrm{HU}$ | Hounsfield Unit X-ray attenuation | HU |
| $\mathbf{A}$ | NIfTI voxel-to-patient RAS affine matrix | mm |
| $L, d, l$ | Octree maximum depth / level index | `-` |
| $N = 2^L$ | Equivalent dense grid resolution per axis | voxels |
| $h_l = W_0 / 2^l$ | Octree cell edge length at depth $l$ | mm |
| $m(i, j, k)$ | 3D Morton Z-order bit-interleaved code | `-` |
| $K(d, m)$ | 64-bit packed hash-table location key | `-` |
| $w(\mathbf{q})$ | Generalized Winding Number | `-` |
| $\mathrm{IoU}, \mathrm{Dice}$ | Volumetric overlap / similarity indices | `-` |
| $d_{\text{Chamfer}}, d_{\text{Hausdorff}}$ | Mean and max bidirectional surface distance | mm |

---

## 12. Validation & Reproducibility

### 12.1 Aggregated Multi-Run Statistical Validation

Multi-run repeated timing statistics (`N` runs, mean ± std, 95% Student-$t$ CI) are **Not measured** in this repository snapshot. Both Stage 1 and Stage 2 are fully deterministic (no random seeds), so repeated runs on identical inputs yield identical meshes, tree structures, and accuracy metrics.

### 12.2 Software & Telemetry Verification

- **Stage 1 (`python_ct_to_stl/tests/`):** 3 `pytest` modules covering synthetic isotropic/anisotropic/oblique geometry, HU thresholding, speckle removal, watertightness, Taubin smoothing, and raw binary STL verification.
- **Stage 2 (`matlab_octree/TestOctree.m`):** 17 `matlab.unittest` cases covering 13-axis SAT, GWN, thin hollow shells, clipped normals, 26-neighbor 2:1 balancing, depth-10 SoA equivalence, and Y-slab streaming equivalence.

### 12.3 Reproducibility Checklist

| Item | Status | Location |
| --- | --- | --- |
| Stage 1 Python source & tests | Yes | `python_ct_to_stl/` |
| Stage 2 MATLAB source & 17 unit tests | Yes | `matlab_octree/` |
| Sample input CT volume (`.nii`) | Yes | `data/Elbow_Joint_Region_CT.nii` |
| Intermediate watertight STL + JSON | Yes | `matlab_octree/input/` |
| Verified depth-10 figures (Figs. 1–4) | Yes | `matlab_octree/output/` |
| Open-source license | Yes | [MIT License](LICENSE) |
| Raw multi-run timing CSV logs | Not measured | Future Work |

---

## 13. Academic Attribution, Team, License & Citation

Developed at **Ferdowsi University of Mashhad** under the supervision of **Dr. Motakef**.

### 13.1 Team

| Name | Role | Affiliation | GitHub |
| --- | --- | --- | --- |
| Mohsen Mirmehrabi | Author / Lead Developer | Ferdowsi University of Mashhad | [@Mmirmehrabi](https://github.com/Mmirmehrabi) |
| Dr. Motakef | Supervisor | Ferdowsi University of Mashhad | — |

### 13.2 References

1. Gargantini, I. (1982). *Linear Octtrees for Fast Processing of Three-Dimensional Objects.* CGIP, 20(4), 365–374.
2. Tatarchenko, M., Dosovitskiy, A., & Brox, T. (2017). *Octree Generating Networks.* IEEE ICCV, 2107–2115.
3. Akenine-Möller, T. (2001). *Fast 3D Triangle-Box Overlap Testing.* J. Graphics Tools, 6(1), 29–33.
4. Jacobson, A., Kavan, L., & Sorkine-Hornung, O. (2013). *Robust Inside-Outside Segmentation using Generalized Winding Numbers.* ACM TOG (SIGGRAPH), 32(4).
5. Bern, M., & Plassmann, P. (2000). *Mesh Generation.* Handbook of Computational Geometry, Chap. 6, Elsevier, 291–332.

### 13.3 License

This project is licensed under the [MIT License](LICENSE).

### 13.4 Citation

```bibtex
@misc{mirmehrabi2026ctadaptiveoctree,
  author       = {Mirmehrabi, Mohsen},
  title        = {End-to-End Clinical CT to Adaptive 3D Octree Pipeline (Python + MATLAB)},
  year         = {2026},
  school       = {Ferdowsi University of Mashhad},
  howpublished = {\url{https://github.com/Mmirmehrabi/ct-to-adaptive-octree}},
  note         = {Watertight binary STL reconstruction with Morton-keyed 26-neighbor 2:1 balanced adaptive octree validation}
}
```
