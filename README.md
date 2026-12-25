# End-to-End Clinical CT to Adaptive 3D Octree Pipeline (Python + MATLAB)

<p align="center">
  <a href="https://github.com/Mmirmehrabi/ct-to-adaptive-octree/actions/workflows/ci.yml"><img src="https://github.com/Mmirmehrabi/ct-to-adaptive-octree/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <img src="https://img.shields.io/badge/Status-Validated%20End--to--End-brightgreen" alt="Status"/>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/MATLAB-R2020b%2B-0076A8?logo=mathworks&logoColor=white" alt="MATLAB"/>
  <img src="https://img.shields.io/badge/Octree-Morton%20Hash%20%7C%2026--Nbr%202%3A1-blue" alt="Octree"/>
  <img src="https://img.shields.io/badge/Max%20Depth-10%20%281024%C2%B3%29-orange" alt="Max Depth"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License"/>
</p>

A two-stage scientific pipeline that converts clinical CT volumes (`.nii`, `.nii.gz`) into millimeter-scale, watertight, outward-oriented binary STL meshes in **Python** (`bone_to_stl.py`), then partitions and validates them as 2:1-balanced, Morton-keyed adaptive 3D octrees up to depth 10 ($1024^3$) in **MATLAB** (`octree.m`).

## Abstract

Dense uniform voxelization of clinical CT bone anatomy scales cubically as $\mathcal{O}(N^3)$, requiring over $1.07 \times 10^9$ cells at $N = 1024$ even though most of the bounding volume is homogeneous air or solid interior. Naive surface extraction from medical volumes also introduces anisotropic spacing errors, open/non-manifold edges, floating speckle noise, and inconsistent triangle winding that break downstream inside-outside spatial queries. This repository delivers a unified, validated two-stage architecture developed at **Ferdowsi University of Mashhad**:

- **Stage 1 (`python_ct_to_stl/`)**: Converts NIfTI CT volumes or masks into clean, watertight, outward-oriented IEEE-754 binary STL files in physical millimeters using Hounsfield Unit (HU) or Otsu segmentation, 26-connected component filtering, affine-aware Marching Cubes, optional shrinkage-resistant Taubin smoothing, and independent NumPy binary STL re-import verification with schema-versioned JSON provenance.
- **Stage 2 (`matlab_octree/`)**: Ingests the binary STL (or `.step`/`.stp`/`.nii`/micro-CT `.tif` stacks) into a pointerless 64-bit Morton-keyed hash-table octree with compact Struct-of-Arrays (SoA) storage, 13-axis Separating Axis Theorem (SAT) triangle-box overlap testing with numerical tolerance, Sutherland-Hodgman clipped area-weighted surface normals, ray-parity / Generalized Winding Number (GWN) classification, verified 26-neighborhood 2:1 balancing, and memory-bounded Y-slab streaming validation with BVH-accelerated sampled-point-to-triangle Chamfer and Hausdorff distances.

On the included clinical elbow joint CT bone (`Elbow_Joint_Region_CT.nii` $\rightarrow$ `Elbow_Joint_Region_CT_bone.stl`, `251,502` triangles), the pipeline achieves `IoU = 0.8174` / `Dice = 0.8995` / `98.87%` leaf reduction at depth 8 (`259.56 s`), and `IoU = 0.9435` / `Dice = 0.9709` / `Chamfer = 0.1310 mm` / `Hausdorff = 0.7900 mm` / `99.67%` leaf reduction at depth 10 (`3,551,500` leaves vs. `1,073,741,824` dense voxels) with `0` 2:1 balance violations. Cross-geometry reproducibility was further evaluated across **5 watertight anatomical bone mesh models** (mandible, tibia, femur, middle phalanx, radius; `15` completed watertight runs, `0` failures; not 5 independent patient CT scans) at depths `6 / 8 / 10` on MATLAB R2025b, yielding mean depth-10 `IoU = 0.9634 ± 0.0142`, `Dice = 0.9813 ± 0.0074`, `99.83% ± 0.15%` leaf-count reduction, and empirical Chamfer scaling consistent with first-order convergence (`L6/L10 = 16.033 ± 0.240` vs. nominal `16.000` for halving cell size four times).

<p align="center">
  <img src="docs/images/method_dense_vs_octree.png" alt="Dense uniform grid vs adaptive octree subdivision" width="82%"/>
</p>
<p align="center"><em>Fig. 1: Conceptual comparison of memory allocation between a uniform dense voxel grid (<i>O</i>(<i>N</i><sup>3</sup>) cells, left) and an adaptive octree (<i>O</i>(<i>N</i><sup>2</sup>) cells concentrated along the geometric boundary, right).</em></p>

**Keywords:** Adaptive Octree, Medical CT Reconstruction, Hounsfield Unit Segmentation, Otsu Thresholding, Connected Component Analysis, Marching Cubes, Taubin Smoothing, Morton Z-Order Curve, 13-Axis SAT, Generalized Winding Number, 26-Neighbor 2:1 Balancing, Python, MATLAB.

---

## Table of Contents

1. [Installation & Requirements](#1-installation--requirements)
2. [Repository Structure & Operating Modes](#2-repository-structure--operating-modes)
3. [System Architecture](#3-system-architecture)
4. [Stage 1 — HU Segmentation & Connected Component Filtering (Python)](#4-stage-1--hu-segmentation--connected-component-filtering-python)
5. [Stage 1 — Affine-Aware Marching Cubes, Smoothing & STL Audit (Python)](#5-stage-1--affine-aware-marching-cubes-smoothing--stl-audit-python)
6. [Stage 2 — Three-State Occupancy, Morton Keys & Pointerless Hash Table (MATLAB)](#6-stage-2--three-state-occupancy-morton-keys--pointerless-hash-table-matlab)
7. [Stage 2 — 13-Axis SAT Overlap & Clipped Area-Weighted Normals (MATLAB)](#7-stage-2--13-axis-sat-overlap--clipped-area-weighted-normals-matlab)
8. [Stage 2 — Ray Parity, GWN & Full 26-Neighbor 2:1 Balancing (MATLAB)](#8-stage-2--ray-parity-gwn--full-26-neighbor-21-balancing-matlab)
9. [Stage 2 — Y-Slab Streaming Validation & Surface Distance Metrics (MATLAB)](#9-stage-2--y-slab-streaming-validation--surface-distance-metrics-matlab)
10. [How to Run](#10-how-to-run)
11. [Results & Media](#11-results--media)
12. [Validation & Reproducibility](#12-validation--reproducibility)
13. [Academic Attribution, Team, License & Citation](#13-academic-attribution-team-license--citation)

---

## 1. Installation & Requirements

### 1.1 Stage 1: Python (`python_ct_to_stl/`)

Requires **Python ≥ 3.11**. Install as an editable package with CLI entry points (`bone-to-stl` and `bone-to-stl-gui`):

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e "./python_ct_to_stl"
# Optional dev tools (pytest, ruff, mypy):
python -m pip install -e "./python_ct_to_stl[dev]"
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".\python_ct_to_stl"
# Optional dev tools (pytest, ruff, mypy):
python -m pip install -e ".\python_ct_to_stl[dev]"
```

<div align="center">

| Package | Role |
| :---: | :---: |
| `numpy` | Array math, binary STL encoding, independent raw STL verification |
| `nibabel` | NIfTI reading (`sform`/`qform` affine, `pixdim`, spatial units) and mask writing |
| `scikit-image` | `marching_cubes` isosurface extraction, 26-connected labeling |
| `scipy` | Hole filling, neighborhood statistics |
| `trimesh` | Vertex welding, hole repair, shrinkage-resistant Taubin smoothing (exact volume not guaranteed), cross-check audit |

</div>

### 1.2 Stage 2: MATLAB (`matlab_octree/`)

<div align="center">

| Component | Requirement / Notes |
| :---: | :---: |
| MATLAB release | R2020b+ required; **verified on MATLAB R2025b (`25.2`)**, Windows 10 Home, `15.88 GB` RAM, `8` logical CPUs |
| Required toolboxes (core `.stl`) | None (base MATLAB only) |
| Optional toolboxes (`.step`/`.stp`) | Partial Differential Equation Toolbox (`fegeometry`, `generateMesh`) |
| Optional functions (`.nii`/`.nii.gz`) | Image Processing Toolbox (`niftiread`, `niftiinfo`, `graythresh`, `smooth3`) |
| Random seed / determinism | Fully deterministic; no stochastic sampling in tree build or 2:1 balance |

</div>

---

## 2. Repository Structure & Operating Modes

### 2.1 Directory Tree

```text
ct-to-adaptive-octree/
├── .github/
│   ├── workflows/                             # CI (ci.yml) & dormant JOSS draft PDF build (joss-paper.yml)
│   └── ISSUE_TEMPLATE/                        # bug_report.md, feature_request.md
├── CITATION.cff                               # CFF v1.2.0 citation metadata
├── CODE_OF_CONDUCT.md                         # Contributor Covenant v2.1
├── CONTRIBUTING.md                            # Contribution & test guidelines
├── README.md                                  # Unified end-to-end documentation (this file)
├── LICENSE                                    # MIT License
├── .gitignore                                 # Excludes .venv, caches, .exe, .mat, .fig, backups
├── data/
│   └── Elbow_Joint_Region_CT.nii              # Sample cropped elbow CT volume (171x171x105, NIfTI)
├── benchmarks/                                # External baseline scripts & CSV (run_external_baselines.py, baseline_comparison.csv)
├── docs/images/                               # Method diagrams (Figs. 1, 3–5, 7–11), CT/CAD/slice views (Figs. 2, 6, 13–14), baseline plot (Fig. 12), multi-bone summary (Fig. 20)
│   └── validation/                            # Depth-10 bone cutaways & 2:1 balance audits (Figs. 21–25)
├── paper/                                     # JOSS manuscript package (paper.md, paper.bib, figures/)
├── validation_results/                        # Multi-bone CSV & report (summary_table.csv, VALIDATION_REPORT.md)
├── python_ct_to_stl/                          # Stage 1: CT NIfTI -> Watertight Binary STL (mm)
│   ├── bone_to_stl.py                         # Core converter CLI + library
│   ├── launcher.py                            # Desktop GUI wrapper for BoneToSTL
│   ├── build_exe.ps1                          # PyInstaller single-file Windows build script
│   ├── pyproject.toml                         # Tooling config (ruff, mypy, pytest)
│   ├── requirements.txt                       # Runtime dependencies
│   ├── README.md                              # Detailed Stage 1 documentation
│   ├── assets/                                # App icons & generator script
│   ├── docs/                                  # Quickstart guide & launcher screenshot (Fig. 19)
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
        ├── figure1_octree_hierarchy.png       # Fig. 15: CAD mesh, 2:1 lattice, Mixed leaves
        ├── figure2_volumetric_cutaway.png     # Fig. 16: Three-state voxelization & cutaway
        ├── figure3_validation_dashboard.png   # Fig. 17: Depth convergence & scaling summary
        ├── figure3_validation_dashboard.pdf   # PDF export of Fig. 17
        └── figure4_section_scaling_audit.png  # Fig. 18: Cross-section depth map & 2:1 audit
```

### 2.2 Key Operating Modes & Parameters

<div align="center">

| Stage | Flag / Option | Default | Meaning / Unit |
| :---: | :---: | :---: | :---: |
| Stage 1 (Python) | `--hu-min` | `200` | Lower HU bone threshold (HU) |
| Stage 1 (Python) | `--hu-max` | none | Optional upper HU bound (HU) |
| Stage 1 (Python) | `--otsu` | off | Derive threshold via Otsu's between-class variance |
| Stage 1 (Python) | `--label-id` | none | Select single label from a multi-label mask |
| Stage 1 (Python) | `--min-component-mm3` | `1.0` | Speckle removal threshold ($\mathrm{mm}^3$) |
| Stage 1 (Python) | `--taubin-iterations` | `0` | Shrinkage-resistant Taubin smoothing passes |
| Stage 1 (Python) | `--fill-holes` | off | Fill enclosed internal cavities |
| Stage 2 (MATLAB) | `userDepth` | `8` | Max depth $L \in \{1,\dots,10\}$ or power-of-2 grid size $N \in \{16,\dots,1024\}$ (mapped via `round(log2(N))`, clamped to `10`) |
| Stage 2 (MATLAB) | `compactTree` | `'auto'` | Omit `tree.nodes` struct array when `numNodes > 500,000` |
| Stage 2 (MATLAB) | `streamMemoryMB` | `128` | Target peak RAM per Y-slab (MB) |
| Stage 2 (MATLAB) | `paddingFrac` | `0.10` | Root-cube padding clearance fraction (-) |
| Stage 2 (MATLAB) | `slicePlane` / `sliceRatio` | `'x'` / `0.50` | Cutaway plane axis and normalized position |
| Stage 2 (MATLAB) | `maxPatchCubes` | `50000` | Display cap per occupancy class in Fig. 16 |
| Stage 2 (MATLAB) | `maxScatterPoints` | `100000` | Display cap for `Mixed` markers in Fig. 15(c) |
| Stage 2 (MATLAB) | `exportMixedForPython` | `false` | Export `Mixed` boundary leaves as `.mat` |

</div>

---

## 3. System Architecture

```mermaid
flowchart LR
    A["Clinical CT Volume<br/>NIfTI .nii / .nii.gz"] --> B["Stage 1: bone_to_stl.py<br/>HU Threshold + 26-CC Filter"]
    B --> C["Marching Cubes + Affine<br/>Watertight Binary STL in mm"]
    C --> D["Stage 2: octree.m<br/>Morton Hash + 13-Axis SAT"]
    D --> E["26-Neighbor 2:1 Balancer<br/>Priority Queue & Audit"]
    E --> F["Y-Slab Streaming Validation<br/>IoU, Dice, Chamfer, Hausdorff"]
    F --> G["Outputs<br/>Report, Figs. 15-18, JSON"]
```

*Legend: `26-CC` denotes 26-connected component filtering. Direct `.step`, `.stp`, `.stl`, `.nii`, and micro-CT `.tif` inputs are also supported in Stage 2.*

Before running Stage 1, the input clinical CT volume (`Elbow_Joint_Region_CT.nii`) was inspected in **3D Slicer** across axial, coronal, and sagittal views to verify anatomical orientation and Hounsfield contrast:

<p align="center">
  <img src="docs/images/stage_ct_3d_slicer.png" alt="Clinical elbow CT scan verified in 3D Slicer" width="82%"/>
</p>
<p align="center"><em>Fig. 2: Multi-planar inspection (axial, coronal, and sagittal slices) of <code>Elbow_Joint_Region_CT.nii</code> in 3D Slicer verifying anatomical completeness, orientation, and bone-to-soft-tissue contrast prior to reconstruction.</em></p>

The pipeline enforces a strict **compatibility contract** between Python and MATLAB:

1. **Binary IEEE-754 STL:** Little-endian 80-byte header (never starting with `solid`), `uint32` triangle count, 50-byte `float32` records with zero attribute bytes.
2. **Physical Millimeters (mm):** No normalization, centering, or arbitrary rotation; NIfTI RAS coordinates are preserved directly.
3. **Watertight 2-Manifold Topology & Outward Winding:** Closed 2-manifold edges (`boundary_edges = 0`, `non_manifold_edges = 0`) enable vertical ray-parity classification (which does *not* require consistent winding), while consistent outward CCW normals are required for signed enclosed-volume computation and for the Generalized Winding Number (GWN) fallback on non-watertight meshes.

---

## 4. Stage 1 — HU Segmentation & Connected Component Filtering (Python)

**1. Purpose:** Raw clinical CT volumes store X-ray attenuation in Hounsfield Units (HU) containing air, fat, soft tissue, bone, and floating speckle noise. Thresholding followed by 3D connected component analysis isolates the true bone structure and removes isolated artifacts before meshing.

**2. Theory:** The linear X-ray attenuation coefficient $\mu$ of each voxel is calibrated relative to water ($\mu_{\text{water}}$) and air ($\mu_{\text{air}}$):

$$
\mathrm{HU} = 1000 \times \frac{\mu_{\text{tissue}} - \mu_{\text{water}}}{\mu_{\text{water}} - \mu_{\text{air}}}
$$

Applying a lower (and optional upper) bound yields a binary occupancy mask $M(i, j, k) \in \{0, 1\}$:

$$
M(i, j, k) = \begin{cases} 1, & \tau_{\min} \le I(i, j, k) \le \tau_{\max} \\ 0, & \text{otherwise} \end{cases}
$$

When `--otsu` is enabled (Otsu, 1979), the threshold $\tau^*$ maximizes the between-class variance $\sigma_B^2(\tau)$ between background probability $p_0(\tau)$ and foreground probability $p_1(\tau) = 1 - p_0(\tau)$ with class means $\mu_0(\tau), \mu_1(\tau)$:

$$
\tau^* = \arg\max_{\tau} \; p_0(\tau)\,p_1(\tau)\left(\mu_0(\tau) - \mu_1(\tau)\right)^2
$$

After binarization, 26-connected components $\{C_r\}$ are labeled (a voxel connects to neighbors sharing any face, edge, or corner in the $3 \times 3 \times 3$ neighborhood). Each component's physical volume is evaluated using the single-voxel volume $V_{\text{vox}} = \Delta x\,\Delta y\,\Delta z$ ($\mathrm{mm}^3$):

$$
\text{Keep } C_r \iff |C_r| \cdot V_{\text{vox}} \ge V_{\min}
$$

<p align="center">
  <img src="docs/images/method_hu_thresholding.png" alt="Hounsfield Unit attenuation scale for CT segmentation" width="52%"/>
</p>
<p align="center"><em>Fig. 3: Standard Hounsfield Unit (HU) attenuation scale showing physical separation between air (<code>-1,000 HU</code>), fat (<code>-100 HU</code>), water (<code>0 HU</code>), soft tissue (<code>+20</code> to <code>+100 HU</code>), and dense bone (<code>~+1,000 HU</code>).</em></p>
<p align="center">
  <img src="docs/images/method_connected_components.jpg" alt="3D connected component labeling concept" width="56%"/>
</p>
<p align="center"><em>Fig. 4: Connected component labeling isolates the primary anatomical bone mass and filters disconnected noise clusters and small floating speckle voxels.</em></p>

**3. Implementation:** Implemented in `load_nifti_volume` and `build_bone_mask` inside `python_ct_to_stl/bone_to_stl.py`. Reads NIfTI `sform`/`qform` affine and converts `meter`/`mm`/`micron` `pixdim` units to millimeters.

**4. Parameters:** Sample run (`Elbow_Joint_Region_CT_bone_metadata.json`): `hu_min = 200.0`, `min_component_mm3 = 10.34` (`29` voxels), `components_total = 14`, `components_kept = 1`, `components_removed = 13` (`67` voxels), `hole_filled_voxels = 872`.

**5. Assumptions:** Automated HU thresholds are convenience starting points, not clinically validated decisions. When a bone touches the CT field-of-view (FOV) boundary, 1-voxel zero padding closes the mask with **artificial flat boundary caps** (flagged via `mask_touches_fov_border = true`). Resulting watertightness reflects numerical closure only, not complete anatomical geometry.

**6. Results:** Reduced `277,594` raw bone voxels to `277,527` voxels after 26-connected component filtering (`13` of `14` components removed, `67` voxels); optional cavity filling then added `872` voxels (`hole_filled_voxels = 872`), yielding `278,399` final foreground voxels prior to Marching Cubes.

---

## 5. Stage 1 — Affine-Aware Marching Cubes, Smoothing & STL Audit (Python)

**1. Purpose:** Applying voxel spacing inside Marching Cubes and again via the affine matrix distorts anisotropic CT scans. Independent binary re-import verification catches corrupt headers, inverted winding, or non-manifold edges before MATLAB runs.

**2. Theory:** Marching Cubes scans every $2 \times 2 \times 2$ voxel cube ($2^8 = 256$ binary corner states). Under rotational symmetry alone (without complementary inversion), these partition into **23 base equivalence classes** (`C0`–`C22`; see Newman & Yi, 2006, distinct from the 15 classes obtained when rotational and complementary symmetry are combined in Lorensen & Cline, 1987; ambiguity-resolving variants such as Chernyaev, 1995 / Lewiner et al., 2003 expand specific base cases for topological consistency). For each active cube edge $(a, b)$ crossing the isovalue $I_{\text{iso}} = 0.5$, the surface vertex position is linearly interpolated:

$$
\mathbf{v} = \mathbf{v}_a + \frac{I_{\text{iso}} - I_a}{I_b - I_a}\left(\mathbf{v}_b - \mathbf{v}_a\right)
$$

Extraction runs on the 1-voxel zero-padded mask in **index space**, and each vertex $\mathbf{v}_{\text{idx}}$ is transformed into physical patient RAS coordinates (mm) via the NIfTI affine matrix $\mathbf{A}$ so spacing is applied **exactly once**:

$$
\mathbf{p} = \mathbf{A}_{1:3, 1:3}\left(\mathbf{v}_{\text{idx}} - \mathbf{p}_{\text{pad}}\right) + \mathbf{A}_{1:3, 4}
$$

Optional **Taubin smoothing** (Taubin, 1995) alternates a positive Laplacian step ($\lambda > 0$) and a negative counter-step ($\mu < -\lambda$) to attenuate voxel stair-stepping while *reducing* (not strictly eliminating) the volume shrinkage of plain Laplacian smoothing:

$$
\mathbf{p}' = \mathbf{p} + \lambda\,\mathcal{L}(\mathbf{p}), \qquad \mathbf{p}'' = \mathbf{p}' + \mu\,\mathcal{L}(\mathbf{p}')
$$

Outward CCW triangle winding is verified and enforced via the signed enclosed volume (Divergence Theorem sum over all triangles $t$):

$$
V_{\text{signed}} = \frac{1}{6} \sum_{t=1}^{F} \mathbf{p}_{1,t} \cdot \left(\mathbf{p}_{2,t} \times \mathbf{p}_{3,t}\right) > 0
$$

<p align="center">
  <img src="docs/images/method_marching_cubes.png" alt="Marching Cubes canonical edge-crossing configurations" width="52%"/>
</p>
<p align="center"><em>Fig. 5: The 23 rotational-symmetry base Marching Cubes configurations (<code>C0</code>–<code>C22</code>, without complementary inversion) used to convert scalar 3D grid corners into triangular isosurface facets.</em></p>
<div align="center">

| Elbow Bone Full Wireframe Mesh | Zoomed Triangular Surface Detail |
| :---: | :---: |
| <img src="docs/images/stage_elbow_stl_wireframe.png" alt="Full elbow bone STL wireframe mesh" width="95%"/> | <img src="docs/images/stage_elbow_stl_zoom.png" alt="Zoomed triangular mesh detail" width="95%"/> |

</div>

<p align="center"><em>Fig. 6: Stage 1 output mesh <code>Elbow_Joint_Region_CT_bone.stl</code> (<code>125,191</code> vertices, <code>251,502</code> triangles, <code>watertight = true</code>): (left) full joint wireframe and (right) zoomed facet topology showing smooth, non-degenerate triangles.</em></p>

**3. Implementation:** Implemented in `extract_mesh_index_space`, `audit_mesh`, and `write_binary_stl` in `python_ct_to_stl/bone_to_stl.py`. Smoothing uses `trimesh` with $\lambda = 0.5$ and positive inflation parameter $\nu = -\mu = 0.53$ (i.e., $\mu = -0.53$, giving passband parameter $k_{\text{PB}} = 1/\lambda + 1/\mu \approx 0.113$). Note that exact volume preservation is not guaranteed; the output metadata reports extents before and after smoothing. A standalone NumPy-only parser re-reads the written binary STL to verify exact file size ($84 + 50F$ bytes), triangle count, finiteness, bounds match, and edge manifoldness.

**4. Parameters:** Sample run: `iso_level = 0.5`, `zero_padding_voxels = 1`, `taubin_iterations = 1`.

**5. Assumptions:** `float32` binary STL coordinates preserve sub-micron precision for typical CT bounding boxes. When `mask_touches_fov_border = true` (as in the sample elbow scan), enclosed signed volume and surface area include artificial planar caps at the truncated FOV boundary.

**6. Results:** Produced `Elbow_Joint_Region_CT_bone.stl` (`12,575,184` bytes, `boundary_edges = 0`, `non_manifold_edges = 0`, `degenerate_faces = 0`, `watertight = true`, `bounds_match_source_mesh = true`, `signed_volume_mm3 = 99,360.89`, `surface_area_mm2 = 40,378.89`).

---

## 6. Stage 2 — Three-State Occupancy, Morton Keys & Pointerless Hash Table (MATLAB)

**1. Purpose:** Dense $N^3$ voxel grids scale cubically in element count. Combining 3-state adaptive occupancy with a pointerless Morton-keyed hash table avoids explicit child/parent pointers and targets **expected $\mathcal{O}(1)$ hash-key lookup** (under bounded load factor and uniform hashing; worst-case depends on collision handling) up to maximum depth $L = 10$ ($N = 1024$ cells per axis). Note that leaf-count reduction does not equal byte-for-byte RAM reduction because each octree node stores metadata and internal nodes remain allocated.

**2. Theory:** Every octree node carries one of three mutually exclusive occupancy states (Tatarchenko et al., 2017):

- **`EMPTY (0)`**: No triangle intersects the cell; its center lies outside the solid.
- **`FILLED (1)`**: No triangle intersects the cell; its center lies inside the solid (homogeneous interior — **not subdivided further**).
- **`MIXED (2)`**: At least one triangle intersects the cell; recursively split into 8 octants until reaching maximum depth $L$.

<p align="center">
  <img src="docs/images/method_three_states.png" alt="Three-state octree cell classification" width="85%"/>
</p>
<p align="center"><em>Fig. 7: Three-state occupancy classification (<code>EMPTY = 0</code>, <code>FILLED = 1</code>, <code>MIXED = 2</code>). Only boundary-intersecting <code>MIXED</code> cells require further subdivision down to target depth <i>L</i>.</em></p>

Integer cell coordinates $(i, j, k) \in [0, 2^d - 1]^3$ at depth $d$ are bit-interleaved into a 3D Morton Z-order code:

$$
m(i, j, k) = \sum_{b=0}^{d-1} \left( x_b \, 2^{3b} + y_b \, 2^{3b+1} + z_b \, 2^{3b+2} \right), \quad x_b = \lfloor i / 2^b \rfloor \bmod 2, \quad y_b = \lfloor j / 2^b \rfloor \bmod 2, \quad z_b = \lfloor k / 2^b \rfloor \bmod 2
$$

Each node is uniquely indexed by a 64-bit composite key packing depth $d$ into bits `56..63` and Morton code $m$ into bits `0..55`:

$$
K(d, m) = \left( d \ll 56 \right) \mid m
$$

Since each level adds 3 bits ($3 \times 18 = 54 \le 56$), the 64-bit key format can theoretically address up to $L = 18$ ($262{,}144^3$ virtual voxels), while the current runtime implementation enforces a maximum depth cap of $L = 10$.

<p align="center">
  <img src="docs/images/method_morton_64bit_key.png" alt="64-bit Morton location key bit layout" width="85%"/>
</p>
<p align="center"><em>Fig. 8: Bit layout of the 64-bit composite hash-table location key <code>K(d, m) = (uint64(depth) &lt;&lt; 56) | uint64(mortonCode)</code> supporting expected <i>O</i>(1) key lookup (adaptive neighbor queries may additionally probe parent/child depths).</em></p>

**3. Implementation:** `makeLocationKey`, `encodeMorton3DVec`, `populateOctalCodes`, and `finalizeTreeRepresentation` in `matlab_octree/octree.m`. In `compactTree = 'auto'`, when `numNodes > 500,000`, legacy struct arrays and base-8 octal strings (Gargantini, 1982) are omitted in favor of contiguous columnar Struct-of-Arrays (SoA) fields.

**4. Parameters:** `userDepth` accepts either a tree depth $L \in \{1,\dots,10\}$ (root is $d = 0$; default `8`) or a power-of-2 equivalent grid resolution $N \in \{16, 32, 64, 128, 256, 512, 1024\}$ mapped via $L = \mathrm{round}(\log_2 N)$ and clamped to `10`. Most homogeneous leaves terminate at depths $d < L$.

**5. Assumptions:** Indices remain within $[0, 2^d - 1]$.

**6. Results:** Verified at depth 10 (`3,551,500` leaves vs. `1,073,741,824` dense voxels, `99.67%` reduction) and verified for SoA equivalence in `TestOctree.testDepthTenParsingAndCompactSoAEquivalence`.

---

## 7. Stage 2 — 13-Axis SAT Overlap & Clipped Area-Weighted Normals (MATLAB)

**1. Purpose:** Cheap AABB-vs-AABB overlap tests produce false-positive `MIXED` boundary cells near skewed triangles and corners, inflating tree size and blunting thin features. Similarly, averaging unclipped triangle normals inside a cell biases orientation toward huge grazing triangles that barely touch a corner.

**2. Theory:** Following Akenine-Möller (2001), translate triangle vertices relative to the cell center: $\mathbf{u}_k = \mathbf{v}_k - \mathbf{c}$ ($k = 0, 1, 2$), with edges $\mathbf{f}_0 = \mathbf{u}_1 - \mathbf{u}_0$, $\mathbf{f}_1 = \mathbf{u}_2 - \mathbf{u}_1$, $\mathbf{f}_2 = \mathbf{u}_0 - \mathbf{u}_2$, and box half-size $h$. By the Separating Axis Theorem (SAT), the triangle and axis-aligned cube overlap **if and only if** no separating axis exists among all **13 candidate axes**:

- **3 cube face normals:** $\mathbf{e}_x = (1,0,0)$, $\mathbf{e}_y = (0,1,0)$, $\mathbf{e}_z = (0,0,1)$
- **1 triangle plane normal:** $\mathbf{n} = \mathbf{f}_0 \times \mathbf{f}_1$
- **9 cross-product edge axes:** $\mathbf{a}_{ij} = \mathbf{e}_i \times \mathbf{f}_j$ for $i \in \{x,y,z\}$, $j \in \{0,1,2\}$

For any candidate axis $\mathbf{a}$, compute the cube's projected half-radius $r$ and require interval overlap within tolerance $\varepsilon$:

$$
r = h \left( |a_x| + |a_y| + |a_z| \right), \qquad \min_{k} (\mathbf{a} \cdot \mathbf{u}_k) \le r + \varepsilon \;\land\; \max_{k} (\mathbf{a} \cdot \mathbf{u}_k) \ge -(r + \varepsilon)
$$

<div align="center">

| Naive AABB Test (False Positive) | 13-Axis SAT Test (Separated) |
| :---: | :---: |
| <img src="docs/images/method_aabb_false_positive.png" alt="AABB false positive diagram" width="95%"/> | <img src="docs/images/method_sat_13axis_a.png" alt="13-axis SAT exact separation diagram" width="95%"/> |

</div>

<p align="center"><em>Fig. 9: Comparison of (left) a naive AABB overlap check producing a false-positive collision near a diagonal triangle edge and (right) 13-axis SAT (with numerical tolerance) identifying a separating axis and rejecting the intersection.</em></p>

For every confirmed intersecting triangle inside a `MIXED` leaf, the triangle is clipped against all 6 cell half-spaces using **Sutherland-Hodgman polygon clipping**, producing a convex clipped polygon with vertices $\mathbf{q}_1, \dots, \mathbf{q}_m$. Its clipped area $A_t^{\text{clip}}$ is obtained via fan triangulation:

$$
A_t^{\text{clip}} = \frac{1}{2} \sum_{j=2}^{m-1} \left\| (\mathbf{q}_j - \mathbf{q}_1) \times (\mathbf{q}_{j+1} - \mathbf{q}_1) \right\|_2
$$

The local cell surface normal is then weighted strictly by the clipped area actually residing **inside** the cell:

$$
\bar{\mathbf{n}} = \frac{\sum_t A_t^{\text{clip}} \, \mathbf{n}_t}{\left\| \sum_t A_t^{\text{clip}} \, \mathbf{n}_t \right\|_2}
$$

<p align="center">
  <img src="docs/images/method_polygon_clipping.png" alt="Sutherland-Hodgman triangle clipping inside an octree cell" width="62%"/>
</p>
<p align="center"><em>Fig. 10: Sutherland-Hodgman polygon clipping removes the portions of an intersecting triangle outside the octree cell so only the shaded interior polygon contributes to the cell's area-weighted surface normal.</em></p>

**3. Implementation:** `intersectBoxTrianglesSAT`, `computeAreaWeightedNormal`, `computeClippedTriangleArea`, and `clipPolygonHalfSpace` in `matlab_octree/octree.m`.

**4. Parameters:** Numerical tolerance `tol = 1e-12` (verified in `finalizeCadProperties` and `intersectBoxTrianglesSAT` in `octree.m`): on **axes 1–3** (unit box axes) and **axis 4** (`fn = crossVec ./ safeNorm`, unit-normalized triangle normal), projected values and `tol` are in **mm**. On **axes 5–13** (cross products with **unnormalized** triangle edges `e0, e1, e2`), projected values and `tol` have units of **$\mathrm{mm}^2$**, corresponding to an effective perpendicular distance guard of $\mathrm{tol} / \|\mathbf{a}_{ij}\|_2$ in **mm**. Consequently, `tol` is **not** a uniform physical tolerance in millimeters across all 13 axes.

**5. Assumptions:** Input triangles are finite and non-degenerate.

**6. Results:** Verified by `testThirteenAxisSATRejectsCornerFalsePositive` and `testClippedAreaNormalPreventsHugeGrazingTriangleBias` in `TestOctree.m`.

---

## 8. Stage 2 — Ray Parity, GWN & Full 26-Neighbor 2:1 Balancing (MATLAB)

**1. Purpose:** Non-intersecting cells must be classified as `FILLED` (interior) or `EMPTY` (exterior), and adjacent leaves across all 26 neighbor directions are graded to differ by at most 1 refinement level to avoid abrupt element-size jumps (note: 2:1 balancing improves mesh gradation and simplifies interpolation stencils, but does **not** by itself guarantee numerical solver stability).

**2. Theory:** For **watertight** meshes, vertical ray parity (`insideTestByRayParity`) casts rays along $+Z$ and counts odd/even crossings. For **open or non-watertight** meshes where parity breaks, the **Generalized Winding Number** (Jacobson et al., 2013) sums the signed solid angle $\Omega_t(\mathbf{q})$ of every triangle via the Van Oosterom-Strackee formula:

$$
w(\mathbf{q}) = \frac{1}{4\pi} \sum_{t=1}^{F} 2 \, \mathrm{atan2}\!\left( \det[\mathbf{a}_t, \mathbf{b}_t, \mathbf{c}_t], \; \|\mathbf{a}_t\|\|\mathbf{b}_t\|\|\mathbf{c}_t\| + (\mathbf{a}_t \cdot \mathbf{b}_t)\|\mathbf{c}_t\| + (\mathbf{b}_t \cdot \mathbf{c}_t)\|\mathbf{a}_t\| + (\mathbf{c}_t \cdot \mathbf{a}_t)\|\mathbf{b}_t\| \right)
$$

where $\mathbf{a}_t = \mathbf{v}_{1,t} - \mathbf{q}$, $\mathbf{b}_t = \mathbf{v}_{2,t} - \mathbf{q}$, $\mathbf{c}_t = \mathbf{v}_{3,t} - \mathbf{q}$. A query point is classified interior when $w(\mathbf{q}) > 0.5$ (for consistently outward-oriented meshes), smoothly varying between `0` (outside) and `1` (inside) across tiny holes or cracks.

Following Bern & Plassmann (2000), **full 26-neighborhood 2:1 balancing** checks every neighbor sharing a face (6), edge (12), or corner (8), enforcing:

$$
|d_a - d_b| \le 1
$$

Whenever a coarse leaf satisfies $d_{\text{nbr}} \le d - 2$, it is subdivided into 8 children at depth $d_{\text{nbr}} + 1$, propagating recursively until zero violations remain.

<p align="center">
  <img src="docs/images/method_2to1_balance.png" alt="4:1 balance violation vs 2:1 balanced octree" width="72%"/>
</p>
<p align="center"><em>Fig. 11: Comparison of an unbalanced <code>4:1</code> level jump (left, violating |<i>d</i><sub><i>a</i></sub> &minus; <i>d</i><sub><i>b</i></sub>| &le; 1) and a properly subdivided <code>2:1</code> balanced transition (right).</em></p>

**3. Implementation:** `isPointInsideSolid`, `insideTestByRayParity`, `computeGeneralizedWindingNumber`, `computeAcceleratedWindingNumber`, `balanceOctree2to1`, and `verifyOctree2to1Balance` in `matlab_octree/octree.m`.

**4. Parameters:** Winding degeneracy threshold `1e-14`; interior threshold `w > 0.5`; chunked matrix sizing to cap peak memory.

**5. Assumptions & Limitations (Ray Parity vs. GWN):**

- **Ray Parity (`insideTestByRayParity`):** Requires a **valid closed (watertight) surface** and robust ray-triangle intersection counting (handling edge/vertex hits without double-counting). Ordinary odd/even parity counting does **not** require consistently outward-oriented face winding.
- **Generalized Winding Number (GWN):** Requires **consistently outward-oriented (CCW) triangle winding** so signed solid angles sum to `+1` inside and `0` outside. GWN handles small cracks and non-watertight gaps more gracefully than ray parity, but is substantially slower on large meshes, degrades near inverted/self-intersecting faces or large open holes (where $w(\mathbf{q})$ shifts toward `0.5`), and relies on an approximate heuristic threshold ($w > 0.5$) rather than an exact topological guarantee on severely open shells.

**6. Results:** Verified by `testGeneralizedWindingNumberAvoidsRayEdgeDegeneracy`, `testThinWalledHollowShellWindingNumberStability`, and `testFull26NeighborTwoToOneBalancing`, plus `0` violations across `95,194` (depth 8) and `522,502` (depth 10) touching cross-section pairs.

---

## 9. Stage 2 — Y-Slab Streaming Validation & Surface Distance Metrics (MATLAB)

**1. Purpose:** Volumetric overlap metrics alone cannot detect small surface bumps or depressions, while allocating a full $1024^3$ dense grid consumes substantial RAM. Y-slab streaming evaluates voxel confusion counts against the **input reference mesh** and extracts exposed octree boundary quads in memory-bounded slices, then computes BVH-accelerated **sampled-point-to-triangle** distances (not continuous surface-to-surface integrals).

**2. Theory:** Given binary octree occupancy $O$ (with `FILLED` and `MIXED` treated as occupied) and reference-mesh occupancy $G$ (rasterized from the *same input mesh* $\mathcal{M}$, **not** independent anatomical ground truth) over $N^3$ equivalent voxels (`TP`, `FP`, `FN`, `TN`):

$$
\mathrm{IoU} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}, \qquad \mathrm{Dice} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}
$$

$$
\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}, \qquad \mathrm{Recall} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}
$$

Note that under conservative `MIXED`-as-occupied labeling, `FN = 0` holds by construction when grid alignment matches, so $\mathrm{Recall} \equiv 1$, $\mathrm{Precision} \equiv \mathrm{IoU}$, and $\mathrm{Dice} = 2\,\mathrm{IoU}/(1 + \mathrm{IoU})$ are algebraically redundant rather than independent accuracy measures.

Leaf-count reduction (distinct from byte-for-byte RAM reduction) relative to the dense grid is:

$$
R_{\text{leaf}} = \left(1 - \frac{N_{\text{leaves}}}{N^3}\right) \times 100\%
$$

Geometric fidelity between the extracted octree boundary mesh $\partial O$ and the input reference mesh $\mathcal{M}$ is evaluated symmetrically using **exact BVH-accelerated point-to-triangle distance queries** $d(\mathbf{p}, \mathcal{M})$ evaluated on finite sampled point sets $S_{\partial O} \subset \partial O$ and $S_{\mathcal{M}} \subset \mathcal{M}$ (all distances in **mm**):

$$
d_{\text{Chamfer}}(S_{\partial O}, S_{\mathcal{M}}) = \frac{1}{2|S_{\partial O}|} \sum_{\mathbf{p} \in S_{\partial O}} d(\mathbf{p}, \mathcal{M}) + \frac{1}{2|S_{\mathcal{M}}|} \sum_{\mathbf{q} \in S_{\mathcal{M}}} d(\mathbf{q}, \partial O)
$$

$$
d_{\text{Hausdorff}}(S_{\partial O}, S_{\mathcal{M}}) = \max\!\left( \max_{\mathbf{p} \in S_{\partial O}} d(\mathbf{p}, \mathcal{M}), \; \max_{\mathbf{q} \in S_{\mathcal{M}}} d(\mathbf{q}, \partial O) \right)
$$

In `sampleMeshSurfaceUniform` / `computeSurfaceDistancesFromBoundaryMesh`, samples are drawn deterministically (`RandStream('mt19937ar', 'Seed', 42)`) using **area-weighted uniform random barycentric sampling** over triangular faces with clamped counts: `nOctSamples = max(2000, min(8000, 2 * octBndMesh.numFaces))` on $\partial O$ and `nCadSamples = max(2000, min(8000, 4 * cadData.numFaces))` on $\mathcal{M}$. When `numFaces <= 20,000` (for $\mathcal{M}$ with `includeAllVerts = true`) or `numFaces <= 4,000` (for $\partial O$), all mesh vertices and triangle centroids are appended; denser meshes (e.g., the `251,502`-facet elbow STL and depth-10 octree boundaries) use only the clamped `8,000` area-weighted random samples. Therefore, each point-to-triangle distance query is exact for its sampled point, while the resulting Chamfer and Hausdorff values are **approximate finite-sample surface metrics** that can underestimate sharp features falling between samples (especially for $d_{\text{Hausdorff}}$). For root cube width $W_0$, the finest cell edge length at depth $l$ is $h_l = W_0 / 2^l$; the dashed $\frac{1}{2} h_l$ line shown on convergence plots serves as an **approximate half-cell reference slope** illustrating $\mathcal{O}(h_l)$ scaling rather than a strict analytical bound for arbitrary geometry.

**3. Implementation:** `computeValidationMetrics`, `computeStreamingConfusionAndBoundary`, `extractSlabBoundaryQuads`, `pointToTriangleDistancesExact`, `renderVisualizationSuite`, and `renderCrossSectionAuditFigure` in `matlab_octree/octree.m`.

**4. Parameters:** `streamMemoryMB = 128`; halo planes ensure seamless slab boundaries.

**5. Assumptions:** Visual primitive caps (`maxPatchCubes`, `maxScatterPoints`) apply strictly to plotting. Volumetric overlap metrics (`IoU`, `Dice`, `Precision`, `Recall`) are evaluated over the complete equivalent $N^3$ occupancy grid without display subsampling; in contrast, `Chamfer` and `Hausdorff` are evaluated over the finite sampled surface point sets defined in Section 9 (Theory) and do **not** evaluate the entire continuous surface exactly.

**6. Results:** Exact slab-to-full equivalence verified by `testStreamingSlabMatchesFullGridExactly`.

---

## 10. How to Run

### 10.1 Stage 1: Convert CT Volume to Watertight Binary STL (Python)

```bash
# Linux / macOS (after: pip install -e ./python_ct_to_stl)
bone-to-stl data/Elbow_Joint_Region_CT.nii -o matlab_octree/input/Elbow_Joint_Region_CT_bone.stl --hu-min 200 --min-component-mm3 10.34 --fill-holes --taubin-iterations 1
```

```powershell
# Windows PowerShell
bone-to-stl data\Elbow_Joint_Region_CT.nii -o matlab_octree\input\Elbow_Joint_Region_CT_bone.stl --hu-min 200 --min-component-mm3 10.34 --fill-holes --taubin-iterations 1
```

Or launch the standalone GUI wrapper (Fig. 19):

```bash
bone-to-stl-gui
```

### 10.1b Quick End-to-End Verification Demo (< 1 min)

Reviewers can verify both stages rapidly without waiting for depth 10 by outputting a temporary STL and running MATLAB at **depth 6** (`64³`, headless):

```bash
# 1. Stage 1 (Python) — generate a temporary watertight STL
bone-to-stl data/Elbow_Joint_Region_CT.nii -o /tmp/elbow_demo.stl --hu-min 200 --min-component-mm3 10.34 --fill-holes --taubin-iterations 1
```

```matlab
% 2. Stage 2 (MATLAB) — fast depth-6 check (replace path on Windows if needed)
addpath('matlab_octree');
opts = struct('visualize', false, 'verbose', true);
[results, tree, metrics] = octree('/tmp/elbow_demo.stl', 6, opts);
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

<div align="center">

| Model & Format | Depth ($L$) | Dense Voxels ($N^3$) | Leaves (Empty / Filled / Mixed) | Reduction vs. $N^3$ | IoU | Dice | Chamfer (mm) | Hausdorff (mm) | 2:1 Balance | Total Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Wheel` (`.step`, 4,158 tris)* | `6` | `262,144` | `29,212` (`12,746` / `6,184` / `10,282`) | `88.86%` | `0.8487` | `0.9182` | `0.0025*` | `0.0073*` | `Yes` | `44.42 s` |
| `Elbow_Joint_Region_CT_bone` (`.stl`, 251,502 tris) | `8` | `16,777,216` | `190,310` (`67,334` / `46,793` / `76,183`) | `98.87%` | `0.8174` | `0.8995` | `0.5391` | `3.9794` | `Yes` (`95,194` pairs, `0` viol.) | `259.56 s` |
| `Elbow_Joint_Region_CT_bone` (`.stl`, 251,502 tris) | `10` | `1,073,741,824` | `3,551,500` (`1,169,184` / `1,135,454` / `1,246,862`) | `99.67%` | `0.9435` | `0.9709` | `0.1310` | `0.7900` | `Yes` (`522,502` pairs, `0` viol.) | `Not measured` |

</div>

*\*Note on `Wheel.step`: Presentation plots show coordinate extents of approximately `[-0.1, +0.1]` per axis (suggesting export in **meters**, where `0.0025 ≈ 2.5 mm` and `0.0073 ≈ 7.3 mm`, though the console report prints `mm` assuming millimeter input). Because `Wheel.step` is not bundled in this repository, its physical unit cannot be independently verified here.*

### 11.2 Stage 1 Mesh Provenance (`Elbow_Joint_Region_CT_bone.stl`)

<div align="center">

| Property | Measured Value |
| :---: | :---: |
| Source CT shape / spacing | `171 × 171 × 105` / `0.455 × 0.455 × 1.721 mm` |
| HU threshold / components removed | `hu_min = 200.0` / `13` of `14` (`67` voxels) |
| Vertices / triangles | `125,191` / `251,502` |
| File size | `12,575,184` bytes (`12.58 MB`) |
| Boundary / non-manifold / degenerate faces | `0` / `0` / `0` |
| Watertight / outward oriented | `true` / `true` |
| Signed volume / surface area | `99,360.89 mm³` / `40,378.89 mm²` |
| Bounding box extents (`X × Y × Z`) | `51.77 × 76.00 × 180.72 mm` |
| Independent binary STL re-import | `bounds_match_source_mesh = true` |

</div>

### 11.3 External Library & Memory Baseline Comparison (`benchmarks/`)

To complement the dense-grid reference, [`benchmarks/run_external_baselines.py`](benchmarks/run_external_baselines.py) benchmarks the exact same 5 watertight bone STLs at **matched physical cell edge length** $h_L = W_0 / 2^L$ (`W_0 = 1.20 × maxExtent`) against **`trimesh` surface voxelization**, **SciPy C++ `cKDTree`**, and exact **dense `uint8` / 1-bit packed** memory footprints (full data in [`benchmarks/baseline_comparison.csv`](benchmarks/baseline_comparison.csv)). Optional `open3d` (`RaycastingScene` BVH) and `openvdb` hooks are built into the script (not installed in this environment).

<div align="center">

| Bone (Depth 8, Matched $h_L$) | $h_8$ (mm) | MATLAB Build (s) | MATLAB Leaves (3-State + 2:1) | `trimesh` Build (s) | `trimesh` Vox (Surface-Only) | SciPy `cKDTree` 10k Query (ms) | Dense `uint8` (MB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Mandible` | `0.4709` | `33.13` | `280,358` | `8.72` | `86,247` | `106.21` | `16.0` |
| `Tibia` | `0.7515` | `13.94` | `144,978` | `10.56` | `45,223` | `29.35` | `16.0` |
| `Femur` | `2.0635` | `5.83` | `60,194` | `3.37` | `18,145` | `24.66` | `16.0` |
| `Middle Phalanx` | `0.4350` | `7.45` | `61,314` | `1.19` | `18,848` | `23.84` | `16.0` |
| `Radius` | `0.7638` | `4.07` | `37,640` | `0.69` | `11,159` | `35.05` | `16.0` |

</div>

<p align="center">
  <img src="docs/images/benchmark_baselines.png" alt="External baseline build time at depth 8 and analytical memory footprint at depth 10" width="92%"/>
</p>

<p align="center"><em>Fig. 12: Baseline comparison across all 5 watertight bones at matched <i>h</i><sub><i>L</i></sub>: (a) depth-8 build time for full 3-state 2:1 balanced MATLAB <code>octree.m</code> vs. surface-only <code>trimesh</code> voxelization, and (b) depth-10 analytical SoA payload (42 B/node estimate, excluding hash-table overhead) vs. dense 1024<sup>3</sup> 1-bit packed (<code>128 MB</code>) and <code>uint8</code> (<code>1,024 MB</code>) grids.</em></p>

- **Build-time trade-off:** At depths 6 and 8, `trimesh.voxelized()` is faster (`0.04–10.56 s` vs. `1.14–33.13 s`) because it computes **surface-only** voxels without interior `FILLED` classification, 26-neighbor 2:1 balancing, or clipped-area normals. At depth 10, `trimesh` exceeded `120 s` on `Mandible`, whereas `octree.m` completed all 5 bones (`39.38–340.87 s`).
- **Memory nuance (leaf count ≠ RAM; binary `MiB`):** Memory footprints in this section use binary mebibytes (`1 MiB = 1024² bytes`, labeled `MB` in the CSV/plot), whereas Stage 1 STL disk file size in §11.2 (`12.58 MB = 12,575,184 bytes`) uses decimal megabytes (`1 MB = 10⁶ bytes`). At depth 10 (`1024^3`), a `uint8` dense grid requires `1,024 MiB`, while a **1-bit packed** occupancy mask requires only `128 MiB`. Storing full geometric octree SoA payloads (`~42 B/node` lower bound, excluding hash-table overhead) uses `26.6 MiB` (`Radius`) to `208.2 MiB` (`Mandible`) — smaller than even 1-bit dense grids on slender bones (`3–5×`), yet larger on bulky geometries like `Mandible`.
- **Remaining gap:** Direct C++ benchmarking against **`OpenVDB`** and **`Open3D` `RaycastingScene` BVH** requires installing those native libraries (`pip install open3d openvdb` where wheels exist) and re-running `benchmarks/run_external_baselines.py`.

### 11.4 Experimental Interpretation & Reproducibility Status

- **Scaling efficiency:** Increasing the elbow model depth from `8` to `10` ($64\times$ more dense voxels) increases leaf count from `190,310` to `3,551,500` while boosting reduction from `98.87%` to `99.67%`, cutting Chamfer error by `4.1×` (`0.5391 mm` $\rightarrow$ `0.1310 mm`), and cutting Hausdorff error by `5.0×` (`3.9794 mm` $\rightarrow$ `0.7900 mm`).
- **Conservative boundary labeling (algebraic redundancy):** `Recall = 1.0000` on every run and `Precision = IoU` identically because every `MIXED` boundary cell enclosing triangles is treated as occupied (`FN = 0` by construction); these values verify conservative enclosure of the input mesh, not independent anatomical sensitivity.
- **Best-fit use cases (what this pipeline is good for):**
  - **FEA / CFD / biomechanics meshing prep:** Verified **26-neighbor 2:1 balance** ($|d_a - d_b| \le 1$) eliminates abrupt cell-size jumps across bone boundaries.
  - **Slender, elongated bones at high resolution (`1024^3`):** On `Radius`, `Femur`, and `Middle Phalanx`, leaf count drops by **`99.91%–99.95%`** and estimated SoA payloads (`26.6–44.8 MiB`) beat both `uint8` (`1,024 MiB`) and 1-bit packed (`128 MiB`) dense grids.
  - **Full 3-state solid modeling (not surface-only):** Distinguishes `EMPTY` void, `FILLED` solid interior, and `MIXED` surface boundary for collision queries, volumetric analysis, and downstream octree-based ML pipelines.
  - **Surface-orientation-sensitive reconstruction:** `MIXED` leaves retain Sutherland-Hodgman clipped, area-weighted normals free from grazing-triangle bias (exportable via `exportMixedForPython`).
  - **Reproducible CT-to-Octree research:** Combines validated millimeter-scale watertight STL export + JSON provenance with deterministic MATLAB octrees, `17` unit tests, empirical multi-bone results consistent with first-order $\mathcal{O}(h^1)$ convergence (`16.033 ± 0.240×` from `L6` to `L10`; nominal `16.000×`), and publication-ready diagnostics.
- **What it is not designed for:** Raw real-time speed against C++ sparse libraries (`OpenVDB`, `Open3D`) or ultra-low-RAM storage on bulky solid shapes at `1024^3` (where a 1-bit dense occupancy mask can be smaller than full geometric octree nodes).

### 11.5 Limitations & Threats to Validity

- **No independent anatomical ground truth:** All octree metrics (`IoU`, `Dice`, `Chamfer`, `Hausdorff`) measure **geometric discretization fidelity to the input STL**, not true patient anatomy.
- **Anisotropic CT spacing vs. octree error:** The sample elbow CT has voxel spacing `0.455 × 0.455 × 1.721 mm` (`3.78×` coarser along Z). Sub-millimeter depth-10 octree distances (`Chamfer = 0.1310 mm`, `Hausdorff = 0.7900 mm`) reflect octree-to-STL accuracy only and do **not** represent CT-to-patient accuracy, which remains limited by the `1.721 mm` slice thickness, partial-volume effects, HU thresholding, and smoothing.
- **Artificial FOV boundary caps:** Because `Elbow_Joint_Region_CT_bone.stl` touches the scan border (`mask_touches_fov_border = true`), 1-voxel zero padding closes truncated ends with flat planar caps. Watertightness alone does not establish anatomical completeness.
- **Not clinically validated:** Automated HU thresholds are starting points only; this pipeline is for engineering and research use, **not clinical diagnosis or surgical manufacturing**.
- **Unitless STL convention:** Binary STL carries no unit metadata; millimeters (`mm`) are preserved strictly by pipeline convention.
- Figs. 15(c) and 16(a) subsample rendered primitives (`100k` points / `50k` cubes per class) to keep interactive plotting responsive; volumetric metrics are computed on the full tree, while Chamfer and Hausdorff use finite surface samples (Section 9, Theory).

### 11.6 Computational Performance

<p>Verified benchmark hardware (multi-bone suite): <strong>MATLAB R2025b (25.2)</strong>, Windows 10 Home, <code>15.88 GB</code> RAM, <code>8</code> logical processors.</p>

<div align="center">

| Run / Cohort | Load (s) | Build (s) | Validate (s) | Total (s) | Environment |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `Wheel.step` (depth 6) | `1.80` | `15.52` | `26.71` | `44.42` | Presentation run |
| `Elbow` (depth 8) | `0.94` | `144.20` | `111.59` | `259.56` | Presentation run |
| 5-Bone Cohort (depth 6, mean ± std) | `0.15 ± 0.08` | `2.00 ± 1.29` | `69.12 ± 9.74` | `71.37 ± 8.37` | MATLAB R2025b |
| 5-Bone Cohort (depth 8, mean ± std) | `0.10 ± 0.05` | `12.88 ± 11.91` | `91.55 ± 17.24` | `105.67 ± 9.61` | MATLAB R2025b |
| 5-Bone Cohort (depth 10, mean ± std) | `0.17 ± 0.12` | `130.91 ± 125.13` | `165.44 ± 41.35` | `296.55 ± 163.86` | MATLAB R2025b |

</div>

### 11.7 Troubleshooting

<div align="center">

| Symptom / Error | Cause | Fix |
| :---: | :---: | :---: |
| `bone_to_stl` exit code `2` | Output STL not watertight | Check `--hu-min` or remove `--no-repair` |
| `octree:InputNotFound` | Empty `matlab_octree/input/` | Run Stage 1 first or pass an explicit path |
| High RAM at depth 9–10 | Legacy struct array enabled | Keep `compactTree = 'auto'` (default) |
| Slow Fig. 16 rendering | High cube count | Lower `maxPatchCubes` or set `visualize = false` |

</div>

### 11.8 Stage Outputs & Visual Evidence

<div align="center">

| SolidWorks CAD Model (`Wheel.step`) | Adaptive Octree Cutaway (Depth 6) |
| :---: | :---: |
| <img src="docs/images/stage_wheel_cad.png" alt="SolidWorks Wheel CAD model" width="95%"/> | <img src="docs/images/stage_wheel_octree_cutaway.png" alt="Wheel octree cutaway depth 6" width="95%"/> |

</div>

<p align="center"><em>Fig. 13: Initial CAD validation benchmark on <code>Wheel.step</code> (<code>4,158</code> triangles) at depth <i>L</i> = 6 (64<sup>3</sup>): (left) original SolidWorks solid model and (right) adaptive octree cutaway (<code>IoU = 0.8487</code>, <code>Dice = 0.9182</code>, <code>88.86%</code> leaf reduction).</em></p>
<p align="center">
  <img src="docs/images/stage_elbow_slice_audit_d8.png" alt="Elbow depth-8 cross-section slice audit" width="85%"/>
</p>
<div align="center">

| Zoomed Cortical Shaft Audit | Zoomed Elbow Joint Audit |
| :---: | :---: |
| <img src="docs/images/stage_elbow_slice_audit_zoom1.png" alt="Zoomed slice audit cortical shaft" width="95%"/> | <img src="docs/images/stage_elbow_slice_audit_zoom2.png" alt="Zoomed slice audit joint cavity" width="95%"/> |

</div>

<p align="center"><em>Fig. 14: Depth-8 elbow bone cross-section audit at <i>X</i> = 225.56 mm (<code>11,969</code> cells, <code>95,194</code> touching pairs, <code>0</code> violations): (top) full slice and (bottom) zoomed views verifying adaptive cell grading along thin cortical walls and complex joint cavities.</em></p>
<p align="center">
  <img src="matlab_octree/output/figure1_octree_hierarchy.png" alt="Depth-10 elbow octree hierarchy" width="90%"/>
</p>
<p align="center"><em>Fig. 15: Adaptive octree hierarchy on <code>Elbow_Joint_Region_CT_bone.stl</code> at depth <i>L</i> = 10 (1024<sup>3</sup>): (a) reference watertight mesh, (b) 2:1 balanced lattice, and (c) surface <code>MIXED</code> leaf centers colored by depth (subsampled to <code>100k / 1,247k</code> for rendering).</em></p>
<p align="center">
  <img src="matlab_octree/output/figure2_volumetric_cutaway.png" alt="Depth-10 three-state voxelization and interior cutaway" width="85%"/>
</p>
<p align="center"><em>Fig. 16: Three-state volumetric partitioning of <code>Elbow_Joint_Region_CT_bone.stl</code> at depth <i>L</i> = 10: (a) <code>Filled</code> interior and <code>Mixed</code> surface cubes (capped at <code>50k</code> per class), and (b) longitudinal cutaway at <i>X</i> &le; 225.6 mm.</em></p>
<p align="center">
  <img src="matlab_octree/output/figure3_validation_dashboard.png" alt="Depth-10 quantitative validation dashboard" width="92%"/>
</p>
<p align="center"><em>Fig. 17: Validation dashboard for <code>Elbow_Joint_Region_CT_bone.stl</code> across depths <i>l</i> = 1&hellip;10: (a) volumetric IoU and Dice score, (b) boundary Chamfer distance convergence against the &frac12; <i>h</i><sub><i>l</i></sub> reference slope, (c) element-count scaling vs. dense <i>N</i><sup>3</sup>, and (d) final summary statistics.</em></p>
<p align="center">
  <img src="matlab_octree/output/figure4_section_scaling_audit.png" alt="Depth-10 cross-section depth scaling and 2:1 audit" width="92%"/>
</p>
<p align="center"><em>Fig. 18: Cross-section audit at <i>X</i> = 225.56 mm (<code>67,733</code> cells): (a) adaptive depth distribution with cell-width annotations, and (b) occupancy classes (<code>Empty</code>, <code>Filled</code>, <code>Mixed</code>) with verified 26-neighbor 2:1 balance audit (<code>522,502</code> pairs, <code>0</code> violations).</em></p>
<p align="center">
  <img src="python_ct_to_stl/docs/launcher_window.png" alt="BoneToSTL Python GUI launcher" width="58%"/>
</p>
<p align="center"><em>Fig. 19: Standalone GUI launcher (<code>python_ct_to_stl/launcher.py</code>) for Stage 1 CT-to-binary-STL conversion without using the command line.</em></p>

### 11.9 Nomenclature

<div align="center">

| Symbol | Description | Unit |
| :---: | :---: | :---: |
| $\mu$ | Linear X-ray attenuation coefficient | $\mathrm{cm}^{-1}$ |
| $\mathrm{HU}$ | Hounsfield Unit calibrated CT intensity | HU |
| $V_{\text{vox}}, V_{\min}$ | Single-voxel volume / minimum kept component volume | $\mathrm{mm}^3$ |
| $\mathbf{A}$ | NIfTI voxel-to-patient RAS affine matrix | mm |
| $L, d, l$ | Octree maximum depth / level index | `-` |
| $N = 2^L$ | Equivalent dense grid resolution per axis | voxels |
| $h_l = W_0 / 2^l$ | Octree cell edge length at depth $l$ | mm |
| $m(i, j, k)$ | 3D Morton Z-order bit-interleaved code | `-` |
| $K(d, m)$ | 64-bit packed hash-table location key | `-` |
| $A_t^{\text{clip}}$ | Area of triangle $t$ clipped inside an octree cell | $\mathrm{mm}^2$ |
| $w(\mathbf{q})$ | Generalized Winding Number | `-` |
| $\mathrm{IoU}, \mathrm{Dice}$ | Volumetric overlap / similarity indices | `-` |
| $d_{\text{Chamfer}}, d_{\text{Hausdorff}}$ | Mean and max bidirectional surface distance | mm |

</div>

---

## 12. Validation & Reproducibility

### 12.1 Multi-Bone Reproducibility & Statistical Validation (`15` Watertight Runs)

To address single-model reproducibility limitations, the exact same `octree.m` engine (`paddingFrac = 0.10`, `compactTree = 'auto'`, `streamMemoryMB = 128`, `slicePlane = 'x'`, `sliceRatio = 0.50`) was executed across **5 independent watertight anatomical bone models** (mandible, tibia, femur, middle phalanx, radius) at depths `6`, `8`, and `10` on **MATLAB R2025b (`25.2`)**, Windows 10 Home, `15.88 GB` RAM, `8` logical processors (`15` watertight runs, `0` failures). Full machine-readable logs are archived in [`validation_results/summary_table.csv`](validation_results/summary_table.csv) and [`validation_results/VALIDATION_REPORT.md`](validation_results/VALIDATION_REPORT.md) (the archived CSV also contains one additional open-mesh depth-6 NIfTI row, `skull/CT_Philips.nii.gz`, `isWatertight = 0`, which is excluded from the 5-bone watertight aggregate statistics below).

#### Aggregated Statistics Across the `5` Watertight Bones (95% Student-t CI, df = 4)

<div align="center">

| Depth | IoU (mean ± std) | 95% CI (IoU) | Dice (mean ± std) | Leaf Red. % (mean ± std) | Chamfer mm (mean ± std) | Hausdorff mm (mean ± std) | Total Time s (mean ± std) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `6` (`64^3`) | `0.6094 ± 0.1177` | `[0.4633, 0.7556]` | `0.7520 ± 0.0907` | `96.95 ± 2.20` | `2.1951 ± 1.6383` | `6.3891 ± 4.8181` | `71.37 ± 8.37` |
| `8` (`256^3`) | `0.8676 ± 0.0483` | `[0.8077, 0.9276]` | `0.9285 ± 0.0276` | `99.30 ± 0.60` | `0.5476 ± 0.4100` | `1.7070 ± 0.9372` | `105.67 ± 9.61` |
| `10` (`1024^3`) | `0.9634 ± 0.0142` | `[0.9458, 0.9810]` | `0.9813 ± 0.0074` | `99.83 ± 0.15` | `0.1375 ± 0.1040` | `0.3931 ± 0.2886` | `296.55 ± 163.86` |

</div>

#### Per-Bone Depth-10 Results & First-Order Convergence Ratios

Halving cell width $h$ once per depth yields a **nominal $4.000\times$** reduction per 2-depth step (**$16.000\times$** from `L6` to `L10`) under first-order scaling. Reported Student-$t$ intervals (`df = 4`) reflect **between-geometry variance across 5 different bone mesh models**, not repeated trials on a single scan:

<div align="center">

| Bone Model | Faces | Leaves (L10) | Red. % (L10) | IoU (L10) | Dice (L10) | Chamfer L6 → L8 → L10 (mm) | L6 / L8 | L8 / L10 | L6 / L10 | Time L10 (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `skull/BodyParts3D_Mandible` | `21,658` | `4,549,273` | `99.58%` | `0.9728` | `0.9862` | `1.1697 → 0.2932 → 0.0739` | `3.99×` | `3.97×` | `15.83×` | `573.66` |
| `shin/tibia_model` | `16,046` | `2,314,467` | `99.78%` | `0.9817` | `0.9908` | `1.8168 → 0.4605 → 0.1141` | `3.95×` | `4.04×` | `15.92×` | `318.37` |
| `thigh/BodyParts3D_Femur_Right` | `12,990` | `942,131` | `99.91%` | `0.9570` | `0.9780` | `5.0532 → 1.2635 → 0.3191` | `4.00×` | `3.96×` | `15.83×` | `209.28` |
| `finger/mean_Middle` | `8,772` | `978,230` | `99.91%` | `0.9603` | `0.9797` | `1.0707 → 0.2669 → 0.0656` | `4.01×` | `4.07×` | `16.32×` | `183.09` |
| `forearm/Radius` | `14,656` | `581,442` | `99.95%` | `0.9452` | `0.9718` | `1.8653 → 0.4539 → 0.1147` | `4.11×` | `3.96×` | `16.27×` | `198.34` |
| **Observed Mean ± Std** *(nominal)* | — | — | **`99.83 ± 0.15%`** | **`0.9634 ± 0.0142`** | **`0.9813 ± 0.0074`** | — | **`4.011 ± 0.060`** *(4.00)* | **`3.997 ± 0.051`** *(4.00)* | **`16.033 ± 0.240`** *(16.00)* | **`296.55 ± 163.86`** |

</div>

Every single watertight run (`15 / 15`) passed exact leaf-sum integrity (`Empty + Filled + Mixed = Leaves`), verified 26-neighbor 2:1 balance (`isBalanced2to1 = 1`), and conservative outer enclosure (`Recall = 1.0000`).

<p align="center">
  <img src="docs/images/validation_multibone_summary.png" alt="Multi-bone IoU, normalized first-order Chamfer convergence, and runtime scaling" width="96%"/>
</p>

<p align="center"><em>Fig. 20: Multi-bone reproducibility summary across 5 watertight anatomical bone mesh models (depths 6, 8, and 10 on MATLAB R2025b): (a) volumetric IoU vs. depth, (b) normalized sampled Chamfer error consistent with first-order <i>O</i>(<i>h</i><sup>1</sup>) scaling (nominal 4&times; reduction per 2 depths), and (c) total pipeline runtime scaling.</em></p>

#### Depth-10 Full-Resolution Results Per Bone (`1024^3`, Large View)

<p align="center"><strong>Mandible</strong> — <code>IoU = 0.9728</code> &middot; <code>Dice = 0.9862</code> &middot; <code>Chamfer = 0.0739 mm</code> &middot; <code>99.58%</code> reduction</p>

<p align="center">
  <img src="docs/images/validation/mandible_d10_figure2.png" alt="Mandible depth 10 cutaway" width="90%"/>
</p>

<p align="center">
  <img src="docs/images/validation/mandible_d10_figure4.png" alt="Mandible depth 10 cross-section audit" width="90%"/>
</p>

<p align="center"><em>Fig. 21: Mandible depth-10 (1024<sup>3</sup>) three-state volumetric cutaway (top) and cross-section depth scaling &amp; 2:1 balance audit (bottom).</em></p>

<p align="center"><strong>Tibia</strong> — <code>IoU = 0.9817</code> &middot; <code>Dice = 0.9908</code> &middot; <code>Chamfer = 0.1141 mm</code> &middot; <code>99.78%</code> reduction</p>

<p align="center">
  <img src="docs/images/validation/tibia_d10_figure2.png" alt="Tibia depth 10 cutaway" width="90%"/>
</p>

<p align="center">
  <img src="docs/images/validation/tibia_d10_figure4.png" alt="Tibia depth 10 cross-section audit" width="90%"/>
</p>

<p align="center"><em>Fig. 22: Tibia depth-10 (1024<sup>3</sup>) three-state volumetric cutaway (top) and cross-section depth scaling &amp; 2:1 balance audit (bottom).</em></p>

<p align="center"><strong>Femur</strong> — <code>IoU = 0.9570</code> &middot; <code>Dice = 0.9780</code> &middot; <code>Chamfer = 0.3191 mm</code> &middot; <code>99.91%</code> reduction</p>

<p align="center">
  <img src="docs/images/validation/femur_d10_figure2.png" alt="Femur depth 10 cutaway" width="90%"/>
</p>

<p align="center">
  <img src="docs/images/validation/femur_d10_figure4.png" alt="Femur depth 10 cross-section audit" width="90%"/>
</p>

<p align="center"><em>Fig. 23: Femur depth-10 (1024<sup>3</sup>) three-state volumetric cutaway (top) and cross-section depth scaling &amp; 2:1 balance audit (bottom).</em></p>

<p align="center"><strong>Middle Phalanx</strong> — <code>IoU = 0.9603</code> &middot; <code>Dice = 0.9797</code> &middot; <code>Chamfer = 0.0656 mm</code> &middot; <code>99.91%</code> reduction</p>

<p align="center">
  <img src="docs/images/validation/finger_d10_figure2.png" alt="Middle phalanx depth 10 cutaway" width="90%"/>
</p>

<p align="center">
  <img src="docs/images/validation/finger_d10_figure4.png" alt="Middle phalanx depth 10 cross-section audit" width="90%"/>
</p>

<p align="center"><em>Fig. 24: Middle phalanx depth-10 (1024<sup>3</sup>) three-state volumetric cutaway (top) and cross-section depth scaling &amp; 2:1 balance audit (bottom).</em></p>

<p align="center"><strong>Radius</strong> — <code>IoU = 0.9452</code> &middot; <code>Dice = 0.9718</code> &middot; <code>Chamfer = 0.1147 mm</code> &middot; <code>99.95%</code> reduction</p>

<p align="center">
  <img src="docs/images/validation/radius_d10_figure2.png" alt="Radius depth 10 cutaway" width="90%"/>
</p>

<p align="center">
  <img src="docs/images/validation/radius_d10_figure4.png" alt="Radius depth 10 cross-section audit" width="90%"/>
</p>

<p align="center"><em>Fig. 25: Radius depth-10 (1024<sup>3</sup>) three-state volumetric cutaway (top) and cross-section depth scaling &amp; 2:1 balance audit (bottom).</em></p>

### 12.2 Software & Telemetry Verification

- **Stage 1 (`python_ct_to_stl/tests/`):** 3 `pytest` modules covering synthetic isotropic/anisotropic/oblique geometry, HU thresholding, speckle removal, watertightness, Taubin smoothing, and raw binary STL verification.
- **Stage 2 (`matlab_octree/TestOctree.m`):** 17 `matlab.unittest` cases covering 13-axis SAT, GWN, thin hollow shells, clipped normals, 26-neighbor 2:1 balancing, depth-10 SoA equivalence, and Y-slab streaming equivalence.

### 12.3 Reproducibility Checklist

<div align="center">

| Item | Status | Location |
| :---: | :---: | :---: |
| Stage 1 Python source & tests | Yes | `python_ct_to_stl/` |
| Stage 2 MATLAB source & 17 unit tests | Yes | `matlab_octree/` |
| Sample input CT volume (`.nii`) | Yes | `data/Elbow_Joint_Region_CT.nii` |
| Intermediate watertight STL + JSON | Yes | `matlab_octree/input/` |
| Method diagrams & stage screenshots | Yes | `docs/images/` (Figs. 1–11, 13–14) |
| Verified depth-10 elbow figures (Figs. 15–18, incl. `figure4_section_scaling_audit.png`) | Yes | `matlab_octree/output/` |
| Multi-bone validation CSV & report (`15` watertight runs reported here; archived CSV includes 16th open-mesh row) | Yes | `validation_results/` (`summary_table.csv`, `VALIDATION_REPORT.md`) |
| Multi-bone summary & depth-10 galleries | Yes | `docs/images/validation_multibone_summary.png`, `docs/images/validation/` (Figs. 20–25) |
| External baseline script, CSV & plot (`trimesh`, `cKDTree`, dense) | Yes | `benchmarks/`, `docs/images/benchmark_baselines.png` (`Fig. 12`) |
| Open-source license | Yes | [MIT License](LICENSE) |

</div>

---

## 13. Academic Attribution, Team, License & Citation

Developed at **Ferdowsi University of Mashhad** under the supervision of **Dr. Motakef**.

### 13.1 Team

<div align="center">

| Name | Role | Affiliation | GitHub |
| :---: | :---: | :---: | :---: |
| Mohsen Mirmehrabi | Author / Lead Developer | Ferdowsi University of Mashhad | [@Mmirmehrabi](https://github.com/Mmirmehrabi) |
| Dr. Motakef | Supervisor | Ferdowsi University of Mashhad | — |

</div>

### 13.2 References

1. Gargantini, I. (1982). *Linear Octtrees for Fast Processing of Three-Dimensional Objects.* CGIP, 20(4), 365–374.
2. Tatarchenko, M., Dosovitskiy, A., & Brox, T. (2017). *Octree Generating Networks.* IEEE ICCV, 2107–2115.
3. Akenine-Möller, T. (2001). *Fast 3D Triangle-Box Overlap Testing.* J. Graphics Tools, 6(1), 29–33.
4. Jacobson, A., Kavan, L., & Sorkine-Hornung, O. (2013). *Robust Inside-Outside Segmentation using Generalized Winding Numbers.* ACM TOG (SIGGRAPH), 32(4).
5. Bern, M., & Plassmann, P. (2000). *Mesh Generation.* Handbook of Computational Geometry, Chap. 6, Elsevier, 291–332.
6. Lorensen, W. E., & Cline, H. E. (1987). *Marching Cubes: A High Resolution 3D Surface Construction Algorithm.* ACM SIGGRAPH, 21(4), 163–169.
7. Lewiner, T., Lopes, H., Vieira, A. W., & Tavares, G. (2003). *Efficient Implementation of Marching Cubes' Cases with Topological Guarantees.* J. Graphics Tools, 8(2), 1–15.
8. Taubin, G. (1995). *A Signal Processing Approach to Fair Surface Design.* ACM SIGGRAPH, 351–358.
9. Otsu, N. (1979). *A Threshold Selection Method from Gray-Level Histograms.* IEEE Trans. SMC, 9(1), 62–66.
10. Chernyaev, E. (1995). *Marching Cubes 33: Construction of Topologically Correct Isosurfaces.* CERN Technical Report, CERN-CN-95-17.
11. Newman, T. S., & Yi, H. (2006). *A Survey of the Marching Cubes Algorithm.* Computers & Graphics, 30(5), 854–879. DOI: `10.1016/j.cag.2006.07.021`.

### 13.3 Community, Support & License

- **Contributions & Tests:** See [CONTRIBUTING.md](CONTRIBUTING.md) for environment setup, style checks, and PR guidelines.
- **Code of Conduct:** Participation is governed by the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md).
- **Bug Reports & Feature Requests:** Open an issue via [GitHub Issues](https://github.com/Mmirmehrabi/ct-to-adaptive-octree/issues).
- **Citation Metadata:** Machine-readable metadata is provided in [CITATION.cff](CITATION.cff).

This project is licensed under the [MIT License](LICENSE).

### 13.4 Citation

```bibtex
@misc{mirmehrabi2026ctadaptiveoctree,
  author       = {Mirmehrabi, Mohsen},
  title        = {End-to-End Clinical CT to Adaptive 3D Octree Pipeline (Python + MATLAB)},
  year         = {2026},
  howpublished = {\url{https://github.com/Mmirmehrabi/ct-to-adaptive-octree}},
  note         = {Ferdowsi University of Mashhad; watertight binary STL reconstruction with Morton-keyed 26-neighbor 2:1 balanced adaptive octree validation}
}
```
