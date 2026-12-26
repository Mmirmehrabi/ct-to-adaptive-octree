---
title: 'CT-to-Adaptive-Octree: An End-to-End Python and MATLAB Pipeline for Watertight Anatomical Mesh Reconstruction and 2:1-Balanced 3D Octree Validation'
tags:
  - Python
  - MATLAB
  - adaptive octree
  - medical imaging
  - computed tomography
  - marching cubes
  - surface reconstruction
  - Morton encoding
authors:
  - name: Mohsen Mirmehrabi
    orcid: 0009-0006-4438-0692
    corresponding: true
    affiliation: 1
  # Optional: uncomment if Dr. Motakef is a co-author
  # - name: FirstName Motakef
  #   orcid: 0000-0000-0000-0000
  #   affiliation: 1
affiliations:
  - name: Department of Mechanical Engineering, Ferdowsi University of Mashhad, Mashhad, Iran
    index: 1
date: 25 December 2026
bibliography: paper.bib
---

# Summary

Converting clinical computed tomography (CT) volumes into spatially indexed, simulation-ready 3D representations requires bridging two distinct technical domains: medical image segmentation and computational geometry. `ct-to-adaptive-octree` is an open-source, two-stage scientific software pipeline written in Python and MATLAB that automates this workflow end to end.

In Stage 1 (`python_ct_to_stl`), the `bone-to-stl` package ingests clinical NIfTI CT volumes (`.nii`, `.nii.gz`) and extracts millimeter-scale, watertight, outward-oriented IEEE-754 binary STL surface meshes using Hounsfield Unit (HU) or Otsu thresholding [@Otsu:1979], 26-connected component filtering, affine-aware Marching Cubes [@Lorensen:1987; @Newman:2006], optional shrinkage-resistant Taubin smoothing [@Taubin:1995], and an independent raw binary re-import audit backed by schema-versioned JSON provenance. In Stage 2 (`matlab_octree`), a base-MATLAB engine (`octree.m`) partitions the resulting STL (or `.step`/`.stp`, `.nii`, and micro-CT `.tif` inputs) into a pointerless, 64-bit Morton-keyed [@Gargantini:1982], three-state (`EMPTY`, `FILLED`, `MIXED`) [@Tatarchenko:2017] adaptive octree up to depth 10 ($1024^3$ equivalent resolution). The engine enforces 13-axis Separating Axis Theorem (SAT) triangle-box overlap tests [@AkenineMoller:2001], Sutherland-Hodgman clipped area-weighted surface normals, ray-parity and Generalized Winding Number (GWN) [@Jacobson:2013] inside-outside classification, verified 26-neighborhood 2:1 balancing [@Bern:2000], and memory-bounded Y-slab streaming validation.

# Statement of need

Dense uniform voxelization of anatomical CT structures scales cubically as $\mathcal{O}(N^3)$, requiring more than $1.07 \times 10^9$ cells at $N = 1024$ even though most of the bounding volume consists of homogeneous air or solid interior. Researchers in biomechanics, finite element and fluid-structure preprocessing, and 3D geometric deep learning routinely need adaptive spatial partitions that concentrate resolution on thin cortical boundaries while maintaining strict topological and geometric guarantees.

In practice, assembling a reproducible pipeline from clinical scans to validated adaptive octrees exposes subtle failure modes: applying anisotropic voxel spacing twice during surface extraction, retaining floating speckle components or non-manifold edges that break ray-parity queries, introducing false-positive boundary cells via naive bounding-box overlap tests, or exhausting workstation memory when evaluating volumetric overlap and surface distance metrics at $1024^3$ resolution. `ct-to-adaptive-octree` addresses these needs by pairing a strictly audited Python CT-to-STL converter with a deterministic, toolbox-free MATLAB octree builder and quantitative validation suite.

# State of the field

Existing tools address isolated portions of this workflow rather than providing an integrated, audited CT-to-balanced-octree pipeline. Interactive medical imaging suites such as 3D Slicer [@Fedorov:2012] excel at visual segmentation and surface export but do not provide scriptable 26-neighbor 2:1-balanced octree generation or streaming geometric error audits. Python geometry libraries such as `trimesh` [@DawsonHaggerty:2019] offer rapid surface voxelization, yet do not perform three-state interior/exterior partitioning, 2:1 neighbor grading, or clipped surface normal estimation. High-performance C++ libraries such as Open3D [@Zhou:2018] and OpenVDB [@Museth:2013] provide fast sparse spatial structures and ray-casting backends, but are not native to MATLAB engineering workflows and do not expose verified 26-neighborhood 2:1 octree balancing paired with Sutherland-Hodgman clipped boundary normals and Y-slab validation diagnostics. `ct-to-adaptive-octree` complements these ecosystems by targeting reproducibility, topological verification, and MATLAB/Python interoperability rather than competing on raw C++ execution speed.

# Software design and architecture

The pipeline enforces an explicit compatibility contract between its two stages: Stage 1 emits little-endian IEEE-754 binary STL files preserved directly in physical NIfTI RAS millimeters (avoiding unitless normalization or double-applied voxel spacing) and verifies zero boundary edges, zero non-manifold edges, positive signed volume, and exact bounds upon raw NumPy re-import.

Stage 2 stores nodes in a compact Struct-of-Arrays (SoA) layout indexed by a 64-bit composite key packing tree depth into bits 56–63 and the interleaved 3D Morton Z-order code into bits 0–55. Boundary intersection uses 13-axis SAT rather than axis-aligned bounding-box tests to eliminate corner false positives, while `MIXED` boundary leaves clip intersecting triangles against all six cell half-spaces before computing area-weighted surface normals, preventing bias from large grazing facets. Non-intersecting cells are classified via vertical ray parity on watertight surfaces with an automatic GWN fallback for open meshes, followed by iterative 26-neighborhood 2:1 balancing ($|d_a - d_b| \le 1$) and full-tree balance verification. To validate depth-10 trees on standard workstations (16 GB RAM), Y-slab streaming evaluates exact $N^3$ voxel confusion counts (`IoU`, `Dice`, `Precision`, `Recall`) slice by slice and extracts exposed boundary faces for BVH-accelerated sampled-point-to-triangle Chamfer and Hausdorff distance evaluation.

![Three-state depth-10 ($1024^3$) volumetric partitioning and longitudinal cutaway of the reconstructed clinical elbow joint CT bone (`Elbow_Joint_Region_CT_bone.stl`).\label{fig:cutaway}](figures/figure2_volumetric_cutaway.png){ width=88% }

![Depth-10 cross-section audit at $X = 225.56\text{ mm}$ (67,733 cells) showing (a) adaptive depth grading with cell-width annotations and (b) three-state occupancy classes with verified 26-neighbor 2:1 balance (522,502 touching pairs, 0 violations).\label{fig:audit}](figures/figure4_section_scaling_audit.png){ width=94% }

# Verification and reproducibility

The software is verified by continuous integration across Linux and Windows, covering 3 `pytest` test modules for synthetic isotropic/anisotropic CT geometry, HU thresholding, smoothing, and raw STL auditing in Python, alongside 17 `matlab.unittest` cases in base MATLAB validating 13-axis SAT rejection, GWN stability on thin hollow shells, clipped normal accuracy, 26-neighbor 2:1 balancing, compact SoA equivalence at depth 10, and exact equivalence between Y-slab streaming and full-grid evaluation.

On the bundled clinical elbow CT volume (`Elbow_Joint_Region_CT.nii`, $171 \times 171 \times 105$, voxel spacing $0.455 \times 0.455 \times 1.721\text{ mm}$), Stage 1 produces a watertight mesh of 251,502 triangles (`12.58 MB`), and Stage 2 at depth 10 reduces `1,073,741,824` equivalent dense voxels to `3,551,500` leaves (`99.67%` leaf-count reduction) with `IoU = 0.9435`, `Dice = 0.9709`, sampled `Chamfer = 0.1310 mm`, `Hausdorff = 0.7900 mm`, and zero 2:1 balance violations across `522,502` touching cross-section pairs (\autoref{fig:cutaway}; \autoref{fig:audit}). Cross-geometry reproducibility across 5 watertight anatomical bone mesh models (mandible, tibia, femur, middle phalanx, and radius; 15 runs at depths 6, 8, and 10 on MATLAB R2025b) achieved mean depth-10 `IoU = 0.9634 ± 0.0142`, `Dice = 0.9813 ± 0.0074`, `99.83% ± 0.15%` leaf reduction, and empirical Chamfer scaling consistent with first-order $\mathcal{O}(h)$ convergence (`L6/L10 = 16.033 ± 0.240` vs. nominal `16.000`, \autoref{fig:multibone}). All metrics measure geometric discretization fidelity to the input mesh rather than clinical anatomical ground truth, and the software is intended strictly for engineering and research use.

![Multi-bone reproducibility benchmark across 5 watertight anatomical bone models at depths 6, 8, and 10, showing (a) volumetric IoU, (b) first-order sampled Chamfer convergence, and (c) total runtime scaling.\label{fig:multibone}](figures/validation_multibone_summary.png){ width=96% }

| Bone Model | Leaves (L10) | Leaf Red. (%) | IoU | Dice | Chamfer (mm) | L6/L10 Ratio | Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mandible | 4,549,273 | 99.58 | 0.9728 | 0.9862 | 0.0739 | 15.83× | 573.66 |
| Tibia | 2,314,467 | 99.78 | 0.9817 | 0.9908 | 0.1141 | 15.92× | 318.37 |
| Femur | 942,131 | 99.91 | 0.9570 | 0.9780 | 0.3191 | 15.83× | 209.28 |
| Middle phalanx | 978,230 | 99.91 | 0.9603 | 0.9797 | 0.0656 | 16.32× | 183.09 |
| Radius | 581,442 | 99.95 | 0.9452 | 0.9718 | 0.1147 | 16.27× | 198.34 |

: Depth-10 ($1024^3$) validation summary across the 5 watertight anatomical bone mesh models (MATLAB R2025b, Windows 10 Home, 15.88 GB RAM). \label{tab:validation}

# AI usage disclosure

Large language model assistants were used to help draft documentation, unit test scaffolding, and refactoring edits during development. All algorithmic design choices, numerical verification checks, unit tests, and benchmark outputs were reviewed and executed by the author.

# Acknowledgements

This software was developed at the Department of Mechanical Engineering, Ferdowsi University of Mashhad, under the academic supervision of Dr. Motakef.

# References
