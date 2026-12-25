# Scientific Validation Report — Adaptive 3D Octree (`Depth 6 / 8 / 10`)

**Engine:** `E:\projects\Octree\Codes\Matlab octree\octree.m` (Pointerless Morton Hash-Table Octree, 13-Axis SAT, Clipped-Area Normals, Ray Parity / GWN, 26-Neighbor 2:1 Balancing, Y-Slab Streaming Validation)  
**Runner:** `E:\projects\Octree\Codes\Matlab octree\run_validation_suite.m`  
**Environment:** MATLAB R2025b (`25.2`), Windows 10 Home, `15.88 GB` RAM, `8` logical processors  
**Master CSV:** `summary_table.csv` (`16` completed runs, `0` failures)  
**Settings:** `paddingFrac = 0.10`, `compactTree = 'auto'` (SoA-only above `500,000` nodes), `streamMemoryMB = 128`, `slicePlane = 'x'`, `sliceRatio = 0.50`, `boneThresholdHU = 300.0` (for HU CT).

---

## 1. Complete Quantitative Results (`16` Verified Runs)

| Category | Model | Depth | Grid ($N^3$) | Faces | Watertight | Nodes | Leaves | Empty / Filled / Mixed | 2:1 Bal. | IoU | Dice | Recall | Chamfer (mm) | Hausdorff (mm) | Leaf Red. (%) | Build (s) | Validate (s) | Total (s) | SoA Mode |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `skull` | `CT_Philips.nii.gz` | 6 | `64^3` | `40,000` | No | `43,569` | `38,123` | `14,319 / 10,041 / 13,763` | Yes | `0.8944` | `0.9442` | `1.0000` | `3.5364` | `36.0340` | `85.46` | `27.38` | `175.33` | `237.61` | No |
| `skull` | `BodyParts3D_Mandible` | 6 | `64^3` | `21,658` | Yes | `20,017` | `17,515` | `9,311 / 2,307 / 5,897` | Yes | `0.6744` | `0.8056` | `1.0000` | `1.1697` | `2.9927` | `93.32` | `4.28` | `52.95` | `57.74` | No |
| `skull` | `BodyParts3D_Mandible` | 8 | `256^3` | `21,658` | Yes | `320,409` | `280,358` | `111,833 / 73,596 / 94,929` | Yes | `0.8984` | `0.9465` | `1.0000` | `0.2932` | `0.7353` | `98.33` | `33.13` | `63.56` | `99.58` | No |
| `skull` | `BodyParts3D_Mandible` | 10 | `1024^3` | `21,658` | Yes | `5,199,169` | `4,549,273` | `1,596,777 / 1,430,996 / 1,521,500` | Yes | `0.9728` | `0.9862` | `1.0000` | `0.0739` | `0.1923` | `99.58` | `340.87` | `232.39` | `573.66` | **Yes** |
| `finger` | `mean_Middle` | 6 | `64^3` | `8,772` | Yes | `5,497` | `4,810` | `3,233 / 343 / 1,234` | Yes | `0.5875` | `0.7402` | `1.0000` | `1.0707` | `4.3524` | `98.17` | `1.66` | `67.30` | `69.09` | No |
| `finger` | `mean_Middle` | 8 | `256^3` | `8,772` | Yes | `70,073` | `61,314` | `27,476 / 13,353 / 20,485` | Yes | `0.8547` | `0.9216` | `1.0000` | `0.2669` | `1.5306` | `99.63` | `7.45` | `88.22` | `96.36` | No |
| `finger` | `mean_Middle` | 10 | `1024^3` | `8,772` | Yes | `1,117,977` | `978,230` | `354,974 / 294,708 / 328,548` | Yes | `0.9603` | `0.9797` | `1.0000` | `0.0656` | `0.1748` | `99.91` | `62.85` | `120.03` | `183.09` | **Yes** |
| `forearm` | `Radius` | 6 | `64^3` | `14,656` | Yes | `4,097` | `3,585` | `2,709 / 105 / 771` | Yes | `0.4621` | `0.6321` | `1.0000` | `1.8653` | `4.9348` | `98.63` | `1.36` | `76.64` | `78.16` | No |
| `forearm` | `Radius` | 8 | `256^3` | `14,656` | Yes | `43,017` | `37,640` | `18,748 / 6,900 / 11,992` | Yes | `0.8076` | `0.8936` | `1.0000` | `0.4539` | `1.2039` | `99.78` | `4.07` | `95.94` | `100.49` | No |
| `forearm` | `Radius` | 10 | `1024^3` | `14,656` | Yes | `664,505` | `581,442` | `219,880 / 168,391 / 193,171` | Yes | `0.9452` | `0.9718` | `1.0000` | `0.1147` | `0.2830` | `99.95` | `39.38` | `158.81` | `198.34` | **Yes** |
| `thigh` | `BodyParts3D_Femur_Right` | 6 | `64^3` | `12,990` | Yes | `5,345` | `4,677` | `3,187 / 291 / 1,199` | Yes | `0.5531` | `0.7123` | `1.0000` | `5.0532` | `14.8993` | `98.22` | `1.14` | `75.58` | `76.85` | No |
| `thigh` | `BodyParts3D_Femur_Right` | 8 | `256^3` | `12,990` | Yes | `68,793` | `60,194` | `27,664 / 12,883 / 19,647` | Yes | `0.8456` | `0.9163` | `1.0000` | `1.2635` | `3.2114` | `99.64` | `5.83` | `107.47` | `113.92` | No |
| `thigh` | `BodyParts3D_Femur_Right` | 10 | `1024^3` | `12,990` | Yes | `1,076,721` | `942,131` | `346,508 / 280,837 / 314,786` | Yes | `0.9570` | `0.9780` | `1.0000` | `0.3191` | `0.8735` | `99.91` | `59.48` | `149.65` | `209.28` | **Yes** |
| `shin` | `tibia_model` | 6 | `64^3` | `16,046` | Yes | `10,769` | `9,423` | `5,003 / 1,439 / 2,981` | Yes | `0.7701` | `0.8701` | `1.0000` | `1.8168` | `4.7664` | `96.41` | `1.58` | `73.12` | `75.02` | No |
| `shin` | `tibia_model` | 8 | `256^3` | `16,046` | Yes | `165,689` | `144,978` | `57,976 / 38,819 / 48,183` | Yes | `0.9318` | `0.9647` | `1.0000` | `0.4605` | `1.8539` | `99.14` | `13.94` | `102.56` | `117.97` | No |
| `shin` | `tibia_model` | 10 | `1024^3` | `16,046` | Yes | `2,645,105` | `2,314,467` | `814,256 / 727,531 / 772,680` | Yes | `0.9817` | `0.9908` | `1.0000` | `0.1141` | `0.4418` | `99.78` | `151.95` | `166.33` | `318.37` | **Yes** |

---

## 2. Convergence Verification ($\mathcal{O}(h)$ Boundary Error Scaling)

For a surface-adaptive octree, halving the cell size $h$ once per depth level predicts a **$4.00\times$ reduction** in Chamfer distance per 2-depth step ($\Delta L = 2$, $h_L / h_{L+2} = 4$):

| Anatomical Bone | Chamfer L6 (mm) | Chamfer L8 (mm) | Ratio L6 / L8 | Chamfer L10 (mm) | Ratio L8 / L10 | Overall L6 / L10 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `skull/BodyParts3D_Mandible` | `1.1697` | `0.2932` | `3.99×` | `0.0739` | `3.97×` | `15.83×` |
| `finger/mean_Middle` | `1.0707` | `0.2669` | `4.01×` | `0.0656` | `4.07×` | `16.32×` |
| `forearm/Radius` | `1.8653` | `0.4539` | `4.11×` | `0.1147` | `3.96×` | `16.27×` |
| `thigh/BodyParts3D_Femur_Right` | `5.0532` | `1.2635` | `4.00×` | `0.3191` | `3.96×` | `15.83×` |
| `shin/tibia_model` | `1.8168` | `0.4605` | `3.95×` | `0.1141` | `4.04×` | `15.92×` |

**Key scientific takeaway:** Every single bone exhibits textbook first-order convergence ($\mathcal{O}(h^1)$, ratios `3.95×–4.11×` per 2 depths and `15.83×–16.32×` from L6 to L10 vs. theoretical `16.00×`), while achieving **`99.58%–99.95%` leaf count reduction** relative to an equivalent dense `1024^3` voxel grid and maintaining **verified 26-neighbor 2:1 balance** and **`1.0000` volumetric recall** (conservative outer boundary enclosure).

---

## 3. Artifacts Saved Per Run

Each folder `<category>\<modelStem>\depth_<dd>\` contains:
- `figure1_octree_hierarchy.png` — 3D reference mesh, 2:1 balanced wireframe lattice, and depth-colored surface leaves.
- `figure2_volumetric_cutaway.png` — 3-state solid voxelization and cutaway view.
- `figure3_validation_dashboard.pdf` & `.png` — IoU/Dice vs. depth, Chamfer $\mathcal{O}(h)$ convergence with $\frac{1}{2} h_l$ reference slope, element count scaling vs. $N^3$, and summary table.
- `figure4_section_scaling_audit.png` — 2D cross-section depth labels and independent 2:1 adjacency audit.
- `step_log.txt` — Full verbatim console diary of every pipeline stage (`[Config]`, `[Import]`, `[Octree]`, `[Validate]`, `[Export]`).
- `metrics.json` — Machine-readable record, `depthEvolution` curves, MATLAB version, and timestamp.
- `summary.mat` — MATLAB `rec` and `metrics` structs for direct plotting/analysis.

---

## 4. Honest Limitations & Resuming Additional Models

1. **Non-watertight NIfTI isosurface (`skull/CT_Philips.nii.gz`):** `reducepatch` simplification (`maxSurfaceFaces = 40000`) produced an open mesh (`isWatertight = false`, `meshVolume = NaN`). Depth `6` completed cleanly (`IoU = 0.8944`, `Validate = 175.33 s`), while higher depths fall back from vertical ray parity to Generalized Winding Number sampling over millions of query points (~hours). For fast high-depth runs from NIfTI/CT volumes, repair/close the extracted surface mesh to watertight 2-manifold topology first.
2. **Remaining queue (not yet run in this session):**
   - `hand/Hand_template_Bones_only_3D_printable.stl` (`387,692` faces — very dense; expect long runtime at L10).
   - Secondary variants across the 6 folders (`mean_{Index,Ring,Little}.stl`, `Ulna.stl`, `BodyParts3D_{Femur_Left,Tibia_*,Fibula_*,Radius_Right,Ulna_Right}.stl`, `fibula_model.stl`, `CT_AVM.nii.gz`, `CT_Electrodes.nii.gz`, `forearm_bone_mask.nii`, etc.).

To resume and run any remaining files without re-running the 16 completed jobs:

```matlab
cd('E:\projects\Octree\Codes\Matlab octree')

% Run hand folder at depths 6 & 8:
run_validation_suite(Mode="primary", Categories="hand", Depths=[6, 8], Resume=true);

% Run ALL 24 files at depths 6 & 8 (skips completed runs automatically):
run_validation_suite(Mode="all", Depths=[6, 8], Resume=true);

% Run specific additional bones at depth 10:
run_validation_suite(Mode="all", Categories=["finger","forearm","thigh","shin"], Depths=10, Resume=true);
```
