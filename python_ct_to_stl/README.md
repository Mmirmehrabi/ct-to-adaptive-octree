# Bone CT/mask NIfTI → watertight binary STL (mm) for Octree

`bone_to_stl.py` converts a 3-D bone CT volume or an existing binary/label mask
(`.nii`, `.nii.gz`) into a **clean, watertight, millimetre-scale binary STL** that
can be passed directly to MATLAB:

```matlab
model = octree("bone_clean.stl", 7);
```

The script is a single, dependency-light module with a CLI, and is designed
around one rule: **anatomical fidelity and geometric accuracy come before visual
smoothness or polygon count**.

---

## 1. Installation

Python ≥ 3.11 is required.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| Package | Role |
| --- | --- |
| `numpy` | array math, binary STL encoding, independent STL verification |
| `nibabel` | NIfTI reading (affine, `pixdim`, units) and mask writing |
| `scikit-image` | `marching_cubes`, connected components |
| `scipy` | hole filling, neighbourhood statistics |
| `trimesh` | vertex welding, hole repair, Taubin smoothing, cross-check audit (optional, strongly recommended) |

For development:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest ruff mypy
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check . ; .\.venv\Scripts\python.exe -m mypy .
```

---

## 2. Usage

> Prefer no command line? See §8 for the standalone `BoneToSTL.exe`.

```powershell
# Binary or label mask (auto-detected)
python bone_to_stl.py bone_mask.nii.gz -o bone_clean.stl

# CT volume in Hounsfield Units (cortical/general bone starting point)
python bone_to_stl.py scan.nii.gz -o bone_clean.stl --hu-min 300

# Single label from a multi-label segmentation
python bone_to_stl.py labels.nii.gz --label-id 2 -o femur.stl

# Aggressive speckle removal by physical volume + light smoothing
python bone_to_stl.py scan.nii.gz --hu-min 250 --min-component-mm3 5 --taubin-iterations 5
```

### Console summary

```
==============================================================
BONE -> BINARY STL SUMMARY
==============================================================
Input file                : bone_mask.nii.gz
Input shape (i, j, k)     : (72, 84, 56)
Voxel spacing (mm)        : dx=0.500  dy=0.600  dz=1.200
Voxel volume (mm^3)       : 0.3600
Segmentation mode         : binary mask
Foreground voxels         : 14,736 -> 14,733
Components removed        : 2 (kept 3, 3 voxels, min 3 vox)
Output STL                : bone_clean.stl  (0.99 MB)
Vertices / faces          : 10,406 / 20,796
Watertight (edge audit)   : YES  (boundary=0, non-manifold=0)
Watertight (trimesh)      : YES
Winding                   : consistent, outward (flipped)
Enclosed volume (mm^3)    : 5291.040
Surface area (mm^2)       : 3830.910
Bounding box (mm)         : X=25.642  Y=54.086  Z=40.800
Bounding box min (mm)     : (-34.625, 12.953, -7.400)
Degenerate / duplicate    : 0 / 0
STL re-import verified    : triangles=20,796, bounds_match=True
Metadata JSON             : bone_clean_metadata.json
==============================================================
```

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--hu-min` | `200` | Lower HU threshold. A conventional *starting point*, not a validated bone threshold — always inspect the result. |
| `--hu-max` | none | Optional upper HU bound. |
| `--otsu` | off | Derive the threshold with Otsu's method instead. |
| `--label-id` | none | Keep one label of a label volume. |
| `--force-mask` / `--force-threshold` | off | Override the automatic mask-vs-HU decision. |
| `--min-component-mm3` | `1.0` | Speckle filter expressed as a physical volume (converted to voxels). |
| `--min-component-voxels` | none | Direct voxel-count override. |
| `--no-component-filter` | off | Keep every component (still counted). |
| `--fill-holes` | off | Fill enclosed cavities. Off by default because it changes anatomy. |
| `--taubin-iterations` | `0` | Light, volume-preserving Taubin smoothing passes. |
| `--no-repair` | off | Do not attempt trimesh hole filling. |
| `--allow-open-surface` | off | Write the STL even if it is not watertight (exit code 0). |
| `--save-mask` | none | Save the cleaned mask (`.nii.gz`) with its original affine. |
| `--json` | `<output>_metadata.json` | Provenance/quality report path. |

### Exit codes

| Code | Meaning |
| --- | --- |
| `0` | STL written and watertight |
| `2` | STL written but **not** watertight (unless `--allow-open-surface`) |
| `1` | Fatal error (bad geometry, empty mask, unreadable file, …) |

---

## 3. What the pipeline does

1. **Legacy-free NIfTI interpretation**
   - Reads `pixdim` and converts `meter`/`mm`/`micron` to millimetres.
   - Uses the **affine (sform/qform)** as the authoritative voxel→patient transform
     and warns when it disagrees with `pixdim`.
   - Warns on missing sform/qform, shear, and negative determinant (mirrored grid).
2. **Segmentation** — binary mask, single/multi label mask, or HU threshold
   (user, range, or Otsu).
3. **Component filtering** — 26-connected components; every component below the
   size criterion is removed and *counted*, never silently.
4. **Surface extraction** — `marching_cubes` on the **zero-padded mask in index
   space**, followed by the full affine. The physical spacing is therefore
   applied **exactly once**, which is correct for anisotropic *and* oblique data.
   - The one-voxel background padding closes surfaces that touch the FOV border.
5. **Conservative cleanup** — vertex welding, duplicate/degenerate face removal,
   optional hole repair, optional Taubin (λ/μ) smoothing. **No decimation, no
   Laplacian shrinkage.**
6. **Orientation** — the enclosed signed volume is computed; if it is negative the
   winding is flipped so that all normals point outward (CCW).
7. **Binary STL export** — 80-byte header that never starts with `solid`,
   `uint32` triangle count, 50-byte `float32` records with zero attribute bytes.
8. **Independent verification** — the file is re-read with raw `struct`/numpy
   parsing: exact byte size, triangle count, finiteness, re-derived connectivity,
   watertightness, positive volume, and a bounding-box match against the source
   mesh. The audit code is numpy-only, so it is not the same code that produced
   the mesh.
9. **Provenance** — `<output>_metadata.json` records units, coordinate system,
   source hash (anonymised), header geometry, thresholds, cleanup parameters,
   quality metrics, STL verification and library versions.

---

## 4. Geometry conventions

* Vertices are written in **millimetres**, in the volume's own patient space
  (NIfTI **RAS**). No centering, rotation, flipping or rescaling is applied.
* Voxel index `(i, j, k)` → vertex `p = A[:3,:3] @ (v_index - padding) + A[:3,3]`
  where `A` is the NIfTI affine. `v_index` comes from marching cubes run at unit
  spacing, so no double spacing is possible.
* A mask spanning `n` voxel centres along an axis therefore becomes `n × spacing`
  millimetres wide (the iso-surface lies half a voxel outside the outermost
  centre).

## 5. Known limitations

* **Automated thresholds are not clinical decisions.** Default `--hu-min 200`
  is a convenience value, not a validated bone threshold. Automated
  reconstruction always requires human review.
* **Marching cubes bevels voxel-sharp corners and edges**, so the enclosed volume
  and the surface area of a synthetic box come out a few percent below the
  analytic value. The bounding box — the quantity the Octree uses — stays exact.
* A mask clipped by the field of view produces a *technically* closed surface with
  a flat artificial cap. The summary prints
  `WARNING: mask touches the volume border`; the anatomy there is truncated.
* STL stores `float32`, i.e. ~7 significant digits. Coordinates far from the
  origin (e.g. > 10⁴ mm) lose sub-micron precision only — acceptable for CT, but
  it is a format property, not a pipeline error.
* Thin one-voxel structures can appear/disappear depending on the threshold and
  the partial-volume effect; that is a property of the source data, not of the
  surface extractor.
* Taubin smoothing slightly changes the surface (volume change is reported); the
  un-smoothed mesh is always reproducible by setting `--taubin-iterations 0`.

**This tool is not clinically validated, not a medical device, and must not be
used for patient-specific diagnosis or manufacturing without independent
verification.**

---

## 6. Repository layout

```
bone_to_stl.py                  # the converter (CLI + library functions)
pyproject.toml                  # dependencies, ruff / mypy / pytest configuration
requirements.txt                # pinned runtime dependencies
tests/
    test_mesh_and_export.py     # audit + binary STL unit tests
    test_pipeline.py            # end-to-end synthetic geometry tests
```

### Library use

```python
from pathlib import Path

from bone_to_stl import (
    audit_mesh,
    build_bone_mask,
    extract_mesh_index_space,
    load_nifti_volume,
    write_binary_stl,
)

data, geometry, header_info = load_nifti_volume(Path("scan.nii.gz"))
mask, summary = build_bone_mask(
    data,
    force_mask=False,
    force_threshold=False,
    label_id=None,
    hu_min=300.0,
    hu_max=None,
    use_otsu=False,
)
vertices, faces = extract_mesh_index_space(mask, geometry)
print(audit_mesh(vertices, faces).watertight)
write_binary_stl(Path("bone_clean.stl"), vertices, faces)
```

---

## 7. Test evidence (synthetic, analytic geometry)

| Check | Result |
| --- | --- |
| 11-voxel cube, 1 mm isotropic | extent exactly 11.000 mm, volume within 2 % (MC bevels) |
| Anisotropic 0.5 × 0.7 × 2.5 mm | extent exactly 5.0 × 7.0 × 15.0 mm → spacing applied once |
| Oblique 20° + 50 mm offset origin | bounds match `A @ index` within 0.35 mm |
| Header in metres | identical mm geometry after unit conversion |
| Speckle removal | 3 components in, 2 removed, 9 voxels reported |
| HU thresholding | only the 1200 HU shell survives; volume matches 16³−10³ mm³ |
| Label selection | label 2 only, 10 mm extent |
| FOV-clipped mask | still watertight (padding), flagged in the report |
| Empty segmentation | exit code 1, no file written |
| Taubin ×5 | watertight, < 5 % volume change |
| Binary STL | exact byte size, no `solid` prefix, zero attribute bytes, bounds match, independent audit watertight |

---

## 8. Standalone Windows executable (`BoneToSTL.exe`)

The conversion can be frozen into one self-contained executable, so the target
machine needs **no Python, no virtual environment and no `pip install`**.

### Build

```powershell
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1 -Clean
```

`build_exe.ps1` installs PyInstaller into `.venv` if needed, freezes
`launcher.py` + `bone_to_stl.py`, embeds `assets/app.ico`, and smoke-tests the
result. Output: `dist\BoneToSTL.exe` (single file, ~74 MB compressed).

### Three ways to run it

| How | Behaviour |
| --- | --- |
| **Double-click** | Opens the window shown in `docs/launcher_window.png`: input volume, output STL, segmentation mode (auto-detect / binary-label mask / HU threshold), HU min/max, label id, Otsu, minimum component size, Taubin passes, cavity filling, live console log, and *Open output folder*. |
| **Drag a `.nii`/`.nii.gz` onto the icon** | Runs with the CLI defaults (auto-detect segmentation, `--hu-min 200`) and writes `<input name>_bone.stl` **next to the input file**. The console stays open so the summary can be read. |
| **Shell / `.bat` / Task Scheduler** | Byte-for-byte the same CLI as §2 — every flag and exit code is unchanged. |

```powershell
# Batch use: identical flags to the Python CLI
.\dist\BoneToSTL.exe scan.nii.gz --hu-min 300 -o bone_clean.stl
.\dist\BoneToSTL.exe --help
```

### Behaviour details

* When the executable runs frozen **and** no `-o/--output` is passed, the output
  defaults to `<input base name>_bone.stl` beside the input instead of the
  current working directory. This only affects the frozen build; the Python CLI
  keeps its documented `bone_clean.stl` default.
* The window writes the **same** `*_metadata.json` provenance file as the CLI.
* Progress is shown with an indeterminate bar; the log prints the full summary,
  including the watertightness audit and the independent STL re-import check.
* Everything runs locally. No scan data leaves the machine.

### Notes and limitations

* A one-file PyInstaller build unpacks its libraries into `%TEMP%` on every
  start: the first window may take several seconds to appear on slow disks.
* The executable is **not code-signed**. Windows SmartScreen may ask for
  confirmation the first time; sign the binary for distribution inside an
  organisation rather than disabling system protection.
* Antivirus heuristics sometimes flag unsigned PyInstaller binaries. Rebuilding
  locally with the same script is the recommended remedy.
* Rebuild after changing `bone_to_stl.py` — the executable embeds a copy of it.
* The icon is `assets/app.ico`; regenerate it with
  `python assets/_make_icon.py`.
