#!/usr/bin/env python3
"""Bone CT / micro-CT / mask volume to watertight binary STL in millimetres.

Supports both NIfTI volumes (``.nii``, ``.nii.gz``) and large 1000+ slice
micro-CT TIFF stacks (a directory of 2-D ``.tif``/``.tiff`` slices or a single
3-D multi-page ``.tif``/``.tiff`` file) with low-RAM streaming loading and
chunked binary STL export.

The script is designed for the Octree downstream pipeline, i.e. the result must be
usable directly by ``octree('bone_clean.stl', 7)`` (MATLAB):

* binary STL, little-endian IEEE-754 float32, 80-byte header that never starts with
  ``solid`` (avoids ASCII/binary parser ambiguity),
* vertices expressed directly in **millimetres** (STL is unitless), no centering,
  no rescaling, no arbitrary rotation (unless ``--origin-to-zero`` is requested,
  in which case the exact shift vector is recorded in the provenance JSON),
* closed (watertight) 2-manifold surface with consistent, outward-pointing outer
  normals and inward-pointing internal cavity normals (preserving marrow spaces
  and pores for Octree inside/outside queries),
* no degenerate / duplicated / non-finite primitives.

Pipeline
--------
1. Load the NIfTI volume or streaming-load/downsample a micro-CT TIFF stack
   together with its physical voxel spacing in millimetres.
2. Optionally denoise micro-CT data (median, Gaussian, polar ring removal).
3. Build a bone mask: binary/label mask, Hounsfield Unit threshold, or micro-CT
   thresholding (manual, Otsu, 3-class Multi-Otsu, or local adaptive).
4. Remove small disconnected components (speckle) by 26-connectivity analysis
   (using ``cc3d`` when installed, falling back to ``skimage.measure.label``).
5. Optionally export QC slice previews (``--qc-dir`` / ``--qc-only``).
6. Run marching cubes on the zero-padded ``uint8`` mask in **index space**, then
   apply the full affine once (correct for oblique and anisotropic volumes).
7. Conservative mesh cleanup (vertex welding, duplicate/degenerate handling,
   optional QEM decimation, optional ``pymeshfix`` repair, optional light Taubin
   smoothing) with cavity-preserving orientation.
8. Chunk-write the binary STL and independently re-import it (full or streaming
   ``--fast-verify`` mode) to verify file integrity, bounds, and mm extents.
9. Print a concise summary and write a provenance JSON next to the STL.

Typical use
-----------
    python bone_to_stl.py scan.nii.gz -o bone_clean.stl --hu-min 200
    python bone_to_stl.py mask.nii.gz -o bone_clean.stl
    python bone_to_stl.py ./microct_slices -o bone_clean.stl --voxel-size-um 15 --otsu
    python bone_to_stl.py stack.tif -o bone_clean.stl --voxel-size-um 12 --downsample 2

Exit codes
----------
0   success, surface watertight (or ``--allow-open-surface`` / ``--qc-only``)
2   written but the surface is NOT watertight (see report), unless
    ``--allow-open-surface`` was given (then exit code 0)
1   fatal error

Core dependencies: numpy, scipy, scikit-image, nibabel (for NIfTI).
Optional dependencies: trimesh, tifffile (for TIFF), connected-components-3d
(``cc3d``), fast_simplification, pymeshfix, matplotlib.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import re
import struct
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, cast

import numpy as np

try:  # pragma: no cover - optional dependency guard
    import nibabel as _nibabel_module
except ImportError:  # pragma: no cover
    _nibabel_module = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency guard
    import trimesh as _trimesh_module
except ImportError:  # pragma: no cover
    _trimesh_module = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency guard
    import tifffile as _tifffile_module
except ImportError:  # pragma: no cover
    _tifffile_module = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency guard
    import cc3d as _cc3d_module
except ImportError:  # pragma: no cover
    _cc3d_module = None

try:  # pragma: no cover - optional dependency guard
    import fast_simplification as _fast_simplification_module
except ImportError:  # pragma: no cover
    _fast_simplification_module = None

try:  # pragma: no cover - optional dependency guard
    import pymeshfix as _pymeshfix_module
except ImportError:  # pragma: no cover
    _pymeshfix_module = None

try:  # pragma: no cover - optional dependency guard
    import matplotlib as _matplotlib_module
except ImportError:  # pragma: no cover
    _matplotlib_module = None

from scipy import ndimage as ndi
from skimage import measure

# Typed as ``Any``: the optional modules are checked for availability at runtime
# (``is None``) while their third-party stubs are incomplete.
nib: Any = _nibabel_module
trimesh: Any = _trimesh_module
tifffile: Any = _tifffile_module
cc3d: Any = _cc3d_module
fast_simplification: Any = _fast_simplification_module
pymeshfix: Any = _pymeshfix_module
matplotlib: Any = _matplotlib_module

__version__ = "1.1.0"

# --- Constants ---------------------------------------------------------------

#: Iso-level used by marching cubes on a {0, 1} mask (mid-way between voxels).
MASK_ISO_LEVEL = 0.5

#: Saddle-tie-safe iso-level for binary ``uint8`` Lewiner marching cubes.
#: At exactly ``0.5``, opposing diagonal voxels produce symmetric saddle ties
#: (``f0 + f3 == f1 + f2``) that cause Lewiner's lookup table to emit duplicate
#: coincident faces and non-manifold edges on spongy trabecular bone. Shifting
#: by ``-1e-5`` resolves every binary saddle tie cleanly toward 26-connectivity
#: with only 0.00001-voxel displacement (well below float32 and imaging limits).
BINARY_MC_ISO_LEVEL = 0.49999

#: 26-connectivity structuring element for 3-D connected components.
FULL_3D_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)

#: Conversion factors of the NIfTI spatial units to millimetres.
NIFTI_UNIT_TO_MM: dict[str, float] = {
    "meter": 1000.0,
    "mm": 1.0,
    "micron": 0.001,
    "unknown": 1.0,
}

#: Conversion factors of common microscopy/TIFF spatial units to micrometres.
UNIT_TO_UM: dict[str, float] = {
    "nm": 1e-3,
    "nanometer": 1e-3,
    "nanometre": 1e-3,
    "um": 1.0,
    "µm": 1.0,
    "μm": 1.0,
    "\\u00b5m": 1.0,
    "micron": 1.0,
    "microns": 1.0,
    "micrometer": 1.0,
    "micrometre": 1.0,
    "mm": 1e3,
    "millimeter": 1e3,
    "millimetre": 1e3,
    "cm": 1e4,
    "centimeter": 1e4,
    "centimetre": 1e4,
    "m": 1e6,
    "meter": 1e6,
    "metre": 1e6,
    "in": 25400.0,
    "inch": 25400.0,
    "inches": 25400.0,
}

#: Binary STL record layout: normal, 3 vertices, attribute byte count.
STL_RECORD = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attributes", "<u2"),
    ]
)
STL_HEADER_SIZE = 80
STL_COUNT_SIZE = 4
STL_RECORD_SIZE = STL_RECORD.itemsize  # 50 bytes

#: Default chunk size (triangles) for streaming STL write and fast verification.
STL_CHUNK_SIZE = 500_000

#: Above this triangle count, suggest ``--fast-verify`` to save RAM.
FAST_VERIFY_SUGGEST_FACES = 5_000_000

#: Header text; must not start with b"solid" (ASCII STL ambiguity).
STL_HEADER_TEXT = f"bone surface | binary STL | units=mm | bone_to_stl {__version__}"

#: Relative tolerance accepted between header pixdim and affine column norms.
PIXDIM_AFFINE_RTOL = 0.01

#: Maximum sample count used for fast strided Otsu / Multi-Otsu estimation.
OTSU_MAX_SAMPLES = 2_000_000

#: Supported TIFF suffixes (lower-case).
TIFF_SUFFIXES: frozenset[str] = frozenset({".tif", ".tiff"})

#: Default NIfTI minimum component volume in mm^3 (backward compatibility).
DEFAULT_NIFTI_MIN_COMPONENT_MM3 = 1.0


class ReconstructionError(RuntimeError):
    """Raised when the reconstruction cannot be performed reliably."""


# --- Data containers ---------------------------------------------------------


@dataclass(frozen=True)
class VolumeGeometry:
    """Voxel-to-patient/physical transform of a 3-D volume.

    Attributes:
        affine: 4x4 matrix mapping voxel indices to physical coordinates in
            millimetres.
        spacing_mm: Physical voxel size along each array axis in millimetres,
            taken from the affine column norms (authoritative).
        shape: Volume array shape.
        space: Name of the coordinate convention, e.g. ``"NIfTI RAS"`` or
            ``"Micro-CT right-handed (mm)"``.
        header_spacing_mm: Spacing values reported by the source header in mm.
    """

    affine: np.ndarray
    spacing_mm: np.ndarray
    shape: tuple[int, int, int]
    space: str
    header_spacing_mm: np.ndarray

    @property
    def voxel_volume_mm3(self) -> float:
        """Return the volume of a single voxel in cubic millimetres."""
        return float(np.prod(self.spacing_mm))


@dataclass
class SegmentationSummary:
    """Book-keeping of the mask generation and component filtering."""

    mode: str
    label_id: int | None = None
    hu_min: float | None = None
    hu_max: float | None = None
    threshold_source: str | None = None
    voxels_raw: int = 0
    voxels_after_components: int = 0
    components_total: int = 0
    components_kept: int = 0
    components_removed: int = 0
    voxels_removed: int = 0
    min_component_voxels: int = 0
    filled_voxels: int = 0
    border_clipped: bool = False
    fov_margin_px: int | None = None
    opening_iters: int = 0
    closing_iters: int = 0
    adaptive_block_size: int = 0
    keep_largest: int | None = None
    keep_smallest: int | None = None
    component_ids: list[int] | None = None
    cc_backend: str = "skimage"


@dataclass
class MeshAudit:
    """Topology and geometry report computed by native numpy code.

    The audit deliberately does not rely on trimesh so that it can act as an
    independent cross-check of the exported file.
    """

    n_vertices: int
    n_faces: int
    degenerate_faces: int
    duplicate_faces: int
    boundary_edges: int
    non_manifold_edges: int
    inconsistently_wound_edges: int
    euler_number: int
    signed_volume_mm3: float
    surface_area_mm2: float
    extents_mm: tuple[float, float, float]
    bounds_min_mm: tuple[float, float, float]
    bounds_max_mm: tuple[float, float, float]
    non_manifold_vertices: int = 0
    self_intersections: int | None = None

    @property
    def watertight(self) -> bool:
        """Return True if the surface is closed and manifold (2 faces per edge)."""
        return self.boundary_edges == 0 and self.non_manifold_edges == 0

    @property
    def winding_consistent(self) -> bool:
        """Return True if every directed edge is traversed exactly once."""
        return (
            self.watertight and self.inconsistently_wound_edges == 0 and self.degenerate_faces == 0
        )

    @property
    def outward_oriented(self) -> bool:
        """Return True if the enclosed signed volume is positive (CCW outward)."""
        return self.signed_volume_mm3 > 0.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "vertices": self.n_vertices,
            "faces": self.n_faces,
            "degenerate_faces": self.degenerate_faces,
            "duplicate_faces": self.duplicate_faces,
            "boundary_edges": self.boundary_edges,
            "non_manifold_edges": self.non_manifold_edges,
            "non_manifold_vertices": self.non_manifold_vertices,
            "inconsistently_wound_edges": self.inconsistently_wound_edges,
            "self_intersections": self.self_intersections,
            "euler_number": self.euler_number,
            "signed_volume_mm3": self.signed_volume_mm3,
            "surface_area_mm2": self.surface_area_mm2,
            "extents_mm": list(self.extents_mm),
            "bounds_min_mm": list(self.bounds_min_mm),
            "bounds_max_mm": list(self.bounds_max_mm),
            "watertight": self.watertight,
            "winding_consistent": self.winding_consistent,
            "outward_oriented": self.outward_oriented,
        }


# --- Small helpers -----------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    """Raise :class:`ReconstructionError` if ``condition`` is false."""
    if not condition:
        raise ReconstructionError(message)


def _is_tiff_input(path: Path) -> bool:
    """Return True if ``path`` points to a directory or a TIFF file."""
    return path.is_dir() or path.suffix.lower() in TIFF_SUFFIXES


def _natural_sort_key(path: Path) -> list[int | str]:
    """Return a natural sort key so ``slice_2.tif`` precedes ``slice_10.tif``."""
    parts = re.split(r"(\d+)", path.name)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def _sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file (anonymised source identifier)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_source_digest(path: Path, pattern: str = "*.tif*") -> str:
    """Compute a deterministic SHA-256 identifier for a file or TIFF directory.

    For single files this delegates directly to :func:`_sha256_of_file`. For
    directories it hashes a manifest of sorted TIFF filenames, file sizes, and
    the full SHA-256 digests of the first, middle, and last slice files.

    Args:
        path: Source file or directory.
        pattern: Glob filter used when ``path`` is a directory.

    Returns:
        Hex-encoded SHA-256 digest string.
    """
    if path.is_file():
        return _sha256_of_file(path)
    _require(path.is_dir(), f"Input path does not exist: {path}")

    files = sorted(
        (p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES),
        key=_natural_sort_key,
    )
    if not files:
        files = sorted((p for p in path.iterdir() if p.is_file()), key=_natural_sort_key)

    manifest = hashlib.sha256()
    manifest.update(f"directory_manifest_v1|count={len(files)}\n".encode())
    sample_indices: set[int] = set()
    if files:
        sample_indices = {0, len(files) // 2, len(files) - 1}

    for idx, item in enumerate(files):
        stat = item.stat()
        manifest.update(f"{item.name}|{stat.st_size}".encode())
        if idx in sample_indices:
            manifest.update(f"|sha256={_sha256_of_file(item)}".encode())
        manifest.update(b"\n")
    return manifest.hexdigest()


def _package_versions(names: Sequence[str]) -> dict[str, str]:
    """Return the installed versions of the requested distributions."""
    versions: dict[str, str] = {"bone_to_stl": __version__}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _fmt(value: float, digits: int = 3) -> str:
    """Format a float for the console summary."""
    return f"{value:.{digits}f}"


def _progress(current: int, total: int, label: str, *, quiet: bool = False) -> None:
    """Print lightweight periodic progress updates (suppressed under --quiet)."""
    if quiet or total <= 0:
        return
    step = max(1, total // 10)
    if current == 1 or current == total or current % step == 0:
        pct = 100.0 * current / total
        print(f"  [{label}] {current}/{total} ({pct:5.1f}%)", file=sys.stderr)


def _available_ram_gb() -> float | None:
    """Best-effort query of currently available workstation RAM in GiB."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return float(status.ullAvailPhys) / float(1024**3)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / float(1024**2)
    except Exception:
        return None
    return None


def _parse_voxel_size_um(values: Sequence[float] | None) -> tuple[float, float, float] | None:
    """Parse ``--voxel-size-um`` accepting either 1 isotropic float or 3 floats."""
    if values is None:
        return None
    if len(values) == 1:
        v = float(values[0])
        _require(math.isfinite(v) and v > 0.0, f"Invalid --voxel-size-um: {values!r}.")
        return (v, v, v)
    if len(values) == 3:
        dx, dy, dz = (float(values[0]), float(values[1]), float(values[2]))
        _require(
            all(math.isfinite(v) and v > 0.0 for v in (dx, dy, dz)),
            f"Invalid --voxel-size-um: {values!r}.",
        )
        return (dx, dy, dz)
    raise ReconstructionError(
        f"--voxel-size-um expects 1 isotropic value or 3 values (dx dy dz), got {len(values)}."
    )


def _parse_downsample(values: Sequence[int] | None) -> tuple[int, int, int]:
    """Parse ``--downsample`` accepting either 1 int ``k`` or 3 ints ``kz ky kx``."""
    if values is None:
        return (1, 1, 1)
    if len(values) == 1:
        k = int(values[0])
        _require(k >= 1, f"--downsample values must be >= 1, got {k}.")
        return (k, k, k)
    if len(values) == 3:
        kz, ky, kx = (int(values[0]), int(values[1]), int(values[2]))
        _require(
            kz >= 1 and ky >= 1 and kx >= 1,
            f"--downsample values must be >= 1, got {values!r}.",
        )
        return (kz, ky, kx)
    raise ReconstructionError(
        f"--downsample expects 1 integer (k) or 3 integers (kz ky kx), got {len(values)}."
    )


def degenerate_area_tolerance(spacing_mm: np.ndarray | Sequence[float] | None) -> float:
    """Return a scale-aware tolerance for ``double_area`` degenerate detection.

    For a micro-CT mesh with 5 um voxels (0.005 mm), typical triangle double
    areas are ~1e-5 mm^2, so a fixed ``1e-12`` threshold can be overly coarse
    at nanometre/sub-micron scales. Deriving the tolerance from
    ``min(spacing_mm) ** 2`` keeps degenerate detection meaningful across scales.

    Args:
        spacing_mm: Voxel spacing in millimetres.

    Returns:
        Positive floating-point tolerance for ``double_area``.
    """
    if spacing_mm is None:
        return 1e-12
    arr = np.asarray(spacing_mm, dtype=np.float64)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))) or float(np.min(arr)) <= 0.0:
        return 1e-12
    min_sp = float(np.min(arr))
    return max(1e-18, (min_sp**2) * 1e-8)


# --- 1. NIfTI loading --------------------------------------------------------


def load_nifti_volume(path: Path) -> tuple[np.ndarray, VolumeGeometry, dict[str, Any]]:
    """Load a NIfTI volume together with its physical geometry.

    The scaling factors stored in the NIfTI header (``scl_slope``/``scl_inter``)
    are applied by nibabel, therefore CT volumes converted with a correct
    DICOM-to-NIfTI tool already contain Hounsfield Units.

    Args:
        path: Path to a ``.nii`` or ``.nii.gz`` file.

    Returns:
        A tuple ``(data, geometry, header_info)`` where ``data`` is a 3-D
        ``float32`` array (index order ``i, j, k``), ``geometry`` carries the
        affine in millimetres and ``header_info`` is a JSON-friendly snapshot.

    Raises:
        ReconstructionError: If nibabel is missing, the file cannot be read, the
            array is not 3-D, the affine is singular, or the units are unknown
            in a way that would silently mis-scale the model.
    """
    _require(nib is not None, "nibabel is required to read NIfTI files (pip install nibabel).")
    _require(path.is_file(), f"Input file not found: {path}")

    try:
        image = nib.load(str(path))
    except Exception as exc:
        raise ReconstructionError(f"Cannot read NIfTI file {path}: {exc}") from exc

    data = np.asanyarray(image.get_fdata(dtype=np.float32))
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim == 4 and data.shape[-1] > 1:
        raise ReconstructionError(
            f"Volume has 4 dimensions {data.shape}; only single-volume 3-D data is supported."
        )
    _require(data.ndim == 3, f"Expected a 3-D volume, got shape {data.shape}.")
    _require(bool(np.isfinite(data).all()), "Volume contains NaN/Inf values.")

    header = image.header
    units_name, _time_units = header.get_xyzt_units()
    unit_factor = NIFTI_UNIT_TO_MM.get(str(units_name))
    if unit_factor is None:
        raise ReconstructionError(
            f"Unknown NIfTI spatial unit {units_name!r}; cannot guarantee millimetre scale."
        )
    if units_name == "unknown":
        print(
            "WARNING: NIfTI spatial units are 'unknown'; assuming millimetres. "
            "Verify the voxel size before using the STL for measurements.",
            file=sys.stderr,
        )

    pixdim_mm = np.abs(np.asarray(header["pixdim"][1:4], dtype=np.float64)) * unit_factor
    _require(
        bool(np.all(pixdim_mm > 0.0)),
        f"Invalid pixdim values in header: {pixdim_mm.tolist()}",
    )

    has_spatial_form = bool(header["qform_code"] > 0 or header["sform_code"] > 0)
    affine = np.asarray(image.affine, dtype=np.float64)
    if not has_spatial_form or not np.isfinite(affine).all():
        print(
            "WARNING: NIfTI header has no sform/qform; assuming an identity direction "
            "matrix. Voxel scale is correct but patient orientation is unverified.",
            file=sys.stderr,
        )
        affine = np.eye(4)
        affine[0, 0], affine[1, 1], affine[2, 2] = pixdim_mm

    # Unit conversion must be applied consistently to the whole transform.
    if unit_factor != 1.0:
        affine = affine.copy()
        affine[:3, :] *= unit_factor

    linear = affine[:3, :3]
    # Orthogonality is not required (oblique acquisitions are valid); a singular
    # matrix however means the geometry cannot be interpreted.
    det = float(np.linalg.det(linear))
    _require(
        abs(det) > 1e-12,
        "The affine matrix is singular (zero determinant); geometry is unusable.",
    )

    spacing_mm = np.linalg.norm(linear, axis=0)
    _require(bool(np.all(spacing_mm > 0.0)), "Degenerate affine: zero-length voxel axis.")

    scale_ratio = spacing_mm / pixdim_mm
    if bool(np.any(np.abs(scale_ratio - 1.0) > PIXDIM_AFFINE_RTOL)):
        print(
            "WARNING: header pixdim and affine column norms disagree "
            f"(pixdim={np.round(pixdim_mm, 4).tolist()} mm, "
            f"affine={np.round(spacing_mm, 4).tolist()} mm). "
            "The affine (sform/qform) is used because it is the authoritative transform.",
            file=sys.stderr,
        )

    orthogonality = np.abs(linear.T @ linear)
    off_diagonal = orthogonality - np.diag(np.diag(orthogonality))
    shear_ratio = float(np.max(off_diagonal) / np.max(np.diag(orthogonality)))
    if shear_ratio > 1e-3:
        print(
            "WARNING: the direction matrix is not orthogonal (shear component present); "
            "geometry is still mapped with the full affine but cannot be represented by "
            "a pure rotation + scaling. Verify the source header.",
            file=sys.stderr,
        )
    if det < 0.0:
        print(
            "WARNING: the affine has a negative determinant (mirrored voxel grid). "
            "Geometry is preserved as-is; triangle winding is corrected afterwards.",
            file=sys.stderr,
        )

    geometry = VolumeGeometry(
        affine=affine,
        spacing_mm=spacing_mm,
        shape=(int(data.shape[0]), int(data.shape[1]), int(data.shape[2])),
        space="NIfTI RAS (Right-Anterior-Superior)",
        header_spacing_mm=pixdim_mm,
    )
    header_info = {
        "shape_ijk": [int(v) for v in data.shape],
        "voxel_spacing_mm": [float(v) for v in spacing_mm],
        "header_pixdim_mm": [float(v) for v in pixdim_mm],
        "spatial_units_in_header": str(units_name),
        "affine_voxel_to_ras_mm": [[float(v) for v in row] for row in affine],
        "affine_determinant": det,
        "direction_matrix_orthogonal": bool(shear_ratio <= 1e-3),
        "has_sform_or_qform": has_spatial_form,
        "volume_min": float(np.min(data)),
        "volume_max": float(np.max(data)),
        "dtype_scaled": str(data.dtype),
    }
    return data, geometry, header_info


# --- 1b. Micro-CT TIFF stack loading & diagnostics ---------------------------


def _rational_to_float(value: Any) -> float | None:
    """Convert a TIFF rational tag value ``(num, den)`` or number to float."""
    if value is None:
        return None
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        if float(den) == 0.0:
            return None
        return float(num) / float(den)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _parse_voxel_size_from_log(folder: Path) -> tuple[tuple[float, float, float], str] | None:
    """Search companion micro-CT log files in ``folder`` for voxel spacing (um)."""
    # Bruker / SkyScan *.log
    for log_path in sorted(folder.glob("*.log"), key=_natural_sort_key):
        try:
            text = log_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        match_px = re.search(
            r"Image\s+Pixel\s+Size\s*\(\s*um\s*\)\s*=\s*([0-9.eE+-]+)",
            text,
            flags=re.IGNORECASE,
        )
        if not match_px:
            match_px = re.search(
                r"^\s*Pixel\s+Size\s*=\s*([0-9.eE+-]+)",
                text,
                flags=re.IGNORECASE | re.MULTILINE,
            )
        if match_px:
            px = float(match_px.group(1))
            dz = px
            match_dz = re.search(
                r"Slice\s+Spacing\s*\(\s*um\s*\)\s*=\s*([0-9.eE+-]+)",
                text,
                flags=re.IGNORECASE,
            )
            if match_dz:
                cand_dz = float(match_dz.group(1))
                if math.isfinite(cand_dz) and cand_dz > 0.0:
                    dz = cand_dz
            if math.isfinite(px) and px > 0.0 and math.isfinite(dz) and dz > 0.0:
                return (px, px, dz), f"SkyScan/Bruker log ({log_path.name})"

    # Nikon XTek *.xtekct (values stored in mm unless Unit says otherwise)
    for xtek_path in sorted(folder.glob("*.xtekct"), key=_natural_sort_key):
        try:
            text = xtek_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        mx = re.search(r"^\s*VoxelSizeX\s*=\s*([0-9.eE+-]+)", text, re.IGNORECASE | re.MULTILINE)
        my = re.search(r"^\s*VoxelSizeY\s*=\s*([0-9.eE+-]+)", text, re.IGNORECASE | re.MULTILINE)
        mz = re.search(r"^\s*VoxelSizeZ\s*=\s*([0-9.eE+-]+)", text, re.IGNORECASE | re.MULTILINE)
        if mx and my and mz:
            unit_match = re.search(r"^\s*Unit\s*=\s*(\S+)", text, re.IGNORECASE | re.MULTILINE)
            unit_str = unit_match.group(1).strip().lower() if unit_match else "mm"
            scale_to_um = UNIT_TO_UM.get(unit_str, 1000.0)
            vx = float(mx.group(1)) * scale_to_um
            vy = float(my.group(1)) * scale_to_um
            vz = float(mz.group(1)) * scale_to_um
            if all(math.isfinite(v) and v > 0.0 for v in (vx, vy, vz)):
                return (vx, vy, vz), f"Nikon xtekct ({xtek_path.name})"
    return None


def _parse_voxel_size_from_tiff(path: Path) -> tuple[tuple[float, float, float], str] | None:
    """Extract voxel spacing (um) from TIFF tags, ImageJ metadata, or OME-XML."""
    if tifffile is None or not path.is_file():
        return None
    try:
        with tifffile.TiffFile(str(path)) as tif:
            # 1) OME-XML metadata (explicit PhysicalSizeX/Y/Z and units)
            ome_xml = getattr(tif, "ome_metadata", None)
            if isinstance(ome_xml, str) and ome_xml.strip():
                try:
                    root = ET.fromstring(ome_xml)
                    for elem in root.iter():
                        if elem.tag.endswith("Pixels"):
                            sx = elem.attrib.get("PhysicalSizeX")
                            sy = elem.attrib.get("PhysicalSizeY")
                            sz = elem.attrib.get("PhysicalSizeZ")
                            if sx and sy:
                                ux = elem.attrib.get("PhysicalSizeXUnit", "um").lower()
                                uy = elem.attrib.get("PhysicalSizeYUnit", ux).lower()
                                uz = elem.attrib.get("PhysicalSizeZUnit", ux).lower()
                                dx = float(sx) * UNIT_TO_UM.get(ux, 1.0)
                                dy = float(sy) * UNIT_TO_UM.get(uy, 1.0)
                                dz = float(sz) * UNIT_TO_UM.get(uz, 1.0) if sz else dx
                                if all(math.isfinite(v) and v > 0.0 for v in (dx, dy, dz)):
                                    return (dx, dy, dz), f"OME-XML ({path.name})"
                except (ET.ParseError, ValueError):
                    pass

            if not tif.pages:
                return None
            page = tif.pages[0]
            tags = page.tags

            x_tag = tags.get("XResolution")
            y_tag = tags.get("YResolution")
            unit_tag = tags.get("ResolutionUnit")
            x_res = _rational_to_float(x_tag.value) if x_tag is not None else None
            y_res = _rational_to_float(y_tag.value) if y_tag is not None else None
            res_unit = int(unit_tag.value) if unit_tag is not None else 1

            # 2) ImageJ metadata (carries explicit unit & Z spacing)
            ij_meta = getattr(tif, "imagej_metadata", None)
            if isinstance(ij_meta, dict):
                unit_raw = str(ij_meta.get("unit", "")).strip().lower()
                unit_factor = UNIT_TO_UM.get(unit_raw)
                z_spacing_raw = ij_meta.get("spacing")
                if unit_factor is not None and x_res and y_res and x_res > 0.0 and y_res > 0.0:
                    dx = unit_factor / x_res
                    dy = unit_factor / y_res
                    dz = dx
                    if z_spacing_raw is not None:
                        cand_dz = float(z_spacing_raw) * unit_factor
                        if math.isfinite(cand_dz) and cand_dz > 0.0:
                            dz = cand_dz
                    if all(math.isfinite(v) and v > 0.0 for v in (dx, dy, dz)):
                        return (dx, dy, dz), f"ImageJ TIFF metadata ({path.name})"

            # 3) Standard TIFF ResolutionUnit tags (2 = inch, 3 = cm)
            if res_unit in (2, 3) and x_res and y_res and x_res > 0.0 and y_res > 0.0:
                factor_um = 25400.0 if res_unit == 2 else 10000.0
                dx = factor_um / x_res
                dy = factor_um / y_res
                dz = dx
                if isinstance(ij_meta, dict) and ij_meta.get("spacing") is not None:
                    cand_dz = float(ij_meta["spacing"])
                    if math.isfinite(cand_dz) and cand_dz > 0.0:
                        dz = cand_dz
                if all(math.isfinite(v) and v > 0.0 for v in (dx, dy, dz)):
                    unit_name = "inch" if res_unit == 2 else "cm"
                    return (dx, dy, dz), f"TIFF ResolutionUnit={unit_name} ({path.name})"
    except Exception:
        return None
    return None


def detect_voxel_size_um(input_path: Path) -> tuple[float, float, float] | None:
    """Best-effort auto-detection of micro-CT voxel spacing in micrometres.

    Checks companion scanner log files (Bruker/SkyScan ``.log``, Nikon
    ``.xtekct``) and TIFF tags / ImageJ metadata / OME-XML. Prints the detected
    value and its source when found.

    Args:
        input_path: Path to a TIFF stack directory or multi-page TIFF file.

    Returns:
        ``(dx_um, dy_um, dz_um)`` if detected, or ``None``.
    """
    folder = input_path if input_path.is_dir() else input_path.parent
    result: tuple[tuple[float, float, float], str] | None = None

    # Companion scanner log files typically store exact isotropic or XYZ um.
    if folder.is_dir():
        result = _parse_voxel_size_from_log(folder)

    # Otherwise inspect TIFF tags / ImageJ / OME-XML metadata.
    if result is None:
        if input_path.is_file():
            result = _parse_voxel_size_from_tiff(input_path)
        elif input_path.is_dir():
            candidates = sorted(
                (
                    p
                    for p in input_path.iterdir()
                    if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES
                ),
                key=_natural_sort_key,
            )
            for candidate in candidates[:5]:
                result = _parse_voxel_size_from_tiff(candidate)
                if result is not None:
                    break

    if result is None:
        return None

    spacing_um, source = result
    print(
        f"Auto-detected voxel size: dx={spacing_um[0]:.4f} um, "
        f"dy={spacing_um[1]:.4f} um, dz={spacing_um[2]:.4f} um  [source: {source}]"
    )
    return spacing_um


def estimate_ram_gb(
    shape: tuple[int, int, int],
    dtype: np.dtype[Any] | type[Any],
    downsample: tuple[int, int, int] = (1, 1, 1),
    *,
    warn: bool = True,
) -> dict[str, float]:
    """Estimate raw and peak pipeline RAM usage in GiB.

    Args:
        shape: Raw volume shape ``(nz, ny, nx)``.
        dtype: Native image dtype.
        downsample: Downsampling factors ``(kz, ky, kx)``.
        warn: Emit a warning to stderr when estimated peak RAM is high.

    Returns:
        Dictionary containing ``raw_gb``, ``working_gb``, ``mask_gb``,
        ``peak_pipeline_gb``, and ``available_ram_gb`` (or ``-1.0`` if unknown).
    """
    nz, ny, nx = (int(shape[0]), int(shape[1]), int(shape[2]))
    kz, ky, kx = (
        max(1, int(downsample[0])),
        max(1, int(downsample[1])),
        max(1, int(downsample[2])),
    )
    itemsize = np.dtype(dtype).itemsize
    raw_bytes = nz * ny * nx * itemsize
    nz_out, ny_out, nx_out = max(1, nz // kz), max(1, ny // ky), max(1, nx // kx)
    working_voxels = nz_out * ny_out * nx_out
    working_bytes = working_voxels * itemsize
    mask_bytes = working_voxels  # bool / uint8 (1 byte per voxel)
    # Conservative peak: working volume + bool mask + uint8 padded mask +
    # connected-component labels (uint32 with cc3d vs int64 with skimage).
    label_multiplier = 4.0 if cc3d is not None else 8.0
    peak_bytes = working_bytes + mask_bytes * (3.0 + label_multiplier)

    gib = float(1024**3)
    raw_gb = raw_bytes / gib
    working_gb = working_bytes / gib
    mask_gb = mask_bytes / gib
    peak_gb = peak_bytes / gib
    avail_gb = _available_ram_gb()

    if warn:
        threshold_gb = (0.6 * avail_gb) if avail_gb is not None else 8.0
        if peak_gb > threshold_gb:
            rec_k = max(2, math.ceil((peak_gb / max(threshold_gb, 1.0)) ** (1.0 / 3.0)))
            avail_text = (
                f"{avail_gb:.1f} GiB available" if avail_gb is not None else "unknown RAM"
            )
            print(
                f"WARNING: estimated peak RAM is {peak_gb:.2f} GiB "
                f"(raw={raw_gb:.2f} GiB, working={working_gb:.2f} GiB; {avail_text}). "
                f"Consider passing --downsample {rec_k} or cropping with --roi / --z-range.",
                file=sys.stderr,
            )

    return {
        "raw_gb": raw_gb,
        "working_gb": working_gb,
        "mask_gb": mask_gb,
        "peak_pipeline_gb": peak_gb,
        "available_ram_gb": -1.0 if avail_gb is None else avail_gb,
    }


def check_slice_consistency(volume: np.ndarray) -> dict[str, Any]:
    """Compute per-slice mean/std along Z to flag blank slices or drift.

    Args:
        volume: 3-D volume with Z on axis 0.

    Returns:
        Summary dictionary suitable for provenance JSON.
    """
    nz = int(volume.shape[0])
    means = np.empty(nz, dtype=np.float64)
    stds = np.empty(nz, dtype=np.float64)
    for z in range(nz):
        slc = volume[z]
        means[z] = float(np.mean(slc))
        stds[z] = float(np.std(slc))

    med_mean = float(np.median(means))
    mad_mean = float(np.median(np.abs(means - med_mean)))
    med_std = float(np.median(stds))
    mad_std = float(np.median(np.abs(stds - med_std)))

    # Flag blank/corrupted slices (flat intensity or severe drop when volume has signal).
    blank_indices: list[int] = []
    if med_std > 0.0:
        for z in range(nz):
            if stds[z] <= 1e-12:
                blank_indices.append(z)
    if blank_indices:
        preview = blank_indices[:10]
        print(
            f"WARNING: detected {len(blank_indices)} blank/constant slice(s) along Z "
            f"(indices e.g. {preview}). Verify the input TIFF stack.",
            file=sys.stderr,
        )

    outlier_indices: list[int] = []
    if nz >= 5 and (mad_mean > 0.0 or mad_std > 0.0):
        for z in range(nz):
            mean_zscore = (
                abs(means[z] - med_mean) / (1.4826 * mad_mean) if mad_mean > 0.0 else 0.0
            )
            std_zscore = abs(stds[z] - med_std) / (1.4826 * mad_std) if mad_std > 0.0 else 0.0
            if mean_zscore > 6.0 or std_zscore > 6.0:
                outlier_indices.append(z)
    if outlier_indices:
        preview = outlier_indices[:10]
        print(
            f"WARNING: detected {len(outlier_indices)} intensity outlier/flicker slice(s) "
            f"along Z (indices e.g. {preview}).",
            file=sys.stderr,
        )

    drift_ratio = 0.0
    if nz >= 10:
        edge = max(1, nz // 10)
        start_med = float(np.median(means[:edge]))
        end_med = float(np.median(means[-edge:]))
        denom = max(abs(med_mean), med_std, 1e-12)
        drift_ratio = abs(end_med - start_med) / denom
        if drift_ratio > 0.25:
            print(
                f"WARNING: noticeable axial intensity drift detected along Z "
                f"(start_median={start_med:.2f}, end_median={end_med:.2f}, "
                f"relative_drift={drift_ratio:.2%}).",
                file=sys.stderr,
            )

    return {
        "n_slices": nz,
        "slice_mean_min": float(np.min(means)),
        "slice_mean_max": float(np.max(means)),
        "slice_mean_median": med_mean,
        "slice_std_min": float(np.min(stds)),
        "slice_std_max": float(np.max(stds)),
        "slice_std_median": med_std,
        "blank_slice_count": len(blank_indices),
        "blank_slice_indices_sample": blank_indices[:20],
        "outlier_slice_count": len(outlier_indices),
        "outlier_slice_indices_sample": outlier_indices[:20],
        "axial_drift_ratio": float(drift_ratio),
    }


def _read_tiff_slice_file(path: Path) -> np.ndarray:
    """Read a single 2-D TIFF slice with a clear error for missing codecs."""
    try:
        return np.asarray(tifffile.imread(str(path)))
    except ValueError as exc:
        msg = str(exc)
        if "imagecodecs" in msg.lower() or "compression" in msg.lower():
            raise ReconstructionError(
                f"Cannot decode compressed TIFF {path.name}: {msg}. "
                "Install 'imagecodecs' (pip install imagecodecs)."
            ) from exc
        raise ReconstructionError(f"Cannot decode TIFF slice {path.name}: {msg}") from exc
    except Exception as exc:
        raise ReconstructionError(f"Cannot read TIFF slice {path.name}: {exc}") from exc


def _extract_2d_slice(arr: np.ndarray, *, warn_rgb: bool = False) -> np.ndarray:
    """Normalise a loaded TIFF slice to 2-D, extracting channel 0 for RGB(A)."""
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[-1] in (3, 4):
        if warn_rgb:
            print(
                "NOTE: multi-channel RGB/RGBA TIFF slice detected; extracting channel 0.",
                file=sys.stderr,
            )
        return arr[..., 0]
    if arr.ndim == 3 and arr.shape[0] in (3, 4):
        if warn_rgb:
            print(
                "NOTE: planar RGB/RGBA TIFF slice detected; extracting channel 0.",
                file=sys.stderr,
            )
        return arr[0, ...]
    raise ReconstructionError(f"Unsupported TIFF slice shape: {arr.shape}.")


def _normalise_native_dtype(dtype: np.dtype[Any]) -> np.dtype[Any]:
    """Keep supported native dtypes (uint8, uint16, int16, float32)."""
    if dtype in (np.uint8, np.uint16, np.int16, np.float32):
        return dtype
    if dtype == np.bool_:
        return np.dtype(np.uint8)
    print(
        f"WARNING: TIFF dtype {dtype} is outside (uint8, uint16, int16, float32); "
        "casting to float32.",
        file=sys.stderr,
    )
    return np.dtype(np.float32)


def _cast_averaged_slice(acc: np.ndarray, target_dtype: np.dtype[Any]) -> np.ndarray:
    """Cast a float64 averaged 2-D slice back to ``target_dtype`` safely."""
    if np.issubdtype(target_dtype, np.integer):
        info = np.iinfo(target_dtype)
        return np.clip(np.rint(acc), info.min, info.max).astype(target_dtype)
    return acc.astype(target_dtype)


def _validate_and_trim_roi(
    raw_shape: tuple[int, int, int],
    roi_bounds: tuple[int, int, int, int, int, int] | None,
    downsample: tuple[int, int, int],
) -> tuple[tuple[int, int, int, int, int, int], tuple[int, int, int]]:
    """Validate ROI bounds and trim trailing remainder pixels for exact downsampling."""
    raw_nz, raw_ny, raw_nx = raw_shape
    if roi_bounds is None:
        z0, z1, y0, y1, x0, x1 = 0, raw_nz, 0, raw_ny, 0, raw_nx
    else:
        z0, z1, y0, y1, x0, x1 = (int(v) for v in roi_bounds)
        _require(
            0 <= z0 < z1 <= raw_nz,
            f"Invalid Z ROI [{z0}, {z1}) for volume depth {raw_nz}.",
        )
        _require(
            0 <= y0 < y1 <= raw_ny,
            f"Invalid Y ROI [{y0}, {y1}) for volume height {raw_ny}.",
        )
        _require(
            0 <= x0 < x1 <= raw_nx,
            f"Invalid X ROI [{x0}, {x1}) for volume width {raw_nx}.",
        )

    kz, ky, kx = downsample
    nz_out = (z1 - z0) // kz
    ny_out = (y1 - y0) // ky
    nx_out = (x1 - x0) // kx
    _require(
        nz_out >= 2 and ny_out >= 2 and nx_out >= 2,
        f"ROI/downsample leaves too few voxels: ({nz_out}, {ny_out}, {nx_out}).",
    )

    z1_trim = z0 + nz_out * kz
    y1_trim = y0 + ny_out * ky
    x1_trim = x0 + nx_out * kx
    if (z1_trim != z1) or (y1_trim != y1) or (x1_trim != x1):
        print(
            f"NOTE: trimmed remainder voxels for exact block-averaging: "
            f"({z1 - z0}, {y1 - y0}, {x1 - x0}) -> "
            f"({z1_trim - z0}, {y1_trim - y0}, {x1_trim - x0}).",
            file=sys.stderr,
        )
    return (z0, z1_trim, y0, y1_trim, x0, x1_trim), (nz_out, ny_out, nx_out)


def _inspect_tiff_slice_header(path: Path) -> tuple[tuple[int, int], np.dtype[Any], bool] | None:
    """Read 2-D shape, dtype, and RGB flag from a TIFF file without decoding pixels."""
    try:
        with tifffile.TiffFile(str(path)) as tif:
            if not tif.pages:
                return None
            page = tif.pages[0]
            shape = page.shape
            dtype = np.dtype(page.dtype)
            if len(shape) == 2:
                return (int(shape[0]), int(shape[1])), dtype, False
            if len(shape) == 3 and shape[-1] in (3, 4):
                return (int(shape[0]), int(shape[1])), dtype, True
            if len(shape) == 3 and shape[0] in (3, 4):
                return (int(shape[1]), int(shape[2])), dtype, True
            return None
    except Exception:
        return None


def load_tiff_stack(
    input_path: Path,
    *,
    voxel_size_um: tuple[float, float, float],
    downsample: tuple[int, int, int] = (1, 1, 1),
    roi_bounds: tuple[int, int, int, int, int, int] | None = None,
    pattern: str = "*.tif*",
    reverse_z: bool = False,
    quiet: bool = False,
) -> tuple[np.ndarray, VolumeGeometry, dict[str, Any]]:
    """Load a micro-CT TIFF stack (directory or multi-page file) with streaming downsampling.

    The returned volume has axis order ``(z, y, x)`` and retains its native
    dtype (``uint8``, ``uint16``, ``int16``, or ``float32``). When downsampling
    is enabled, slices are block-averaged on the fly while reading so that the
    full raw volume is never allocated in RAM.

    Coordinate convention (right-handed, positive determinant, mm):
        * ``X = dx_mm * ix``
        * ``Y = (H_out - 1) * dy_mm - dy_mm * iy``
        * ``Z = dz_mm * iz``

        Translation is ``[0, (H_out - 1) * dy_mm, 0]`` so every voxel centre
        lies cleanly in ``[0, X] x [0, Y] x [0, Z]``.

    Args:
        input_path: Directory of 2-D ``.tif``/``.tiff`` slices or a single
            multi-page 3-D ``.tif``/``.tiff`` file.
        voxel_size_um: Raw (un-downsampled) voxel size ``(dx, dy, dz)`` in um.
        downsample: Integer block-averaging factors ``(kz, ky, kx)``.
        roi_bounds: Optional half-open crop ``(z0, z1, y0, y1, x0, x1)``.
        pattern: Glob pattern when ``input_path`` is a directory.
        reverse_z: Reverse slice order along Z after selection.
        quiet: Suppress progress messages.

    Returns:
        ``(volume, geometry, header_info)``.

    Raises:
        ReconstructionError: If ``tifffile`` is missing, input files are
            invalid/ambiguous, or voxel spacing is invalid.
    """
    _require(
        tifffile is not None,
        "tifffile is required to load TIFF micro-CT inputs (pip install tifffile).",
    )
    dx_um, dy_um, dz_um = voxel_size_um
    _require(
        all(math.isfinite(v) and v > 0.0 for v in (dx_um, dy_um, dz_um)),
        f"Invalid voxel_size_um: {voxel_size_um!r}.",
    )
    kz, ky, kx = (int(downsample[0]), int(downsample[1]), int(downsample[2]))
    _require(kz >= 1 and ky >= 1 and kx >= 1, f"Invalid downsample factors: {downsample!r}.")

    ignored_files: list[str] = []
    source_kind: str
    is_rgb_detected = False

    if input_path.is_dir():
        source_kind = "tiff_directory"
        candidates = sorted(
            (
                p
                for p in input_path.glob(pattern)
                if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES
            ),
            key=_natural_sort_key,
        )
        _require(
            len(candidates) >= 2,
            f"Found fewer than 2 TIFF files matching {pattern!r} in {input_path}.",
        )

        # Inspect headers only (fast even for 2000+ slices) to identify stack shape/dtype.
        meta_list: list[tuple[Path, tuple[int, int], np.dtype[Any], bool]] = []
        for cand in candidates:
            info = _inspect_tiff_slice_header(cand)
            if info is None:
                ignored_files.append(cand.name)
                continue
            shape_2d, dtype, rgb_flag = info
            meta_list.append((cand, shape_2d, dtype, rgb_flag))

        _require(
            len(meta_list) >= 2,
            f"Fewer than 2 readable 2-D TIFF slices found in {input_path}.",
        )

        sig_counts = Counter((shape_2d, str(dtype)) for _, shape_2d, dtype, _ in meta_list)
        top_two = sig_counts.most_common(2)
        if len(top_two) == 2 and top_two[0][1] == top_two[1][1]:
            raise ReconstructionError(
                f"Ambiguous TIFF directory {input_path}: tied slice signatures {top_two}. "
                "Use --pattern to select a single consistent slice series."
            )
        target_sig = top_two[0][0]
        target_hw, _ = target_sig
        selected: list[Path] = []
        raw_dtype = np.dtype(np.uint16)
        for cand, shape_2d, dtype, rgb_flag in meta_list:
            if (shape_2d, str(dtype)) == target_sig:
                selected.append(cand)
                raw_dtype = dtype
                if rgb_flag:
                    is_rgb_detected = True
            else:
                ignored_files.append(cand.name)

        if ignored_files:
            preview = ignored_files[:8]
            print(
                f"WARNING: ignored {len(ignored_files)} mismatched/auxiliary/unreadable "
                f"file(s) (e.g. {preview}).",
                file=sys.stderr,
            )

        raw_shape = (len(selected), int(target_hw[0]), int(target_hw[1]))
        _require(raw_shape[0] >= 2, "Need at least 2 matching slices for 3-D reconstruction.")
        work_dtype = _normalise_native_dtype(raw_dtype)

        (z0, z1, y0, y1, x0, x1), (nz_out, ny_out, nx_out) = _validate_and_trim_roi(
            raw_shape, roi_bounds, (kz, ky, kx)
        )
        ram_est = estimate_ram_gb(
            (z1 - z0, y1 - y0, x1 - x0), work_dtype, (kz, ky, kx), warn=True
        )
        selected_roi = selected[z0:z1]
        if reverse_z:
            selected_roi = list(reversed(selected_roi))

        volume = np.empty((nz_out, ny_out, nx_out), dtype=work_dtype)
        block_size = float(kz * ky * kx)
        warned_rgb = False
        for oz in range(nz_out):
            _progress(oz + 1, nz_out, "load TIFF stack", quiet=quiet)
            if kz == 1 and ky == 1 and kx == 1:
                raw_slc = _extract_2d_slice(
                    _read_tiff_slice_file(selected_roi[oz]),
                    warn_rgb=not warned_rgb,
                )
                warned_rgb = warned_rgb or is_rgb_detected
                volume[oz] = raw_slc[y0:y1, x0:x1].astype(work_dtype, copy=False)
            else:
                acc = np.zeros((ny_out, nx_out), dtype=np.float64)
                base = oz * kz
                for dz_i in range(kz):
                    raw_slc = _extract_2d_slice(
                        _read_tiff_slice_file(selected_roi[base + dz_i]),
                        warn_rgb=not warned_rgb,
                    )
                    warned_rgb = warned_rgb or is_rgb_detected
                    crop = raw_slc[y0:y1, x0:x1]
                    acc += crop.reshape(ny_out, ky, nx_out, kx).sum(
                        axis=(1, 3), dtype=np.float64
                    )
                acc /= block_size
                volume[oz] = _cast_averaged_slice(acc, work_dtype)
        n_raw_files = len(candidates)
        n_used_files = len(selected_roi)
    else:
        _require(input_path.is_file(), f"Input TIFF file not found: {input_path}")
        source_kind = "tiff_multipage"
        try:
            with tifffile.TiffFile(str(input_path)) as tif:
                _require(bool(tif.series), f"No image series found in {input_path}.")
                series = tif.series[0]
                s_shape = series.shape
                if len(s_shape) == 3:
                    raw_nz, raw_ny, raw_nx = (int(s_shape[0]), int(s_shape[1]), int(s_shape[2]))
                elif len(s_shape) == 4 and s_shape[-1] in (3, 4):
                    raw_nz, raw_ny, raw_nx = (int(s_shape[0]), int(s_shape[1]), int(s_shape[2]))
                    is_rgb_detected = True
                else:
                    raise ReconstructionError(
                        f"Expected a 3-D multi-page TIFF stack, got shape {s_shape}."
                    )
                _require(
                    raw_nz >= 2,
                    f"Single 2-D TIFF slice cannot be reconstructed in 3-D (shape {s_shape}).",
                )
                raw_shape = (raw_nz, raw_ny, raw_nx)
                raw_dtype = np.dtype(series.dtype)
                work_dtype = _normalise_native_dtype(raw_dtype)

                (z0, z1, y0, y1, x0, x1), (nz_out, ny_out, nx_out) = _validate_and_trim_roi(
                    raw_shape, roi_bounds, (kz, ky, kx)
                )
                ram_est = estimate_ram_gb(
                    (z1 - z0, y1 - y0, x1 - x0), work_dtype, (kz, ky, kx), warn=True
                )

                z_indices = list(range(z0, z1))
                if reverse_z:
                    z_indices.reverse()

                volume = np.empty((nz_out, ny_out, nx_out), dtype=work_dtype)
                block_size = float(kz * ky * kx)
                can_stream_pages = len(tif.pages) == raw_nz
                warned_rgb = False
                raw_array = None if can_stream_pages else tif.asarray()

                for oz in range(nz_out):
                    _progress(oz + 1, nz_out, "load multi-page TIFF", quiet=quiet)
                    if kz == 1 and ky == 1 and kx == 1:
                        src_z = z_indices[oz]
                        if can_stream_pages:
                            page_data = tif.pages[src_z].asarray()
                        else:
                            assert raw_array is not None
                            page_data = raw_array[src_z]
                        raw_slc = _extract_2d_slice(page_data, warn_rgb=not warned_rgb)
                        warned_rgb = warned_rgb or is_rgb_detected
                        volume[oz] = raw_slc[y0:y1, x0:x1].astype(work_dtype, copy=False)
                    else:
                        acc = np.zeros((ny_out, nx_out), dtype=np.float64)
                        base = oz * kz
                        for dz_i in range(kz):
                            src_z = z_indices[base + dz_i]
                            if can_stream_pages:
                                page_data = tif.pages[src_z].asarray()
                            else:
                                assert raw_array is not None
                                page_data = raw_array[src_z]
                            raw_slc = _extract_2d_slice(page_data, warn_rgb=not warned_rgb)
                            warned_rgb = warned_rgb or is_rgb_detected
                            crop = raw_slc[y0:y1, x0:x1]
                            acc += crop.reshape(ny_out, ky, nx_out, kx).sum(
                                axis=(1, 3), dtype=np.float64
                            )
                        acc /= block_size
                        volume[oz] = _cast_averaged_slice(acc, work_dtype)
        except ReconstructionError:
            raise
        except Exception as exc:
            raise ReconstructionError(f"Cannot read TIFF file {input_path}: {exc}") from exc
        n_raw_files = 1
        n_used_files = 1

    # Physical spacing in millimetres after downsampling.
    dx_mm = dx_um * 1e-3 * kx
    dy_mm = dy_um * 1e-3 * ky
    dz_mm = dz_um * 1e-3 * kz

    # Right-handed mapping (z, y, x) -> (X, Y, Z) in positive octant with det > 0:
    #   X = +dx_mm * ix
    #   Y = (H_out - 1) * dy_mm - dy_mm * iy
    #   Z = +dz_mm * iz
    affine = np.array(
        [
            [0.0, 0.0, dx_mm, 0.0],
            [0.0, -dy_mm, 0.0, (ny_out - 1) * dy_mm],
            [dz_mm, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    det = float(np.linalg.det(affine[:3, :3]))
    _require(det > 0.0, f"Constructed TIFF affine must have positive determinant, got {det}.")
    spacing_zyx_mm = np.array([dz_mm, dy_mm, dx_mm], dtype=np.float64)
    header_spacing_zyx_mm = np.array([dz_um * 1e-3, dy_um * 1e-3, dx_um * 1e-3], dtype=np.float64)

    geometry = VolumeGeometry(
        affine=affine,
        spacing_mm=spacing_zyx_mm,
        shape=(nz_out, ny_out, nx_out),
        space="Micro-CT right-handed positive octant (mm)",
        header_spacing_mm=header_spacing_zyx_mm,
    )
    header_info: dict[str, Any] = {
        "source_kind": source_kind,
        "axis_order": "z,y,x",
        "raw_shape_zyx": [int(v) for v in raw_shape],
        "shape_zyx": [nz_out, ny_out, nx_out],
        "roi_bounds_zyx": [int(z0), int(z1), int(y0), int(y1), int(x0), int(x1)],
        "downsample_factors_zyx": [kz, ky, kx],
        "reverse_z": bool(reverse_z),
        "raw_voxel_size_um": [float(dx_um), float(dy_um), float(dz_um)],
        "voxel_spacing_mm": [float(dz_mm), float(dy_mm), float(dx_mm)],
        "voxel_spacing_xyz_mm": [float(dx_mm), float(dy_mm), float(dz_mm)],
        "affine_voxel_to_mm": [[float(v) for v in row] for row in affine],
        "affine_determinant": det,
        "dtype_native": str(raw_dtype),
        "dtype_loaded": str(volume.dtype),
        "rgb_channel_0_extracted": bool(is_rgb_detected),
        "files_found": int(n_raw_files),
        "files_used": int(n_used_files),
        "files_ignored": len(ignored_files),
        "ignored_files_sample": ignored_files[:20],
        "ram_estimate_gb": ram_est,
        "volume_min": float(np.min(volume)),
        "volume_max": float(np.max(volume)),
    }
    return volume, geometry, header_info


# --- 1c. Micro-CT preprocessing & QC previews --------------------------------


def _ring_artifact_removal_2d(slice_2d: np.ndarray, filter_width: float) -> np.ndarray:
    """Suppress concentric ring artifacts in a single 2-D slice via polar filtering."""
    h, w = slice_2d.shape
    cy = 0.5 * (h - 1)
    cx = 0.5 * (w - 1)
    r_max = math.hypot(cy, cx)
    n_r = max(8, math.ceil(r_max) + 1)
    n_theta = max(360, round(2.0 * math.pi * r_max))

    radii = np.linspace(0.0, r_max, n_r, dtype=np.float64)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    rr = radii[:, None]
    tt = thetas[None, :]
    py = cy + rr * np.sin(tt)
    px = cx + rr * np.cos(tt)

    src = slice_2d.astype(np.float32, copy=False)
    polar = ndi.map_coordinates(src, [py, px], order=1, mode="nearest")
    radial_profile = np.median(polar, axis=1)
    sigma = max(1.0, float(filter_width))
    smooth_profile = ndi.gaussian_filter1d(radial_profile, sigma=sigma, mode="nearest")
    ring_component = radial_profile - smooth_profile

    yy, xx = np.indices((h, w), dtype=np.float64)
    r_grid = np.hypot(yy - cy, xx - cx)
    correction = np.interp(r_grid, radii, ring_component)
    return np.asarray(src - correction.astype(np.float32), dtype=np.float32)


def preprocess_microct(
    volume: np.ndarray,
    *,
    median_size: int = 0,
    gaussian_sigma: float = 0.0,
    ring_removal: float = 0.0,
    quiet: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply optional light denoising and ring artifact suppression.

    Never modifies the input array in place.

    Args:
        volume: 3-D micro-CT volume ``(z, y, x)``.
        median_size: 3-D median kernel width (0 or 1 disables).
        gaussian_sigma: 3-D Gaussian sigma in voxels (0.0 disables).
        ring_removal: Polar radial smoothing sigma for ring suppression (0.0 disables).
        quiet: Suppress progress output.

    Returns:
        ``(processed_volume, report)``.
    """
    report: dict[str, Any] = {
        "median_size": int(median_size),
        "gaussian_sigma": float(gaussian_sigma),
        "ring_removal_sigma": float(ring_removal),
        "applied": False,
    }
    work = volume
    orig_dtype = volume.dtype

    if ring_removal > 0.0:
        out = np.empty_like(work, dtype=orig_dtype)
        nz = int(work.shape[0])
        for z in range(nz):
            _progress(z + 1, nz, "ring removal", quiet=quiet)
            corrected = _ring_artifact_removal_2d(work[z], float(ring_removal))
            out[z] = _cast_averaged_slice(corrected.astype(np.float64), orig_dtype)
        work = out
        report["applied"] = True

    if median_size and int(median_size) > 1:
        k = int(median_size)
        if not quiet:
            print(f"  [denoise] applying 3-D median filter (size={k})...", file=sys.stderr)
        work = ndi.median_filter(work, size=k)
        report["applied"] = True

    if gaussian_sigma and float(gaussian_sigma) > 0.0:
        sigma = float(gaussian_sigma)
        if not quiet:
            print(f"  [denoise] applying 3-D Gaussian filter (sigma={sigma})...", file=sys.stderr)
        work = ndi.gaussian_filter(work.astype(np.float32), sigma=sigma)
        report["applied"] = True

    report["output_dtype"] = str(work.dtype)
    return work, report


def _circular_fov_mask_2d(height: int, width: int, margin_px: int) -> np.ndarray:
    """Create a 2-D circular FOV mask inscribed with ``margin_px`` margin."""
    cy = 0.5 * (height - 1)
    cx = 0.5 * (width - 1)
    radius = max(1.0, 0.5 * min(height, width) - float(margin_px))
    yy, xx = np.ogrid[:height, :width]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius**2)


def _subsample_for_otsu(
    data: np.ndarray,
    fov_2d: np.ndarray | None,
    *,
    min_unique: int = 2,
) -> np.ndarray:
    """Return a fast strided subsample excluding outside-FOV background padding."""
    total = int(data.size)
    stride = max(1, round((total / float(OTSU_MAX_SAMPLES)) ** (1.0 / 3.0)))
    sub = data[::stride, ::stride, ::stride]
    if fov_2d is not None:
        fov_sub = fov_2d[::stride, ::stride]
        samples = sub[:, fov_sub].ravel()
    else:
        samples = sub.ravel()

    _require(samples.size > 0, "No voxels available inside FOV for automatic thresholding.")

    # Exclude exact constant border padding ONLY when it leaves enough distinct
    # intensities for Otsu / Multi-Otsu (keeps bimodal 0/bone synthetic scans working).
    if fov_2d is None:
        border_val = np.min(samples)
        trimmed = samples[samples > border_val]
        if trimmed.size > max(16, samples.size // 20):
            unique_check = np.unique(trimmed[: min(trimmed.size, 50_000)])
            # Only drop constant padding if it represents a noticeable chunk (>1%).
            if (
                unique_check.size >= min_unique
                and (samples.size - trimmed.size) > max(1, samples.size // 100)
            ):
                return np.asarray(trimmed)
    return samples


def build_microct_mask(
    data: np.ndarray,
    *,
    threshold_min: float | None = None,
    threshold_max: float | None = None,
    use_otsu: bool = False,
    use_multi_otsu: bool = False,
    multi_otsu_class: int = 2,
    adaptive_block_size: int = 0,
    adaptive_offset: float = 0.0,
    fov_margin_px: int | None = None,
    opening_iters: int = 0,
    closing_iters: int = 0,
    force_mask: bool = False,
    label_id: int | None = None,
    quiet: bool = False,
) -> tuple[np.ndarray, SegmentationSummary]:
    """Segment bone from a micro-CT volume without HU assumptions.

    Supports manual bounds, global Otsu, 3-class Multi-Otsu (air / marrow / bone),
    and slice-wise local adaptive thresholding for beam-hardening artifacts.

    Args:
        data: 3-D volume ``(z, y, x)`` with native dtype.
        threshold_min: Lower intensity bound (inclusive).
        threshold_max: Optional upper intensity bound (inclusive).
        use_otsu: Compute threshold with Otsu on a strided in-FOV subsample.
        use_multi_otsu: Compute 3-class Multi-Otsu and threshold high bone class.
        multi_otsu_class: Class threshold selector (default 2 = bone above upper threshold).
        adaptive_block_size: Odd kernel size >= 3 for local adaptive thresholding (0 disables).
        adaptive_offset: Offset added to local mean threshold.
        fov_margin_px: If >= 0, restrict segmentation to inscribed circular FOV minus margin.
        opening_iters: Binary opening iterations (0 disables).
        closing_iters: Binary closing iterations (0 disables).
        force_mask: Treat the volume directly as a binary/label mask.
        label_id: Optional label id to select from an integer label volume.
        quiet: Suppress progress output.

    Returns:
        ``(mask, summary)``.
    """
    summary = SegmentationSummary(
        mode="unknown",
        label_id=label_id,
        hu_min=threshold_min,
        hu_max=threshold_max,
        fov_margin_px=fov_margin_px,
        opening_iters=int(opening_iters),
        closing_iters=int(closing_iters),
        adaptive_block_size=int(adaptive_block_size),
    )

    fov_2d: np.ndarray | None = None
    if fov_margin_px is not None:
        _require(fov_margin_px >= 0, "--fov-margin-px must be >= 0.")
        fov_2d = _circular_fov_mask_2d(int(data.shape[1]), int(data.shape[2]), int(fov_margin_px))

    binary_like = is_binary_like(data)
    if force_mask or label_id is not None or (
        binary_like and threshold_min is None and not use_otsu and not use_multi_otsu
        and adaptive_block_size <= 0
    ):
        if label_id is not None:
            mask = np.isclose(data, float(label_id))
            summary.mode = "label mask"
        elif binary_like:
            mask = data > 0.5
            summary.mode = "binary mask"
        else:
            mask = data > 0
            summary.mode = "multi-label mask (merged)"
    elif adaptive_block_size > 0:
        block = int(adaptive_block_size)
        if block < 3:
            raise ReconstructionError("--adaptive-block-size must be >= 3.")
        if block % 2 == 0:
            block += 1
        summary.adaptive_block_size = block
        mask = np.zeros(data.shape, dtype=bool)
        floor = float(threshold_min) if threshold_min is not None else -np.inf
        ceil = float(threshold_max) if threshold_max is not None else np.inf
        nz = int(data.shape[0])
        for z in range(nz):
            _progress(z + 1, nz, "adaptive threshold", quiet=quiet)
            slc = data[z].astype(np.float32, copy=False)
            local_mean = ndi.uniform_filter(slc, size=block, mode="nearest")
            slc_mask = (
                (slc > (local_mean + float(adaptive_offset)))
                & (slc >= floor)
                & (slc <= ceil)
            )
            if fov_2d is not None:
                slc_mask &= fov_2d
            mask[z] = slc_mask
        summary.mode = "micro-CT adaptive threshold"
        summary.threshold_source = f"adaptive(block={block}, offset={adaptive_offset:g})"
    else:
        if use_multi_otsu:
            from skimage.filters import threshold_multiotsu

            samples = _subsample_for_otsu(data, fov_2d, min_unique=3)
            try:
                thresholds = threshold_multiotsu(samples, classes=3)
            except Exception as exc:
                raise ReconstructionError(f"Multi-Otsu thresholding failed: {exc}") from exc
            idx = max(0, min(len(thresholds) - 1, int(multi_otsu_class) - 1))
            threshold_min = float(thresholds[idx])
            summary.threshold_source = (
                f"multi-otsu(classes=3, t={[round(float(t), 2) for t in thresholds]})"
            )
            summary.mode = "micro-CT Multi-Otsu threshold"
        elif use_otsu:
            from skimage.filters import threshold_otsu

            samples = _subsample_for_otsu(data, fov_2d, min_unique=2)
            try:
                threshold_min = float(threshold_otsu(samples))
            except Exception as exc:
                raise ReconstructionError(f"Otsu thresholding failed: {exc}") from exc
            summary.threshold_source = "otsu (in-FOV subsample)"
            summary.mode = "micro-CT Otsu threshold"
        else:
            if threshold_min is None:
                raise ReconstructionError(
                    "Micro-CT input requires a threshold: pass --threshold-min / --hu-min, "
                    "--otsu, --multi-otsu, or --adaptive-block-size."
                )
            summary.threshold_source = "user"
            summary.mode = "micro-CT intensity threshold"

        lower = float(threshold_min)
        upper = np.inf if threshold_max is None else float(threshold_max)
        _require(lower < upper, f"Invalid threshold range: [{lower}, {upper}].")
        summary.hu_min = lower
        summary.hu_max = None if not math.isfinite(upper) else upper

        # Multi-Otsu thresholds follow skimage's np.digitize convention:
        # class k spans (t_{k-1}, t_k], so use strict '>' to keep marrow out of bone.
        lower_mask = (data > lower) if use_multi_otsu else (data >= lower)
        mask = lower_mask & (data <= upper)
        if fov_2d is not None:
            mask &= fov_2d[None, :, :]

    if opening_iters > 0:
        if not quiet:
            print(f"  [morphology] binary opening ({opening_iters} iter)...", file=sys.stderr)
        mask = ndi.binary_opening(mask, iterations=int(opening_iters))
    if closing_iters > 0:
        if not quiet:
            print(f"  [morphology] binary closing ({closing_iters} iter)...", file=sys.stderr)
        mask = ndi.binary_closing(mask, iterations=int(closing_iters))

    _require(bool(mask.any()), "Segmentation produced an empty mask; nothing to reconstruct.")
    summary.voxels_raw = int(np.count_nonzero(mask))
    return mask, summary


def export_qc_previews(volume: np.ndarray, mask: np.ndarray, qc_dir: Path) -> list[Path]:
    """Export orthogonal QC PNG previews with red segmentation contours.

    Saves axial slices at 25%, 50%, 75% along Z plus mid-plane XZ and YZ views.

    Args:
        volume: 3-D intensity volume ``(z, y, x)``.
        mask: Boolean mask of the same shape.
        qc_dir: Output directory for preview PNG images.

    Returns:
        List of generated PNG file paths.

    Raises:
        ReconstructionError: If ``matplotlib`` is not installed.
    """
    _require(
        matplotlib is not None,
        "matplotlib is required for --qc-dir previews (pip install matplotlib).",
    )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    qc_dir.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = (int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2]))

    # Compute display window from a fast subsample (never modifies source data).
    stride = max(1, round((volume.size / 250_000.0) ** (1.0 / 3.0)))
    sample = volume[::stride, ::stride, ::stride].astype(np.float32, copy=False)
    vmin = float(np.percentile(sample, 1.0))
    vmax = float(np.percentile(sample, 99.0))
    if vmax <= vmin:
        vmin, vmax = float(np.min(sample)), float(np.max(sample))
        if vmax <= vmin:
            vmax = vmin + 1.0

    views: list[tuple[str, np.ndarray, np.ndarray, str]] = [
        ("qc_z_25.png", volume[nz // 4], mask[nz // 4], f"Axial Z={nz // 4}/{nz - 1} (25%)"),
        ("qc_z_50.png", volume[nz // 2], mask[nz // 2], f"Axial Z={nz // 2}/{nz - 1} (50%)"),
        (
            "qc_z_75.png",
            volume[(3 * nz) // 4],
            mask[(3 * nz) // 4],
            f"Axial Z={(3 * nz) // 4}/{nz - 1} (75%)",
        ),
        (
            "qc_xz_mid.png",
            volume[:, ny // 2, :],
            mask[:, ny // 2, :],
            f"Coronal XZ (Y={ny // 2}/{ny - 1})",
        ),
        (
            "qc_yz_mid.png",
            volume[:, :, nx // 2],
            mask[:, :, nx // 2],
            f"Sagittal YZ (X={nx // 2}/{nx - 1})",
        ),
    ]

    written: list[Path] = []
    for filename, img_slc, msk_slc, title in views:
        fig = Figure(figsize=(6.0, 6.0), dpi=120)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.imshow(img_slc, cmap="gray", vmin=vmin, vmax=vmax, origin="lower")
        if bool(msk_slc.any()) and not bool(msk_slc.all()):
            ax.contour(msk_slc.astype(np.float32), levels=[0.5], colors=["red"], linewidths=0.8)
        ax.set_title(title)
        ax.axis("off")
        fig.tight_layout(pad=0.3)
        out_path = qc_dir / filename
        fig.savefig(str(out_path), bbox_inches="tight")
        written.append(out_path)
    return written


# --- 2. NIfTI segmentation ---------------------------------------------------


def is_binary_like(data: np.ndarray) -> bool:
    """Return True if every finite value is exactly 0 or 1."""
    return int(np.count_nonzero((data != 0.0) & (data != 1.0))) == 0


def build_bone_mask(
    data: np.ndarray,
    *,
    force_mask: bool,
    force_threshold: bool,
    label_id: int | None,
    hu_min: float | None,
    hu_max: float | None,
    use_otsu: bool,
) -> tuple[np.ndarray, SegmentationSummary]:
    """Create a boolean bone mask from a binary mask, a label volume or CT data.

    Args:
        data: The 3-D volume (index order ``i, j, k``).
        force_mask: Interpret the volume as a binary/label mask regardless of dtype.
        force_threshold: Interpret the volume as HU data even if it is 0/1 valued.
        label_id: Keep only this integer label (label masks only).
        hu_min: Lower HU bound (inclusive) used when thresholding.
        hu_max: Optional upper HU bound (inclusive).
        use_otsu: Derive ``hu_min`` with Otsu's method on the foreground values.

    Returns:
        ``(mask, summary)`` with ``mask`` a boolean array of the input shape.

    Raises:
        ReconstructionError: If the configuration cannot yield a meaningful mask.
    """
    summary = SegmentationSummary(mode="unknown", label_id=label_id, hu_min=hu_min, hu_max=hu_max)

    binary_like = is_binary_like(data)
    treat_as_mask = not force_threshold and (force_mask or binary_like or label_id is not None)
    if treat_as_mask:
        if label_id is not None:
            integral = np.all(np.isclose(data, np.round(data)))
            _require(bool(integral), "--label-id requires an integer label volume.")
            mask = np.isclose(data, float(label_id))
            summary.mode = "label mask"
        elif binary_like:
            mask = data > 0.5
            summary.mode = "binary mask"
        else:
            unique_labels = np.unique(data)
            print(
                "WARNING: the volume looks like a multi-label mask "
                f"({len(unique_labels)} labels). All non-zero labels are merged; use "
                "--label-id to select a single structure.",
                file=sys.stderr,
            )
            mask = data > 0.0
            summary.mode = "multi-label mask (merged)"

        # Guard against a CT volume that happens to be integer-valued 0/1 after
        # windowing: the user can force thresholding with --force-threshold.
        if binary_like and not force_mask and label_id is None:
            print(
                "NOTE: the volume contains only 0/1 values and is treated as a mask. "
                "Pass --force-threshold to threshold it as HU data instead.",
                file=sys.stderr,
            )
        if use_otsu:
            print(
                "NOTE: --otsu is ignored because the input is used as a mask.",
                file=sys.stderr,
            )
    else:
        if use_otsu:
            foreground = data[data > -1000.0]
            _require(foreground.size > 0, "Otsu thresholding failed: no plausible tissue voxels.")
            try:
                from skimage.filters import threshold_otsu

                hu_min = float(threshold_otsu(foreground))
            except Exception as exc:
                raise ReconstructionError(f"Otsu thresholding failed: {exc}") from exc
            summary.threshold_source = "otsu"
        if hu_min is None:
            raise ReconstructionError(
                "The input does not look like a binary mask; provide --hu-min "
                "(e.g. 200 for bone) or request --otsu."
            )
        summary.hu_min = float(hu_min)
        lower = float(hu_min)
        upper = np.inf if hu_max is None else float(hu_max)
        _require(lower < upper, f"Invalid HU range: [{hu_min}, {hu_max}].")
        mask = (data >= lower) & (data <= upper)
        summary.mode = "HU threshold"
        if summary.threshold_source is None:
            summary.threshold_source = "user"

    _require(bool(mask.any()), "Segmentation produced an empty mask; nothing to reconstruct.")
    summary.voxels_raw = int(np.count_nonzero(mask))
    return mask, summary


def _label_components(mask: np.ndarray) -> tuple[np.ndarray, int, str]:
    """Label 26-connected components using ``cc3d`` when installed."""
    if cc3d is not None:
        labels, n_components = cc3d.connected_components(
            mask.astype(np.uint8, copy=False), connectivity=26, return_N=True
        )
        return labels, int(n_components), "cc3d"
    labels, n_components = measure.label(mask, connectivity=3, return_num=True)
    return labels, int(n_components), "skimage"


def remove_small_components(
    mask: np.ndarray,
    *,
    min_size_voxels: int,
    keep_largest: int | None = None,
    keep_smallest: int | None = None,
    component_ids: Sequence[int] | None = None,
    summary: SegmentationSummary | None = None,
) -> tuple[np.ndarray, SegmentationSummary]:
    """Drop small disconnected components and optionally select specific ranks.

    Uses ``cc3d.connected_components(..., connectivity=26)`` when installed to
    avoid ``skimage.measure.label``'s large ``int64`` label array; falls back
    cleanly to ``skimage.measure.label``.

    Surviving components (those with ``>= min_size_voxels``) are ranked ``1..N``
    in descending order of voxel count (``1`` = largest, ``N`` = smallest).

    Args:
        mask: Boolean mask.
        min_size_voxels: Minimum component size to keep (in voxels); values
            ``<= 1`` disable the size filter while still counting components.
        keep_largest: If ``>= 1``, keep at most the ``keep_largest`` biggest
            components by voxel count.
        keep_smallest: If ``>= 1``, keep at most the ``keep_smallest`` smallest
            surviving components (useful for low-RAM testing/processing).
        component_ids: Optional 1-based rank(s) from the descending table
            (``-1`` selects the smallest surviving component).
        summary: Existing summary to enrich (a new one is created if omitted).

    Returns:
        ``(cleaned_mask, summary)``; the input mask is never modified in place.
    """
    use_keep_k = keep_largest is not None and int(keep_largest) >= 1
    use_keep_small = keep_smallest is not None and int(keep_smallest) >= 1
    use_ids = component_ids is not None and len(component_ids) > 0
    if sum((use_keep_k, use_keep_small, use_ids)) > 1:
        raise ReconstructionError(
            "Specify only one of --keep-largest, --keep-smallest, or --component-id."
        )

    labels, n_components, backend = _label_components(mask)

    if summary is None:
        summary = SegmentationSummary(mode="none")
    summary.components_total = n_components
    summary.cc_backend = backend

    use_min_filter = min_size_voxels > 1
    if not use_min_filter and not use_keep_k and not use_keep_small and not use_ids:
        summary.components_kept = n_components
        summary.voxels_after_components = int(np.count_nonzero(mask))
        return mask.copy(), summary

    counts = np.bincount(labels.ravel(), minlength=n_components + 1)
    keep_labels = np.ones(counts.shape[0], dtype=bool)
    keep_labels[0] = False  # background is not a component

    if use_min_filter:
        keep_labels &= counts >= int(min_size_voxels)

    eligible = np.flatnonzero(keep_labels)
    if (use_keep_k or use_keep_small or use_ids) and eligible.size > 0:
        order_desc = eligible[np.argsort(counts[eligible], kind="stable")[::-1]]
        selected_labels: list[int] = []
        if use_keep_k:
            k = int(keep_largest)  # type: ignore[arg-type]
            selected_labels = [int(v) for v in order_desc[:k]]
            summary.keep_largest = k
        elif use_keep_small:
            k = int(keep_smallest)  # type: ignore[arg-type]
            selected_labels = [int(v) for v in order_desc[-k:]]
            summary.keep_smallest = k
        elif use_ids:
            req_ids = [int(v) for v in component_ids]  # type: ignore[union-attr]
            n_elig = int(order_desc.size)
            for rid in req_ids:
                idx = (n_elig - 1) if rid == -1 else (rid - 1)
                if idx < 0 or idx >= n_elig:
                    raise ReconstructionError(
                        f"--component-id {rid} is out of range for {n_elig} surviving "
                        "component(s) (valid: 1..N, or -1 for smallest)."
                    )
                selected_labels.append(int(order_desc[idx]))
            summary.component_ids = req_ids

        keep_mask_sel = np.zeros(counts.shape[0], dtype=bool)
        keep_mask_sel[selected_labels] = True
        keep_labels = keep_mask_sel

    cleaned = keep_labels[labels]

    raw_voxels = int(np.count_nonzero(mask))
    kept_voxels = int(np.count_nonzero(cleaned))
    summary.components_kept = int(np.count_nonzero(keep_labels))
    summary.components_removed = summary.components_total - summary.components_kept
    summary.voxels_after_components = kept_voxels
    summary.voxels_removed = raw_voxels - kept_voxels
    summary.min_component_voxels = int(min_size_voxels)
    return cleaned, summary


def describe_components(
    mask: np.ndarray,
    geometry: VolumeGeometry,
    *,
    min_size_voxels: int = 1,
    max_rows: int = 50,
) -> list[dict[str, Any]]:
    """Return physical descriptors of surviving 26-connected components.

    Components are sorted descending by voxel count (``rank=1`` is largest).
    Bounding boxes are computed with ``ndi.find_objects`` without copying the
    full 3-D volume.
    """
    labels, n_components, _backend = _label_components(mask)
    if n_components == 0:
        return []
    counts = np.bincount(labels.ravel(), minlength=n_components + 1)
    eligible = np.flatnonzero(counts >= max(1, int(min_size_voxels)))
    eligible = eligible[eligible > 0]
    if eligible.size == 0:
        return []
    order_desc = eligible[np.argsort(counts[eligible], kind="stable")[::-1]]
    slices = ndi.find_objects(labels)

    linear = geometry.affine[:3, :3]
    trans = geometry.affine[:3, 3]
    voxel_mm3 = geometry.voxel_volume_mm3
    rows: list[dict[str, Any]] = []
    for rank, lbl in enumerate(order_desc[:max_rows], start=1):
        slc = slices[int(lbl) - 1]
        if slc is None:
            continue
        corners = np.array(
            [
                [i, j, k]
                for i in (slc[0].start, slc[0].stop - 1)
                for j in (slc[1].start, slc[1].stop - 1)
                for k in (slc[2].start, slc[2].stop - 1)
            ],
            dtype=np.float64,
        )
        pts_mm = corners @ linear.T + trans
        bmin = pts_mm.min(axis=0)
        bmax = pts_mm.max(axis=0)
        ext = bmax - bmin
        vox = int(counts[int(lbl)])
        rows.append(
            {
                "rank": rank,
                "label": int(lbl),
                "voxels": vox,
                "volume_mm3": float(vox * voxel_mm3),
                "extents_mm": [float(v) for v in ext],
                "bounds_min_mm": [float(v) for v in bmin],
                "bounds_max_mm": [float(v) for v in bmax],
            }
        )
    return rows


def _print_components_table(rows: Sequence[dict[str, Any]], total_surviving: int) -> None:
    """Print a compact ranked component table for CLI and GUI users."""
    print("=" * 72)
    print(f"CONNECTED COMPONENTS (showing {len(rows)} of {total_surviving}, largest -> smallest)")
    print("=" * 72)
    print(f"{'ID':>4}  {'Voxels':>12}  {'Vol (mm^3)':>11}  {'Extents X x Y x Z (mm)':>24}")
    print("-" * 72)
    for row in rows:
        ext = row["extents_mm"]
        ext_str = f"{ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f}"
        print(
            f"{row['rank']:>4}  {row['voxels']:>12,}  {row['volume_mm3']:>11.3f}  {ext_str:>24}"
        )
    print("-" * 72)
    print("Tip: use --component-id <ID> (or -1 for smallest) / --keep-smallest 1.")
    print("=" * 72)


def extract_trabecular_sponge_mask(
    bone_mask: np.ndarray,
    geometry: VolumeGeometry,
    *,
    cortical_thickness_mm: float = 1.0,
    quiet: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Isolate the internal trabecular (sponge) core by peeling the outer cortex.

    Builds a temporary solid bone envelope via slice-wise 2-D hole filling
    (with a small transient closing solely to seal micro-pores in the cortex),
    erodes that envelope inward by ``cortical_thickness_mm`` using low-RAM
    3-D boolean erosion, and intersects back with the **unmodified**
    ``bone_mask``. Individual trabecular bone voxels are never altered.

    Args:
        bone_mask: Cleaned boolean mask of the whole bone.
        geometry: Volume geometry providing physical voxel spacing in mm.
        cortical_thickness_mm: Outer shell thickness to peel off in millimetres.
        quiet: Suppress progress output.

    Returns:
        ``(sponge_mask, summary_dict)``.

    Raises:
        ReconstructionError: If parameters are invalid or peeling leaves no voxels.
    """
    _require(
        math.isfinite(cortical_thickness_mm) and cortical_thickness_mm > 0.0,
        f"--cortical-thickness-mm must be > 0, got {cortical_thickness_mm}.",
    )
    mean_spacing_mm = float(np.mean(geometry.spacing_mm))
    peel_voxels = max(1, round(float(cortical_thickness_mm) / max(mean_spacing_mm, 1e-12)))

    if not quiet:
        print(
            f"  [sponge] building cortical envelope (peel={cortical_thickness_mm:.3f} mm "
            f"~ {peel_voxels} vox)...",
            file=sys.stderr,
        )

    nz = int(bone_mask.shape[0])
    envelope = np.empty_like(bone_mask, dtype=bool)
    for z in range(nz):
        _progress(z + 1, nz, "fill envelope", quiet=quiet)
        slc = bone_mask[z]
        if bool(slc.any()):
            closed = ndi.binary_closing(slc, iterations=2)
            envelope[z] = ndi.binary_fill_holes(closed)
        else:
            envelope[z] = False

    # Fallback if 2-D axial filling didn't capture interior cavities along other axes.
    bone_vox = int(np.count_nonzero(bone_mask))
    env_vox = int(np.count_nonzero(envelope))
    env_method = "2d_axial_close2_fill_holes"
    if env_vox <= bone_vox:
        envelope = ndi.binary_fill_holes(bone_mask)
        env_vox = int(np.count_nonzero(envelope))
        env_method = "3d_fill_holes"

    struct_6 = ndi.generate_binary_structure(3, 1)
    interior = ndi.binary_erosion(envelope, structure=struct_6, iterations=peel_voxels)
    sponge_mask = bone_mask & interior
    sponge_vox = int(np.count_nonzero(sponge_mask))
    interior_vox = int(np.count_nonzero(interior))
    _require(
        sponge_vox > 0,
        f"Cortical peeling ({cortical_thickness_mm:.3f} mm = {peel_voxels} vox) removed "
        "all bone voxels; lower --cortical-thickness-mm.",
    )

    summary: dict[str, Any] = {
        "method": "envelope_peel_intersection",
        "envelope_method": env_method,
        "cortical_thickness_mm": float(cortical_thickness_mm),
        "peel_iterations_voxels": int(peel_voxels),
        "whole_bone_voxels": bone_vox,
        "envelope_voxels": env_vox,
        "interior_voxels": interior_vox,
        "sponge_voxels": sponge_vox,
        "cortical_voxels_removed": bone_vox - sponge_vox,
        "sponge_volume_fraction_bv_tv": (
            float(sponge_vox) / float(interior_vox) if interior_vox > 0 else 0.0
        ),
    }
    return sponge_mask, summary


def _mask_touches_border(mask: np.ndarray) -> bool:
    """Return True if any foreground voxel lies on the volume border."""
    return bool(
        mask[0, :, :].any()
        or mask[-1, :, :].any()
        or mask[:, 0, :].any()
        or mask[:, -1, :].any()
        or mask[:, :, 0].any()
        or mask[:, :, -1].any()
    )


# --- 3. Surface extraction, decimation & repair ------------------------------


def extract_mesh_index_space(
    mask: np.ndarray,
    geometry: VolumeGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Run marching cubes on a zero-padded ``uint8`` mask and return vertices in mm.

    Using ``uint8`` padding reduces temporary RAM usage by 4x relative to
    ``float32``. Marching cubes runs with unit spacing (index space) so that
    the physical spacing is applied exactly once, through the affine.

    Args:
        mask: Boolean mask.
        geometry: Volume geometry providing the voxel-to-millimetre affine.

    Returns:
        ``(vertices_mm, faces)`` with ``vertices_mm`` of shape ``(N, 3)`` in
        millimetres and ``faces`` of shape ``(M, 3)`` of int64 vertex indices.

    Raises:
        ReconstructionError: If marching cubes fails or yields no geometry.
    """
    # Padding with one background voxel closes surfaces that touch the FOV border,
    # which is required for watertightness and for Octree inside/outside tests.
    padded = np.pad(mask.astype(np.uint8), pad_width=1, mode="constant", constant_values=0)

    try:
        vertices_idx, faces, _normals, _values = measure.marching_cubes(
            padded, level=BINARY_MC_ISO_LEVEL, method="lewiner"
        )
    except Exception as exc:
        raise ReconstructionError(f"Marching cubes failed: {exc}") from exc

    _require(vertices_idx.size > 0 and faces.size > 0, "Marching cubes produced an empty surface.")

    # Undo the padding offset (index space), then apply the full affine.
    vertices_idx = np.asarray(vertices_idx, dtype=np.float64) - 1.0
    linear = geometry.affine[:3, :3]
    translation = geometry.affine[:3, 3]
    vertices_mm = vertices_idx @ linear.T + translation

    _require(bool(np.isfinite(vertices_mm).all()), "Reconstructed vertices contain NaN/Inf.")
    return vertices_mm, np.asarray(faces, dtype=np.int64)


def _split_face_components(faces: np.ndarray) -> list[np.ndarray]:
    """Partition triangle indices into connected shells via shared vertices."""
    n_f = int(faces.shape[0])
    if n_f == 0:
        return []
    n_v = int(faces.max()) + 1
    parent = list(range(n_v))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b, c in faces.tolist():
        _union(a, b)
        _union(b, c)

    groups: dict[int, list[int]] = {}
    for idx, a in enumerate(faces[:, 0].tolist()):
        root = _find(a)
        groups.setdefault(root, []).append(idx)
    return [np.asarray(indices, dtype=np.int64) for indices in groups.values()]


def _ray_hits_count(origin: np.ndarray, tri: np.ndarray) -> int:
    """Count intersections of a slightly jittered +X ray with triangles."""
    # Fixed tiny perturbation avoids grazing shared edges/vertices collinearly.
    direction = np.array([1.0, 1.234567e-4, 5.678901e-4], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    eps = 1e-12

    v0 = tri[:, 0]
    edge1 = tri[:, 1] - v0
    edge2 = tri[:, 2] - v0
    h = np.cross(direction, edge2)
    a = np.einsum("ij,ij->i", edge1, h)
    valid = np.abs(a) > eps
    if not bool(valid.any()):
        return 0
    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = origin - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u >= 0.0) & (u <= 1.0)
    if not bool(valid.any()):
        return 0
    q = np.cross(s, edge1)
    v = f * np.einsum("j,ij->i", direction, q)
    valid &= (v >= 0.0) & ((u + v) <= 1.0)
    if not bool(valid.any()):
        return 0
    t = f * np.einsum("ij,ij->i", edge2, q)
    return int(np.count_nonzero(valid & (t > eps)))


def _enforce_nesting_parity(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, int]:
    """Ensure even-depth shells face outward (+) and odd-depth cavities face inward (-)."""
    components = _split_face_components(faces)
    if len(components) <= 1:
        tri = vertices[faces]
        vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)
        if vol < 0.0:
            return faces[:, ::-1].copy(), 1
        return faces, 0

    comp_tris = [vertices[faces[comp]] for comp in components]
    bboxes_min = [t.reshape(-1, 3).min(axis=0) for t in comp_tris]
    bboxes_max = [t.reshape(-1, 3).max(axis=0) for t in comp_tris]
    volumes = [
        float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
        for t in comp_tris
    ]

    result = faces.copy()
    flipped_components = 0
    for i, comp in enumerate(components):
        sample_pt = comp_tris[i][0, 0]
        depth = 0
        for j in range(len(components)):
            if i == j:
                continue
            # Quick bbox containment check (strictly required for nesting).
            if (
                bool(np.all(sample_pt >= bboxes_min[j]) and np.all(sample_pt <= bboxes_max[j]))
                and _ray_hits_count(sample_pt, comp_tris[j]) % 2 == 1
            ):
                depth += 1
        should_be_positive = (depth % 2) == 0
        if (should_be_positive and volumes[i] < 0.0) or (
            not should_be_positive and volumes[i] > 0.0
        ):
            result[comp] = result[comp, ::-1]
            flipped_components += 1
    return result, flipped_components


def decimate_and_repair_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    target_faces: int | None = None,
    decimate_ratio: float | None = None,
    repair_manifold: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Optionally apply QEM decimation and ``pymeshfix`` manifold/watertight repair.

    When multiple connected components remain after ``pymeshfix`` repair,
    nesting-parity orientation is enforced so internal bone cavities remain
    inward-pointing (negative signed volume).

    Args:
        vertices: ``(N, 3)`` vertex coordinates in millimetres.
        faces: ``(M, 3)`` triangle index array.
        target_faces: Target triangle count for QEM decimation.
        decimate_ratio: Target fraction of faces to keep in ``(0, 1)``.
        repair_manifold: Run ``pymeshfix`` repair on non-manifold/open defects.

    Returns:
        ``(vertices, faces, report)``.
    """
    report: dict[str, Any] = {
        "decimation_requested": bool(target_faces is not None or decimate_ratio is not None),
        "repair_manifold_requested": bool(repair_manifold),
        "faces_before": int(faces.shape[0]),
        "vertices_before": int(vertices.shape[0]),
    }
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)

    if target_faces is not None and decimate_ratio is not None:
        raise ReconstructionError("Specify only one of --target-faces or --decimate-ratio.")

    if target_faces is not None or decimate_ratio is not None:
        _require(
            fast_simplification is not None,
            "fast_simplification is required for QEM decimation "
            "(pip install fast-simplification).",
        )
        n_faces = int(tris.shape[0])
        if target_faces is not None:
            t_faces = int(target_faces)
            _require(t_faces >= 4, f"--target-faces must be >= 4, got {t_faces}.")
            target_reduction = (
                0.0 if n_faces <= t_faces else (1.0 - float(t_faces) / float(n_faces))
            )
        else:
            ratio = float(decimate_ratio)  # type: ignore[arg-type]
            _require(0.0 < ratio < 1.0, f"--decimate-ratio must be in (0, 1), got {ratio}.")
            target_reduction = 1.0 - ratio

        if target_reduction > 0.0:
            v_out, f_out = fast_simplification.simplify(
                verts.astype(np.float32),
                tris.astype(np.int32),
                target_reduction=float(target_reduction),
            )
            verts = np.asarray(v_out, dtype=np.float64)
            tris = np.asarray(f_out, dtype=np.int64)
            report["decimation_backend"] = "fast_simplification"
            report["target_reduction"] = float(target_reduction)
        else:
            report["decimation_skipped"] = "mesh already at or below target face count"

    if repair_manifold:
        _require(
            pymeshfix is not None,
            "pymeshfix is required for --repair-manifold (pip install pymeshfix).",
        )
        tin = pymeshfix.MeshFix(verts, tris)
        try:
            tin.repair(verbose=False, joincomp=False, remove_smallest_components=False)
        except TypeError:
            tin.repair(verbose=False)
        verts = np.asarray(tin.v, dtype=np.float64)
        tris = np.asarray(tin.f, dtype=np.int64)
        tris, n_parity_flips = _enforce_nesting_parity(verts, tris)
        report["repair_backend"] = "pymeshfix"
        report["nesting_parity_flips"] = int(n_parity_flips)

    report["faces_after"] = int(tris.shape[0])
    report["vertices_after"] = int(verts.shape[0])
    return verts, tris, report


# --- 4. Mesh audit (independent, numpy only) ---------------------------------


def _count_non_manifold_vertices(n_v: int, tris: np.ndarray) -> int:
    """Count pinch/non-manifold vertices whose link graph has >= 2 components."""
    if n_v == 0 or tris.shape[0] == 0:
        return 0
    # Build CSR adjacency mapping each vertex -> incident face indices.
    flat_v = tris.ravel()
    face_ids = np.repeat(np.arange(tris.shape[0], dtype=np.int64), 3)
    order = np.argsort(flat_v, kind="mergesort")
    sorted_v = flat_v[order]
    sorted_f = face_ids[order]
    counts = np.bincount(sorted_v, minlength=n_v)
    offsets = np.zeros(n_v + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])

    f_list = tris.tolist()
    sf_list = sorted_f.tolist()
    off_list = offsets.tolist()
    pinch_count = 0

    for v in range(n_v):
        start = off_list[v]
        end = off_list[v + 1]
        deg = end - start
        if deg <= 1:
            continue
        # Build link adjacency: each incident triangle (v, u, w) adds edge u--w.
        adj: dict[int, list[int]] = {}
        for pos in range(start, end):
            a, b, c = f_list[sf_list[pos]]
            if a == v:
                u, w = b, c
            elif b == v:
                u, w = a, c
            else:
                u, w = a, b
            adj.setdefault(u, []).append(w)
            adj.setdefault(w, []).append(u)

        # Count connected components in the link graph via BFS.
        first_node = next(iter(adj))
        visited = {first_node}
        stack = [first_node]
        while stack:
            node = stack.pop()
            for nbr in adj[node]:
                if nbr not in visited:
                    visited.add(nbr)
                    stack.append(nbr)
        if len(visited) < len(adj):
            pinch_count += 1
    return pinch_count


def _check_self_intersections(vertices: np.ndarray, faces: np.ndarray) -> int | None:
    """Best-effort self-intersection check; returns None if no backend is available."""
    if trimesh is None:
        return None
    try:
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False, validate=False)
        # trimesh's collision manager requires python-fcl; check availability safely.
        if hasattr(trimesh.collision, "CollisionManager"):
            import importlib.util

            if importlib.util.find_spec("fcl") is None:
                return None
            cm = trimesh.collision.CollisionManager()
            cm.add_object("mesh", mesh)
            is_collision, names = cm.in_collision_internal(return_names=True)
            return len(names) if is_collision else 0
    except Exception:
        return None
    return None


def audit_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    area_tol: float | None = None,
    check_self_intersections: bool = False,
) -> MeshAudit:
    """Audit a triangle mesh for manifoldness, orientation and metrics.

    The checks are implemented directly with numpy so that they remain an
    independent reference for cleanup and for the re-imported STL file.

    Args:
        vertices: ``(N, 3)`` float array in millimetres.
        faces: ``(M, 3)`` integer array of vertex indices.
        area_tol: Tolerance on ``double_area`` for degenerate triangle detection.
            Defaults to ``1e-12``.
        check_self_intersections: Run optional self-intersection check (reports
            ``None`` honestly when no backend is installed).

    Returns:
        A :class:`MeshAudit` describing the mesh.

    Raises:
        ReconstructionError: If indices are out of range or values are non-finite.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    _require(verts.ndim == 2 and verts.shape[1] == 3, "vertices must have shape (N, 3).")
    _require(tris.ndim == 2 and tris.shape[1] == 3, "faces must have shape (M, 3).")
    _require(bool(np.isfinite(verts).all()), "vertices contain non-finite coordinates.")
    n_v, n_f = int(verts.shape[0]), int(tris.shape[0])
    _require(n_f > 0, "the mesh has no faces.")
    _require(
        int(tris.min()) >= 0 and int(tris.max()) < n_v,
        "face indices are out of the vertex range.",
    )

    double_area_tol = 1e-12 if area_tol is None else float(area_tol)
    tri = verts[tris]  # (M, 3, 3)
    edge_ab = tri[:, 1] - tri[:, 0]
    edge_ac = tri[:, 2] - tri[:, 0]
    cross = np.cross(edge_ab, edge_ac)
    double_area = np.linalg.norm(cross, axis=1)
    area = 0.5 * double_area
    degenerate = int(np.count_nonzero(double_area <= double_area_tol))

    signed_volume = float(
        np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
    )
    surface_area = float(area.sum())

    # Duplicate faces: same vertex triplets irrespective of cyclic permutation.
    sorted_faces = np.sort(tris, axis=1)
    duplicate_faces = n_f - int(np.unique(sorted_faces, axis=0).shape[0])

    # Directed and undirected edges.
    edges = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]), axis=0)
    key_base = np.int64(max(n_v, 1))
    directed_keys = edges[:, 0] * key_base + edges[:, 1]
    _directed, directed_counts = np.unique(directed_keys, return_counts=True)
    undirected = np.sort(edges, axis=1)
    undirected_keys = undirected[:, 0] * key_base + undirected[:, 1]
    _undirected, undirected_counts = np.unique(undirected_keys, return_counts=True)

    boundary_edges = int(np.count_nonzero(undirected_counts == 1))
    non_manifold_edges = int(np.count_nonzero(undirected_counts > 2))
    inconsistent_edges = int(np.count_nonzero(directed_counts > 1))
    non_manifold_vertices = _count_non_manifold_vertices(n_v, tris)
    euler_number = n_v - int(_undirected.size) + n_f

    self_intersections = (
        _check_self_intersections(verts, tris) if check_self_intersections else None
    )

    bounds_min = verts.min(axis=0)
    bounds_max = verts.max(axis=0)
    extents = bounds_max - bounds_min

    return MeshAudit(
        n_vertices=n_v,
        n_faces=n_f,
        degenerate_faces=degenerate,
        duplicate_faces=int(duplicate_faces),
        boundary_edges=boundary_edges,
        non_manifold_edges=non_manifold_edges,
        inconsistently_wound_edges=inconsistent_edges,
        euler_number=int(euler_number),
        signed_volume_mm3=signed_volume,
        surface_area_mm2=surface_area,
        extents_mm=cast("tuple[float, float, float]", tuple(float(v) for v in extents)),
        bounds_min_mm=cast("tuple[float, float, float]", tuple(float(v) for v in bounds_min)),
        bounds_max_mm=cast("tuple[float, float, float]", tuple(float(v) for v in bounds_max)),
        non_manifold_vertices=non_manifold_vertices,
        self_intersections=self_intersections,
    )


def orient_outward(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    audit: MeshAudit | None = None,
) -> tuple[np.ndarray, bool]:
    """Flip the global winding if the net enclosed signed volume is negative.

    Flipping globally preserves the relative orientation of nested closed shells
    (e.g. marrow cavities stay inward-pointing with negative signed volume while
    the outer bone shell stays outward-pointing with positive signed volume).

    Args:
        vertices: Vertex coordinates.
        faces: Triangle index array.
        audit: Optional pre-computed :class:`MeshAudit` to avoid redundant work.

    Returns:
        ``(faces, flipped)`` where ``flipped`` reports whether the winding changed.
    """
    if audit is not None:
        signed_vol = audit.signed_volume_mm3
    else:
        tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
        signed_vol = float(
            np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0
        )
    if signed_vol < 0.0:
        return faces[:, ::-1].copy(), True
    return faces, False


# --- 5. Mesh cleanup ---------------------------------------------------------


def _weld_numpy(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Fallback vertex welding used when trimesh is unavailable.

    Coordinates are quantised to 1e-6 mm (far below CT resolution) before
    deduplication, which merges the duplicate vertices produced by marching cubes.

    Returns:
        ``(vertices, faces, merged_count)``.
    """
    quantised = np.round(vertices / 1e-6).astype(np.int64)
    _unique, first_index, inverse = np.unique(
        quantised, axis=0, return_index=True, return_inverse=True
    )
    remapped = inverse.reshape(-1)[faces]
    return vertices[first_index], remapped, int(vertices.shape[0] - first_index.size)


def _is_watertight_edges(faces: np.ndarray, n_v: int) -> bool:
    """Fast edge-count watertightness check without full audit overhead."""
    if faces.shape[0] == 0:
        return False
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    undirected = np.sort(edges, axis=1)
    key_base = np.int64(max(n_v, 1))
    keys = undirected[:, 0] * key_base + undirected[:, 1]
    _uniq, counts = np.unique(keys, return_counts=True)
    return bool(np.all(counts == 2))


def _count_boundary_edges(faces: np.ndarray, n_v: int) -> int:
    """Count undirected edges referenced by exactly one triangle."""
    if faces.shape[0] == 0:
        return 0
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]), axis=0)
    undirected = np.sort(edges, axis=1)
    key_base = np.int64(max(n_v, 1))
    keys = undirected[:, 0] * key_base + undirected[:, 1]
    _uniq, counts = np.unique(keys, return_counts=True)
    return int(np.count_nonzero(counts == 1))


def clean_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    taubin_iterations: int,
    repair: bool,
    area_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Weld, validate and optionally smooth the marching-cubes surface.

    Every step is restricted to *identity-preserving* operations: no
    decimation, no aggressive Laplacian smoothing, no volumetric remeshing.
    Degenerate faces are never blindly stripped from an already watertight mesh
    (removing a triangle without collapsing its edge punches a boundary hole).

    Args:
        vertices: Vertex coordinates in millimetres.
        faces: Triangle indices.
        taubin_iterations: Number of Taubin passes (0 disables smoothing).
        repair: Attempt hole filling when the surface is not watertight.
        area_tol: Optional scale-aware degenerate ``double_area`` tolerance.

    Returns:
        ``(vertices, faces, report)``.
    """
    report: dict[str, Any] = {"backend": "numpy", "taubin_iterations": int(taubin_iterations)}
    n_in_faces = int(faces.shape[0])
    tol = 1e-12 if area_tol is None else float(area_tol)

    if trimesh is None:
        verts, tris, merged = _weld_numpy(vertices, faces)
        report["welded_vertices"] = merged
        was_watertight = _is_watertight_edges(tris, int(verts.shape[0]))
        # Drop duplicate faces only when doing so does not introduce open holes
        # into an already closed surface (defense-in-depth).
        _uniq, first = np.unique(np.sort(tris, axis=1), axis=0, return_index=True)
        if first.size < tris.shape[0]:
            candidate = tris[np.sort(first)]
            if _is_watertight_edges(tris, int(verts.shape[0])) and not _is_watertight_edges(
                candidate, int(verts.shape[0])
            ):
                report["duplicate_faces_kept_for_watertightness"] = int(
                    tris.shape[0] - candidate.shape[0]
                )
            else:
                tris = candidate
        tri = verts[tris]
        normal_length = np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        )
        nondeg_mask = normal_length > tol
        if not bool(np.all(nondeg_mask)):
            if was_watertight:
                report["degenerate_faces_kept_for_watertightness"] = int(
                    np.count_nonzero(~nondeg_mask)
                )
            else:
                tris = tris[nondeg_mask]
        report["degenerate_faces_removed"] = int(n_in_faces - tris.shape[0])
        used_vertices, compact = np.unique(tris, return_inverse=True)
        verts = verts[used_vertices]
        tris = compact.reshape(-1, 3).astype(np.int64)
        report["note"] = "trimesh unavailable: numpy fallback used, smoothing skipped."
        return verts, tris, report

    report["backend"] = "trimesh"
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False, validate=False)
    n_verts_before = len(mesh.vertices)
    n_faces_before = len(mesh.faces)

    mesh.merge_vertices()
    report["welded_vertices"] = int(n_verts_before - len(mesh.vertices))
    unique_mask = mesh.unique_faces()
    if not bool(np.all(unique_mask)):
        candidate_faces = np.asarray(mesh.faces)[unique_mask]
        had_no_boundaries = _count_boundary_edges(
            np.asarray(mesh.faces), len(mesh.vertices)
        ) == 0
        cand_has_boundaries = _count_boundary_edges(candidate_faces, len(mesh.vertices)) > 0
        if had_no_boundaries and cand_has_boundaries:
            report["duplicate_faces_kept_for_watertightness"] = int(
                np.count_nonzero(~unique_mask)
            )
        else:
            mesh.update_faces(unique_mask)

    was_watertight = bool(mesh.is_watertight)
    nondeg = mesh.nondegenerate_faces()
    if not bool(np.all(nondeg)):
        if was_watertight:
            report["degenerate_faces_kept_for_watertightness"] = int(np.count_nonzero(~nondeg))
        else:
            mesh.update_faces(nondeg)

    report["faces_removed"] = int(n_faces_before - len(mesh.faces))
    mesh.remove_unreferenced_vertices()

    if repair and not bool(mesh.is_watertight):
        try:
            trimesh.repair.fill_holes(mesh)
            report["hole_filling"] = "applied"
        except Exception as exc:  # hole filling is best effort
            report["hole_filling"] = f"failed: {exc}"
        mesh.remove_unreferenced_vertices()

    if taubin_iterations > 0:
        from trimesh.smoothing import filter_taubin

        was_wt_before_smooth = bool(mesh.is_watertight)
        filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=int(taubin_iterations))
        report["smoothing"] = "taubin(lambda=0.5, nu=0.53)"
        # Avoid punching holes into a watertight surface after smoothing.
        nondeg_after = mesh.nondegenerate_faces()
        if not bool(np.all(nondeg_after)):
            if was_wt_before_smooth:
                report["degenerate_faces_after_smoothing"] = int(np.count_nonzero(~nondeg_after))
            else:
                mesh.update_faces(nondeg_after)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    tris = np.asarray(mesh.faces, dtype=np.int64)
    report["extents_mm_before"] = [float(v) for v in (vertices.max(0) - vertices.min(0))]
    report["extents_mm_after"] = [float(v) for v in (verts.max(0) - verts.min(0))]
    return verts, tris, report


# --- 6. Binary STL write + independent re-import verification ---------------


def write_binary_stl(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    chunk_size: int = STL_CHUNK_SIZE,
) -> None:
    """Stream-write a little-endian binary STL in millimetres in chunks.

    Writing triangles in chunks avoids allocating a giant structured array for
    multi-million-triangle micro-CT meshes.

    Args:
        path: Output file path.
        vertices: ``(N, 3)`` vertex coordinates in millimetres.
        faces: ``(M, 3)`` triangle indices with CCW outward winding.
        chunk_size: Number of triangles processed per write chunk.

    Raises:
        ReconstructionError: If the geometry is invalid or the write fails.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    _require(bool(np.isfinite(verts).all()), "refusing to write non-finite vertices.")
    n_faces = int(tris.shape[0])
    step = max(1, int(chunk_size))

    header = STL_HEADER_TEXT.encode("ascii", "replace")[:STL_HEADER_SIZE]
    header = header.ljust(STL_HEADER_SIZE, b" ")

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("wb") as handle:
            handle.write(header)
            handle.write(struct.pack("<I", n_faces))
            for start in range(0, n_faces, step):
                stop = min(start + step, n_faces)
                triangles = verts[tris[start:stop]]
                normals = np.cross(
                    triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                )
                lengths = np.linalg.norm(normals, axis=1)
                unit_normals = np.zeros_like(normals)
                np.divide(
                    normals,
                    lengths[:, None],
                    out=unit_normals,
                    where=lengths[:, None] > 0.0,
                )

                records = np.empty(stop - start, dtype=STL_RECORD)
                records["normal"] = unit_normals.astype("<f4")
                records["v0"] = triangles[:, 0].astype("<f4")
                records["v1"] = triangles[:, 1].astype("<f4")
                records["v2"] = triangles[:, 2].astype("<f4")
                records["attributes"] = 0
                records.tofile(handle)
    except OSError as exc:
        raise ReconstructionError(f"Cannot write STL file {path}: {exc}") from exc


def verify_binary_stl(
    path: Path,
    reference_vertices: np.ndarray,
    *,
    fast_verify: bool = False,
    area_tol: float | None = None,
    chunk_size: int = STL_CHUNK_SIZE,
) -> dict[str, Any]:
    """Re-import a binary STL with raw struct/numpy parsing and verify it.

    In default (full) mode, connectivity is reconstructed from stored vertices
    and passed to :func:`audit_mesh`. In ``fast_verify=True`` mode, triangles
    are validated in streaming chunks without materialising the full vertex
    table or calling ``np.unique``.

    Args:
        path: The written STL file.
        reference_vertices: The mesh vertices before export, used to cross-check
            the bounding box (float32 rounding tolerance).
        fast_verify: Stream-verify header, size, finiteness, zero attributes,
            bounds, volume, and area without full edge topology reconstruction.
        area_tol: Optional scale-aware degenerate ``double_area`` tolerance.
        chunk_size: Records read per chunk in ``fast_verify`` mode.

    Returns:
        A report dictionary with file-level integrity flags and audit stats.

    Raises:
        ReconstructionError: If the file layout or content is invalid.
    """
    _require(path.is_file(), f"STL file not found after writing: {path}")
    size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(STL_HEADER_SIZE)
        count_bytes = handle.read(STL_COUNT_SIZE)
    _require(len(count_bytes) == STL_COUNT_SIZE, "STL header is truncated.")
    (declared_count,) = struct.unpack("<I", count_bytes)

    expected_size = STL_HEADER_SIZE + STL_COUNT_SIZE + declared_count * STL_RECORD_SIZE
    _require(size == expected_size, f"STL size mismatch: {size} != {expected_size} bytes.")
    _require(
        not header.lstrip().lower().startswith(b"solid"),
        "STL header must not start with 'solid'.",
    )

    ref_verts = np.asarray(reference_vertices, dtype=np.float64)
    ref_min = ref_verts.min(axis=0)
    ref_max = ref_verts.max(axis=0)
    ref_extent = float(np.linalg.norm(ref_max - ref_min))
    tol = max(1e-3 * ref_extent, 1e-4)

    if fast_verify:
        double_area_tol = 1e-12 if area_tol is None else float(area_tol)
        step = max(1, int(chunk_size))
        bounds_min = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
        bounds_max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)
        signed_volume = 0.0
        surface_area = 0.0
        degenerate_faces = 0
        read_total = 0

        with path.open("rb") as handle:
            handle.seek(STL_HEADER_SIZE + STL_COUNT_SIZE)
            while read_total < declared_count:
                to_read = min(step, declared_count - read_total)
                records = np.fromfile(handle, dtype=STL_RECORD, count=to_read)
                _require(
                    records.shape[0] == to_read,
                    "STL triangle count could not be read back.",
                )
                _require(not np.any(records["attributes"]), "Attribute byte count must be zero.")
                tris = np.stack((records["v0"], records["v1"], records["v2"]), axis=1).astype(
                    np.float64
                )
                _require(
                    bool(np.isfinite(tris).all()),
                    "Re-imported STL contains NaN/Inf vertices.",
                )

                flat = tris.reshape(-1, 3)
                bounds_min = np.minimum(bounds_min, flat.min(axis=0))
                bounds_max = np.maximum(bounds_max, flat.max(axis=0))
                cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
                double_area = np.linalg.norm(cross, axis=1)
                surface_area += float(0.5 * double_area.sum())
                degenerate_faces += int(np.count_nonzero(double_area <= double_area_tol))
                signed_volume += float(
                    np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6.0
                )
                read_total += to_read

        bounds_match = bool(
            np.allclose(bounds_min, ref_min, atol=tol)
            and np.allclose(bounds_max, ref_max, atol=tol)
        )
        return {
            "file": path.name,
            "verify_mode": "fast",
            "file_size_bytes": int(size),
            "declared_triangles": int(declared_count),
            "header_starts_with_solid": False,
            "attribute_bytes_zero": True,
            "bounds_match_source_mesh": bounds_match,
            "bounds_tolerance_mm": tol,
            "streaming_stats": {
                "bounds_min_mm": [float(v) for v in bounds_min],
                "bounds_max_mm": [float(v) for v in bounds_max],
                "extents_mm": [float(v) for v in (bounds_max - bounds_min)],
                "signed_volume_mm3": signed_volume,
                "surface_area_mm2": surface_area,
                "degenerate_faces": degenerate_faces,
            },
            "reimported_audit": None,
        }

    records = np.fromfile(path, dtype=STL_RECORD, count=declared_count, offset=84)
    _require(records.shape[0] == declared_count, "STL triangle count could not be read back.")

    tris = np.stack((records["v0"], records["v1"], records["v2"]), axis=1).astype(np.float64)
    _require(bool(np.isfinite(tris).all()), "Re-imported STL contains NaN/Inf vertices.")
    _require(not np.any(records["attributes"]), "Attribute byte count must be zero.")

    flat = tris.reshape(-1, 3)
    # Rebuild the connectivity from the stored coordinates: identical float32
    # positions are the same vertex, so the writer's index buffer is not needed.
    vertices, inverse = np.unique(flat, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int64)
    audit = audit_mesh(vertices, faces, area_tol=area_tol)

    bounds_min = flat.min(axis=0)
    bounds_max = flat.max(axis=0)
    bounds_match = bool(
        np.allclose(bounds_min, ref_min, atol=tol) and np.allclose(bounds_max, ref_max, atol=tol)
    )

    return {
        "file": path.name,
        "verify_mode": "full",
        "file_size_bytes": int(size),
        "declared_triangles": int(declared_count),
        "header_starts_with_solid": False,
        "attribute_bytes_zero": True,
        "bounds_match_source_mesh": bounds_match,
        "bounds_tolerance_mm": tol,
        "reimported_audit": audit.as_dict(),
    }


# --- 7. Orchestration --------------------------------------------------------


def _component_size_voxels(
    args: argparse.Namespace,
    geometry: VolumeGeometry,
    *,
    is_tiff: bool,
    raw_voxels: int,
) -> int:
    """Resolve the minimum component size in voxels from CLI arguments.

    For NIfTI inputs, omitted ``--min-component-mm3`` defaults to ``1.0`` mm^3
    (100% backward compatible). For micro-CT TIFF inputs, if the user did not
    explicitly specify a filter, guard against ``1.0`` mm^3 accidentally wiping
    out millimetre-scale bone samples.
    """
    if args.min_component_voxels is not None:
        return max(1, int(args.min_component_voxels))

    if args.min_component_mm3 is not None:
        mm3 = float(args.min_component_mm3)
        if mm3 <= 0.0:
            return 1
        return max(1, math.ceil(mm3 / geometry.voxel_volume_mm3))

    if not is_tiff:
        return max(1, math.ceil(DEFAULT_NIFTI_MIN_COMPONENT_MM3 / geometry.voxel_volume_mm3))

    # Micro-CT default safety guard: do not let 1.0 mm^3 wipe out tiny samples.
    sample_mm3 = float(raw_voxels) * geometry.voxel_volume_mm3
    if sample_mm3 <= 10.0:
        guarded_mm3 = max(0.0, 0.005 * sample_mm3)
        guarded_vox = max(1, min(100, math.ceil(guarded_mm3 / geometry.voxel_volume_mm3)))
        print(
            f"NOTE: micro-CT sample volume is small ({sample_mm3:.3f} mm^3); "
            f"guarding component filter to {guarded_vox} voxels "
            f"({guarded_vox * geometry.voxel_volume_mm3:.4f} mm^3) instead of 1.0 mm^3. "
            "Pass --min-component-mm3 or --keep-largest to override.",
            file=sys.stderr,
        )
        return guarded_vox
    return max(1, math.ceil(DEFAULT_NIFTI_MIN_COMPONENT_MM3 / geometry.voxel_volume_mm3))


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(
        prog="bone_to_stl",
        description=(
            "Convert a bone CT / mask NIfTI volume (.nii / .nii.gz) or micro-CT "
            "TIFF stack (folder or multi-page .tif/.tiff) into a watertight binary "
            "STL in millimetres, ready for MATLAB octree('bone_clean.stl', 7)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input .nii / .nii.gz volume, multi-page .tif/.tiff, or TIFF slice directory.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("bone_clean.stl"),
        help="Output binary STL path.",
    )

    tiff = parser.add_argument_group("micro-CT / TIFF input")
    tiff.add_argument(
        "--voxel-size-um",
        nargs="+",
        type=float,
        default=None,
        metavar="UM",
        help="Voxel spacing in micrometres (1 isotropic float or 3 floats: dx dy dz).",
    )
    tiff.add_argument(
        "--downsample",
        nargs="+",
        type=int,
        default=None,
        metavar="K",
        help="Streaming block-averaging factor (1 int k or 3 ints: kz ky kx).",
    )
    tiff.add_argument(
        "--roi",
        nargs=6,
        type=int,
        default=None,
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        help="Crop ROI in raw slice coordinates [z0:z1, y0:y1, x0:x1].",
    )
    tiff.add_argument(
        "--z-range",
        nargs=2,
        type=int,
        default=None,
        metavar=("Z0", "Z1"),
        help="Crop slice range along Z [z0:z1] (cannot be combined with --roi).",
    )
    tiff.add_argument(
        "--pattern",
        type=str,
        default="*.tif*",
        help="Glob filter for TIFF slice directories.",
    )
    tiff.add_argument(
        "--reverse-z",
        action="store_true",
        help="Reverse slice order along Z.",
    )
    tiff.add_argument(
        "--save-volume",
        type=Path,
        default=None,
        help="Cache the cropped/downsampled volume as NIfTI (.nii.gz).",
    )

    prep = parser.add_argument_group("micro-CT preprocessing")
    prep.add_argument(
        "--denoise-median",
        type=int,
        default=0,
        help="Optional 3-D median filter kernel size (0 disables).",
    )
    prep.add_argument(
        "--denoise-sigma",
        type=float,
        default=0.0,
        help="Optional 3-D Gaussian filter sigma in voxels (0 disables).",
    )
    prep.add_argument(
        "--ring-removal",
        nargs="?",
        const=5.0,
        type=float,
        default=0.0,
        help="Optional polar-coordinate ring artifact suppression (sigma, default 5.0 if set).",
    )

    seg = parser.add_argument_group("segmentation")
    seg.add_argument("--hu-min", type=float, default=200.0, help="Lower HU threshold for bone.")
    seg.add_argument("--hu-max", type=float, default=None, help="Optional upper HU threshold.")
    seg.add_argument(
        "--threshold-min",
        type=float,
        default=None,
        help="Lower intensity threshold for micro-CT TIFF inputs.",
    )
    seg.add_argument(
        "--threshold-max",
        type=float,
        default=None,
        help="Optional upper intensity threshold for micro-CT TIFF inputs.",
    )
    seg.add_argument("--otsu", action="store_true", help="Derive threshold with Otsu's method.")
    seg.add_argument(
        "--multi-otsu",
        action="store_true",
        help="Derive 3-class Multi-Otsu threshold (air / marrow / bone) for micro-CT.",
    )
    seg.add_argument(
        "--adaptive-block-size",
        type=int,
        default=0,
        help="Local adaptive threshold block size (odd int >= 3, 0 disables).",
    )
    seg.add_argument(
        "--fov-margin-px",
        type=int,
        default=None,
        help="Circular scanner FOV mask margin in pixels (excludes corners/holders).",
    )
    seg.add_argument(
        "--opening-iters",
        type=int,
        default=0,
        help="Morphological binary opening iterations (0 disables).",
    )
    seg.add_argument(
        "--closing-iters",
        type=int,
        default=0,
        help="Morphological binary closing iterations (0 disables).",
    )
    seg.add_argument(
        "--label-id",
        type=int,
        default=None,
        help="Select a single label from a label volume.",
    )
    seg.add_argument(
        "--force-mask",
        action="store_true",
        help="Treat the volume as a binary mask even if it holds intensity values.",
    )
    seg.add_argument(
        "--force-threshold",
        action="store_true",
        help="Threshold the volume as HU data even if all values are 0/1.",
    )

    comp = parser.add_argument_group("component filtering")
    comp.add_argument(
        "--min-component-mm3",
        type=float,
        default=None,
        help=(
            "Remove connected components smaller than this physical volume "
            "(default: 1.0 for NIfTI; auto-guarded for small micro-CT samples)."
        ),
    )
    comp.add_argument(
        "--min-component-voxels",
        type=int,
        default=None,
        help="Override the component size criterion with a voxel count.",
    )
    comp.add_argument(
        "--keep-largest",
        type=int,
        default=None,
        metavar="K",
        help="Retain only the K largest connected components.",
    )
    comp.add_argument(
        "--keep-smallest",
        type=int,
        default=None,
        metavar="K",
        help="Retain only the K smallest surviving connected components (low-RAM option).",
    )
    comp.add_argument(
        "--component-id",
        nargs="+",
        type=int,
        default=None,
        metavar="ID",
        help="Select specific 1-based component rank(s) from --list-components (-1 = smallest).",
    )
    comp.add_argument(
        "--list-components",
        action="store_true",
        help="List surviving connected components (size, volume, mm extents) and exit.",
    )
    comp.add_argument(
        "--export-sponge",
        action="store_true",
        help="Also export a second binary STL containing only the trabecular sponge core.",
    )
    comp.add_argument(
        "--cortical-thickness-mm",
        type=float,
        default=1.0,
        help="Outer cortical wall thickness (mm) to peel off for --export-sponge.",
    )
    comp.add_argument(
        "--sponge-output",
        type=Path,
        default=None,
        help="Output path for the sponge-only STL (default: <output>_sponge.stl).",
    )
    comp.add_argument(
        "--no-component-filter",
        action="store_true",
        help="Disable speckle removal (keeps every connected component).",
    )
    comp.add_argument(
        "--fill-holes",
        action="store_true",
        help="Fill enclosed background cavities in the mask (off by default: it changes anatomy).",
    )

    mesh = parser.add_argument_group("mesh")
    mesh.add_argument(
        "--taubin-iterations",
        type=int,
        default=0,
        help="Light Taubin smoothing passes; 0 keeps the raw marching-cubes surface.",
    )
    mesh.add_argument(
        "--target-faces",
        type=int,
        default=None,
        help="Target triangle count for optional QEM decimation (fast_simplification).",
    )
    mesh.add_argument(
        "--decimate-ratio",
        type=float,
        default=None,
        help="Fraction of faces to keep for QEM decimation in (0, 1) (fast_simplification).",
    )
    mesh.add_argument(
        "--repair-manifold",
        action="store_true",
        help="Run pymeshfix manifold/watertight repair (preserves nesting parity).",
    )
    mesh.add_argument(
        "--check-self-intersections",
        action="store_true",
        help="Run optional self-intersection check if a backend (e.g. python-fcl) is installed.",
    )
    mesh.add_argument(
        "--origin-to-zero",
        action="store_true",
        help="Shift mesh min bounds to (0, 0, 0) before STL export (shift recorded in JSON).",
    )
    mesh.add_argument(
        "--no-repair",
        action="store_true",
        help="Do not attempt trimesh hole filling on a non-watertight surface.",
    )
    mesh.add_argument(
        "--allow-open-surface",
        action="store_true",
        help="Write the STL even if it is not watertight (reported honestly).",
    )

    qc = parser.add_argument_group("quality control")
    qc.add_argument(
        "--qc-dir",
        type=Path,
        default=None,
        help="Export orthogonal PNG QC previews with red mask contours to this directory.",
    )
    qc.add_argument(
        "--qc-only",
        action="store_true",
        help="Exit cleanly after generating QC previews (skips marching cubes / STL export).",
    )
    qc.add_argument(
        "--fast-verify",
        action="store_true",
        help="Stream-verify exported STL without full re-imported edge topology audit.",
    )

    out = parser.add_argument_group("output")
    out.add_argument("--save-mask", type=Path, default=None, help="Also save the cleaned mask.")
    out.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="Provenance/quality JSON path (default: <output>_metadata.json).",
    )
    out.add_argument("--quiet", action="store_true", help="Suppress the console summary.")
    return parser


def _launched_from_explorer() -> bool:
    """Return True when running in a standalone Windows console (e.g. double-click).

    ``GetConsoleProcessList`` returns 1 when this process owns the console
    window (launched by double-click or drag-and-drop in Explorer), and > 1
    when invoked from an existing terminal such as PowerShell or cmd.exe.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        arr = (ctypes.c_uint32 * 4)()
        count = ctypes.windll.kernel32.GetConsoleProcessList(arr, 4)
        return int(count) == 1
    except Exception:
        return False


def _default_output_beside(input_path: Path) -> Path:
    """Return ``<stem>_clean.stl`` beside ``input_path``."""
    if input_path.is_dir():
        return input_path.parent / f"{input_path.name}_clean.stl"
    name = input_path.name
    for suffix in (".nii.gz", ".nii", ".tiff", ".tif"):
        if name.lower().endswith(suffix):
            stem = name[: -len(suffix)]
            return input_path.with_name(f"{stem}_clean.stl")
    return input_path.with_name(f"{input_path.stem}_clean.stl")


def _pick_input_file_dialog() -> Path | None:
    """Open a native picker for a NIfTI/multi-page TIFF file or TIFF directory."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        pick_dir = messagebox.askyesno(
            "Select Input Type",
            "Do you want to select a folder of micro-CT TIFF slices?\n\n"
            "Yes = TIFF slice folder\n"
            "No  = Single file (.nii / .nii.gz / multi-page .tif)",
        )
        if pick_dir:
            selected = filedialog.askdirectory(title="Select Micro-CT TIFF Slice Folder")
        else:
            selected = filedialog.askopenfilename(
                title="Select CT/Mask NIfTI or Multi-Page TIFF Volume",
                filetypes=[
                    ("Medical volumes", "*.nii *.nii.gz *.tif *.tiff"),
                    ("NIfTI volumes", "*.nii *.nii.gz"),
                    ("TIFF stacks", "*.tif *.tiff"),
                    ("All files", "*.*"),
                ],
            )
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        return None


def _interactive_argv() -> list[str] | None:
    """Prompt the user interactively when the executable is launched with no args."""
    print("=" * 62)
    print(f"BONE CT / MICRO-CT / MASK -> BINARY STL (v{__version__})")
    print("=" * 62)
    print("Tip: you can also drag & drop a .nii/.nii.gz/.tif file or TIFF folder")
    print("     onto this exe, or run from a terminal with --help for all flags.\n")

    chosen = _pick_input_file_dialog()
    if chosen is None:
        raw_path = (
            input("Path to .nii/.nii.gz/.tif file or TIFF folder (empty to cancel): ")
            .strip()
            .strip('"')
        )
        if not raw_path:
            return None
        chosen = Path(raw_path)

    print(f"Selected input : {chosen}")
    default_out = _default_output_beside(chosen)
    raw_out = input(f"Output STL [{default_out}]: ").strip().strip('"')
    output = Path(raw_out) if raw_out else default_out

    argv: list[str] = [str(chosen), "-o", str(output)]

    if _is_tiff_input(chosen):
        detected = detect_voxel_size_um(chosen)
        default_vs = f"{detected[0]:g} {detected[1]:g} {detected[2]:g}" if detected else ""
        prompt_vs = (
            f"Voxel size in um (1 isotropic or 3 floats) [{default_vs}]: "
            if default_vs
            else "Voxel size in um (1 isotropic or 3 floats, required): "
        )
        raw_vs = input(prompt_vs).strip()
        if raw_vs:
            argv.extend(["--voxel-size-um", *raw_vs.split()])

        raw_ds = input("Downsample factor (1 = full res, e.g. 2 or '2 2 2') [1]: ").strip()
        if raw_ds:
            argv.extend(["--downsample", *raw_ds.split()])

        raw_thr = input("Threshold ('otsu', 'multi-otsu', or numeric min) [otsu]: ").strip()
        if raw_thr.lower() == "multi-otsu":
            argv.append("--multi-otsu")
        elif not raw_thr or raw_thr.lower() == "otsu":
            argv.append("--otsu")
        else:
            argv.extend(["--threshold-min", raw_thr])

        raw_faces = input("Target faces for QEM decimation (empty = keep all): ").strip()
        if raw_faces:
            argv.extend(["--target-faces", raw_faces])
    else:
        raw_hu = input(
            "HU threshold (ignored if binary mask; e.g. 200, 300, or 'otsu') [200]: "
        ).strip()
        if raw_hu.lower() == "otsu":
            argv.append("--otsu")
        elif raw_hu:
            argv.extend(["--hu-min", raw_hu])

        raw_comp = input("Min component volume in mm^3 (0 to keep all) [1.0]: ").strip()
        if raw_comp:
            argv.extend(["--min-component-mm3", raw_comp])

    raw_smooth = input("Taubin smoothing iterations (0 = raw, e.g. 2-5 light) [0]: ").strip()
    if raw_smooth:
        argv.extend(["--taubin-iterations", raw_smooth])

    print()
    return argv


def _save_nifti_array(
    array: np.ndarray,
    affine: np.ndarray,
    path: Path,
    *,
    header: Any = None,
) -> None:
    """Save a 3-D array as NIfTI preserving exact dtype and affine."""
    _require(nib is not None, f"nibabel is required to save {path} (pip install nibabel).")
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(array, affine, header)
    image.set_data_dtype(array.dtype)
    nib.save(image, str(path))


def _save_mask_output(
    mask: np.ndarray,
    geometry: VolumeGeometry,
    save_path: Path,
    *,
    nifti_header: Any = None,
) -> None:
    """Save cleaned boolean mask as NIfTI or compressed multi-page TIFF."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = mask.astype(np.uint8)
    if save_path.suffix.lower() in TIFF_SUFFIXES:
        _require(
            tifffile is not None,
            "tifffile is required to save a TIFF mask (pip install tifffile).",
        )
        tifffile.imwrite(str(save_path), mask_u8, compression="zlib")
    else:
        _save_nifti_array(mask_u8, geometry.affine, save_path, header=nifti_header)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the full reconstruction workflow and return a process exit code."""
    interactive_session = argv is None and _launched_from_explorer()
    effective_argv: Sequence[str] | None = argv

    if argv is None and len(sys.argv) <= 1:
        if not (sys.stdin and sys.stdin.isatty()):
            build_parser().print_help()
            return 1
        chosen_argv = _interactive_argv()
        if chosen_argv is None:
            return 0
        effective_argv = chosen_argv
    elif (
        argv is None
        and interactive_session
        and len(sys.argv) == 2
        and not sys.argv[1].startswith("-")
    ):
        dropped = Path(sys.argv[1])
        effective_argv = [str(dropped), "-o", str(_default_output_beside(dropped))]

    exit_code = _run_cli(effective_argv)
    if interactive_session:
        with contextlib.suppress(EOFError):
            input("\nPress Enter to close...")
    return exit_code


def _run_cli(argv: Sequence[str] | None) -> int:
    """Parse CLI arguments and execute the reconstruction pipeline."""
    args = build_parser().parse_args(argv)
    started = datetime.now(UTC)

    try:
        is_tiff = _is_tiff_input(args.input)
        nifti_header: Any = None
        preprocessing_report: dict[str, Any] | None = None
        slice_consistency: dict[str, Any] | None = None

        if is_tiff:
            _require(
                not (args.roi is not None and args.z_range is not None),
                "Specify only one of --roi or --z-range.",
            )
            voxel_size_um = _parse_voxel_size_um(args.voxel_size_um)
            if voxel_size_um is None:
                voxel_size_um = detect_voxel_size_um(args.input)
                if voxel_size_um is None:
                    raise ReconstructionError(
                        "Could not auto-detect voxel size from TIFF tags or scanner log files. "
                        "Provide --voxel-size-um (1 isotropic value or 3 values: dx dy dz)."
                    )
            elif not args.quiet:
                print(
                    f"Using CLI voxel size: dx={voxel_size_um[0]:.4f} um, "
                    f"dy={voxel_size_um[1]:.4f} um, dz={voxel_size_um[2]:.4f} um"
                )

            downsample = _parse_downsample(args.downsample)
            roi_bounds: tuple[int, int, int, int, int, int] | None = None
            if args.roi is not None:
                roi_bounds = cast("tuple[int, int, int, int, int, int]", tuple(args.roi))
            elif args.z_range is not None:
                # Inspect raw H/W from the stack lazily inside load_tiff_stack if needed;
                # resolve full H/W cleanly right here.
                _require(
                    tifffile is not None,
                    "tifffile is required to load TIFF micro-CT inputs (pip install tifffile).",
                )
                if args.input.is_dir():
                    cands = sorted(
                        (
                            p
                            for p in args.input.glob(args.pattern)
                            if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES
                        ),
                        key=_natural_sort_key,
                    )
                    _require(bool(cands), f"No TIFF files found in {args.input}.")
                    hdr = None
                    for c in cands[:10]:
                        hdr = _inspect_tiff_slice_header(c)
                        if hdr is not None:
                            break
                    _require(hdr is not None, f"Cannot read TIFF dimensions in {args.input}.")
                    assert hdr is not None
                    raw_h, raw_w = hdr[0]
                else:
                    with tifffile.TiffFile(str(args.input)) as tif:
                        s_shape = tif.series[0].shape
                        raw_h, raw_w = int(s_shape[1]), int(s_shape[2])
                roi_bounds = (int(args.z_range[0]), int(args.z_range[1]), 0, raw_h, 0, raw_w)

            data, geometry, header_info = load_tiff_stack(
                args.input,
                voxel_size_um=voxel_size_um,
                downsample=downsample,
                roi_bounds=roi_bounds,
                pattern=args.pattern,
                reverse_z=args.reverse_z,
                quiet=args.quiet,
            )
            slice_consistency = check_slice_consistency(data)

            if args.save_volume is not None:
                _save_nifti_array(data, geometry.affine, args.save_volume)

            work_data, preprocessing_report = preprocess_microct(
                data,
                median_size=int(args.denoise_median),
                gaussian_sigma=float(args.denoise_sigma),
                ring_removal=float(args.ring_removal),
                quiet=args.quiet,
            )

            thr_min = args.threshold_min
            thr_max = args.threshold_max if args.threshold_max is not None else args.hu_max
            mask, seg_summary = build_microct_mask(
                work_data,
                threshold_min=thr_min,
                threshold_max=thr_max,
                use_otsu=bool(args.otsu and not args.multi_otsu and not args.force_mask),
                use_multi_otsu=bool(args.multi_otsu and not args.force_mask),
                adaptive_block_size=int(args.adaptive_block_size),
                fov_margin_px=args.fov_margin_px,
                opening_iters=max(0, int(args.opening_iters)),
                closing_iters=max(0, int(args.closing_iters)),
                force_mask=bool(args.force_mask),
                label_id=args.label_id,
                quiet=args.quiet,
            )
            qc_volume = work_data
        else:
            data, geometry, header_info = load_nifti_volume(args.input)
            if args.save_volume is not None:
                _save_nifti_array(data, geometry.affine, args.save_volume)
            if nib is not None:
                nifti_header = nib.load(str(args.input)).header

            mask, seg_summary = build_bone_mask(
                data,
                force_mask=args.force_mask,
                force_threshold=args.force_threshold,
                label_id=args.label_id,
                hu_min=args.hu_min,
                hu_max=args.hu_max,
                use_otsu=args.otsu and not args.force_mask,
            )
            qc_volume = data

        border_clipped = _mask_touches_border(mask)
        seg_summary.border_clipped = border_clipped

        min_component_voxels = (
            1
            if args.no_component_filter
            else _component_size_voxels(
                args,
                geometry,
                is_tiff=is_tiff,
                raw_voxels=seg_summary.voxels_raw,
            )
        )
        if args.list_components:
            rows = describe_components(
                mask, geometry, min_size_voxels=min_component_voxels, max_rows=50
            )
            # Count total surviving components cleanly.
            lbls, n_comp, _b = _label_components(mask)
            cnts = np.bincount(lbls.ravel(), minlength=n_comp + 1)
            cnts[0] = 0
            total_surviving = int(np.count_nonzero(cnts >= max(1, min_component_voxels)))
            _print_components_table(rows, total_surviving)
            return 0

        cleaned_mask, seg_summary = remove_small_components(
            mask,
            min_size_voxels=min_component_voxels,
            keep_largest=args.keep_largest,
            keep_smallest=args.keep_smallest,
            component_ids=args.component_id,
            summary=seg_summary,
        )

        if args.fill_holes:
            filled = ndi.binary_fill_holes(cleaned_mask)
            seg_summary.filled_voxels = int(
                np.count_nonzero(filled) - np.count_nonzero(cleaned_mask)
            )
            cleaned_mask = filled

        _require(
            bool(cleaned_mask.any()),
            "All components were removed as speckle; lower --min-component-mm3 or adjust "
            "--keep-largest / --keep-smallest / --component-id.",
        )

        if args.save_mask is not None:
            _save_mask_output(cleaned_mask, geometry, args.save_mask, nifti_header=nifti_header)

        if args.qc_dir is not None:
            qc_files = export_qc_previews(qc_volume, cleaned_mask, args.qc_dir)
            if not args.quiet:
                print(f"Exported {len(qc_files)} QC preview image(s) to {args.qc_dir}")
        if args.qc_only:
            return 0

        # --- surface helper (shared by whole bone + optional sponge-only) -----
        area_tol = degenerate_area_tolerance(geometry.spacing_mm)
        shared_origin_shift: list[float] | None = None

        def _export_one_surface(
            target_mask: np.ndarray,
            out_stl: Path,
            out_json: Path,
            *,
            part_name: str,
            sponge_info: dict[str, Any] | None = None,
            forced_shift_mm: list[float] | None = None,
        ) -> tuple[MeshAudit, dict[str, Any], list[float] | None]:
            verts, tris = extract_mesh_index_space(target_mask, geometry)
            verts, tris, cleanup_rep = clean_mesh(
                verts,
                tris,
                taubin_iterations=max(0, int(args.taubin_iterations)),
                repair=not args.no_repair,
                area_tol=area_tol,
            )

            decim_rep: dict[str, Any] | None = None
            if (
                args.target_faces is not None
                or args.decimate_ratio is not None
                or args.repair_manifold
            ):
                verts, tris, decim_rep = decimate_and_repair_mesh(
                    verts,
                    tris,
                    target_faces=args.target_faces,
                    decimate_ratio=args.decimate_ratio,
                    repair_manifold=bool(args.repair_manifold),
                )

            part_audit = audit_mesh(
                verts,
                tris,
                area_tol=area_tol,
                check_self_intersections=bool(args.check_self_intersections),
            )
            tris, part_flipped = orient_outward(verts, tris, audit=part_audit)
            if part_flipped:
                part_audit.signed_volume_mm3 = -part_audit.signed_volume_mm3

            _require(part_audit.n_faces > 0, f"Mesh cleanup removed every triangle ({part_name}).")
            if not part_audit.outward_oriented:
                raise ReconstructionError(
                    f"Enclosed signed volume is not positive after orientation ({part_name}); "
                    "the surface is open or inverted and cannot be used for solid voxelisation."
                )

            if (
                part_audit.n_faces > FAST_VERIFY_SUGGEST_FACES
                and not args.fast_verify
                and not args.quiet
            ):
                print(
                    f"NOTE: {part_name} mesh has {part_audit.n_faces:,} faces; pass "
                    "--fast-verify if re-import verification uses too much RAM.",
                    file=sys.stderr,
                )

            used_shift: list[float] | None = None
            if forced_shift_mm is not None:
                shift_arr = np.asarray(forced_shift_mm, dtype=np.float64)
                verts = verts - shift_arr
                used_shift = list(forced_shift_mm)
                part_audit.bounds_min_mm = cast(
                    "tuple[float, float, float]",
                    tuple(float(v) for v in (np.asarray(part_audit.bounds_min_mm) - shift_arr)),
                )
                part_audit.bounds_max_mm = cast(
                    "tuple[float, float, float]",
                    tuple(float(v) for v in (np.asarray(part_audit.bounds_max_mm) - shift_arr)),
                )
            elif args.origin_to_zero:
                shift_arr = verts.min(axis=0).copy()
                verts = verts - shift_arr
                used_shift = [float(v) for v in shift_arr]
                part_audit.bounds_min_mm = cast(
                    "tuple[float, float, float]",
                    tuple(float(v) for v in (np.asarray(part_audit.bounds_min_mm) - shift_arr)),
                )
                part_audit.bounds_max_mm = cast(
                    "tuple[float, float, float]",
                    tuple(float(v) for v in (np.asarray(part_audit.bounds_max_mm) - shift_arr)),
                )

            write_binary_stl(out_stl, verts, tris)
            part_ver = verify_binary_stl(
                out_stl,
                verts,
                fast_verify=bool(args.fast_verify),
                area_tol=area_tol,
            )

            tm_wt: bool | None = None
            if trimesh is not None:
                try:
                    tm_wt = bool(
                        trimesh.Trimesh(vertices=verts, faces=tris, process=False).is_watertight
                    )
                except Exception:
                    tm_wt = None

            source_payload: dict[str, Any] = {
                "sha256": _compute_source_digest(args.input, pattern=args.pattern),
                "header": header_info,
            }
            if slice_consistency is not None:
                source_payload["slice_consistency"] = slice_consistency

            seg_payload: dict[str, Any] = {
                "mode": seg_summary.mode,
                "part": part_name,
                "label_id": seg_summary.label_id,
                "hu_min": seg_summary.hu_min,
                "hu_max": seg_summary.hu_max,
                "threshold_source": seg_summary.threshold_source,
                "voxels_raw": seg_summary.voxels_raw,
                "voxels_after_component_filter": seg_summary.voxels_after_components,
                "components_total": seg_summary.components_total,
                "components_kept": seg_summary.components_kept,
                "components_removed": seg_summary.components_removed,
                "voxels_removed_by_filter": seg_summary.voxels_removed,
                "min_component_voxels": min_component_voxels,
                "min_component_mm3": float(min_component_voxels * geometry.voxel_volume_mm3),
                "hole_filled_voxels": seg_summary.filled_voxels,
                "mask_touches_fov_border": border_clipped,
                "cc_backend": seg_summary.cc_backend,
                "keep_largest": seg_summary.keep_largest,
                "keep_smallest": seg_summary.keep_smallest,
                "component_ids": seg_summary.component_ids,
            }
            if is_tiff:
                seg_payload.update(
                    {
                        "fov_margin_px": seg_summary.fov_margin_px,
                        "opening_iters": seg_summary.opening_iters,
                        "closing_iters": seg_summary.closing_iters,
                        "adaptive_block_size": seg_summary.adaptive_block_size,
                    }
                )
            if sponge_info is not None:
                seg_payload["sponge_extraction"] = sponge_info

            recon_payload: dict[str, Any] = {
                "algorithm": "skimage.measure.marching_cubes (lewiner, uint8 index space + affine)",
                "iso_level": BINARY_MC_ISO_LEVEL,
                "nominal_iso_level": MASK_ISO_LEVEL,
                "saddle_tie_break": "0.5 - 1e-5 (26-connected, avoids Lewiner binary duplicates)",
                "zero_padding_voxels": 1,
                "spacing_applied_once": True,
                "cleanup": cleanup_rep,
                "winding_flipped_to_outward": bool(part_flipped),
                "degenerate_double_area_tolerance": area_tol,
            }
            if preprocessing_report is not None:
                recon_payload["preprocessing"] = preprocessing_report
            if decim_rep is not None:
                recon_payload["decimation_and_repair"] = decim_rep

            export_payload: dict[str, Any] = {"binary_stl": str(out_stl.name)}
            if used_shift is not None:
                export_payload["origin_shift_mm"] = used_shift

            part_report: dict[str, Any] = {
                "schema": "bone_to_stl/quality_report/1",
                "generated_utc": started.isoformat(timespec="seconds"),
                "software": _package_versions(
                    [
                        "numpy",
                        "nibabel",
                        "scikit-image",
                        "scipy",
                        "trimesh",
                        "tifffile",
                        "imagecodecs",
                        "connected-components-3d",
                        "fast-simplification",
                        "pymeshfix",
                        "matplotlib",
                    ]
                ),
                "units": "millimetre",
                "coordinate_system": geometry.space,
                "source": source_payload,
                "segmentation": seg_payload,
                "reconstruction": recon_payload,
                "geometry": part_audit.as_dict(),
                "trimesh_cross_check_watertight": tm_wt,
                "stl_verification": part_ver,
                "export": export_payload,
                "limitations": [
                    (
                        "Automated thresholding and reconstruction require human review; "
                        "this output is not clinically validated."
                    ),
                    (
                        "Smoothing or decimation (if enabled) modifies the surface; compare "
                        "against the raw marching-cubes mesh for the intended use."
                    ),
                ],
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(
                json.dumps(part_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if not args.quiet:
                _print_summary(
                    input_path=args.input,
                    output=out_stl,
                    geometry=geometry,
                    seg=seg_summary,
                    min_component_voxels=min_component_voxels,
                    audit=part_audit,
                    verification=part_ver,
                    trimesh_watertight=tm_wt,
                    flipped=part_flipped,
                    json_path=out_json,
                )
            return part_audit, part_ver, used_shift

        # --- 1) Export whole bone -------------------------------------------
        output = args.output
        json_path = args.json_path or output.with_name(f"{output.stem}_metadata.json")
        audit, _verification, shared_origin_shift = _export_one_surface(
            cleaned_mask,
            output,
            json_path,
            part_name="whole_bone",
        )
        all_watertight = audit.watertight

        # --- 2) Optionally export trabecular sponge core only ---------------
        if args.export_sponge:
            sponge_mask, sponge_info = extract_trabecular_sponge_mask(
                cleaned_mask,
                geometry,
                cortical_thickness_mm=float(args.cortical_thickness_mm),
                quiet=args.quiet,
            )
            sponge_stl = args.sponge_output or output.with_name(f"{output.stem}_sponge.stl")
            sponge_json = sponge_stl.with_name(f"{sponge_stl.stem}_metadata.json")
            if not args.quiet:
                print(
                    f"\nExporting sponge-only model -> {sponge_stl.name} "
                    f"(cortical peel={args.cortical_thickness_mm:g} mm, "
                    f"BV/TV~{sponge_info['sponge_volume_fraction_bv_tv']:.3f})"
                )
            sponge_audit, _sponge_ver, _ = _export_one_surface(
                sponge_mask,
                sponge_stl,
                sponge_json,
                part_name="trabecular_sponge_only",
                sponge_info=sponge_info,
                forced_shift_mm=shared_origin_shift,
            )
            all_watertight = all_watertight and sponge_audit.watertight

        if not all_watertight and not args.allow_open_surface:
            print(
                "ERROR: the exported surface is not watertight "
                f"({audit.boundary_edges} boundary edges, "
                f"{audit.non_manifold_edges} non-manifold edges). "
                "Octree inside/outside tests will be unreliable; inspect the FOV border "
                "and the threshold, or pass --allow-open-surface to accept it.",
                file=sys.stderr,
            )
            return 2
        return 0

    except ReconstructionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except MemoryError:
        print(
            "ERROR: out of memory; reduce the volume (--downsample / --roi) before reconstruction.",
            file=sys.stderr,
        )
        return 1


def _print_summary(
    *,
    input_path: Path,
    output: Path,
    geometry: VolumeGeometry,
    seg: SegmentationSummary,
    min_component_voxels: int,
    audit: MeshAudit,
    verification: dict[str, Any],
    trimesh_watertight: bool | None,
    flipped: bool,
    json_path: Path,
) -> None:
    """Print the concise human-readable summary required by the pipeline."""
    dx, dy, dz = geometry.spacing_mm
    size_mb = output.stat().st_size / (1024 * 1024)
    theo_watertight = audit.watertight
    cross = "n/a" if trimesh_watertight is None else ("YES" if trimesh_watertight else "NO")
    upper = "+inf" if seg.hu_max is None else f"{seg.hu_max:g}"
    watertight_text = "YES" if theo_watertight else "NO"
    winding_text = "consistent" if audit.winding_consistent else "INCONSISTENT"
    direction_text = "outward" if audit.outward_oriented else "inward"
    flipped_text = " (flipped)" if flipped else ""

    lines: list[str] = [
        "=" * 62,
        "BONE -> BINARY STL SUMMARY",
        "=" * 62,
        f"Input file                : {input_path.name}",
        f"Input shape (i, j, k)     : {geometry.shape}",
        f"Voxel spacing (mm)        : dx={_fmt(dx)}  dy={_fmt(dy)}  dz={_fmt(dz)}",
        f"Voxel volume (mm^3)       : {_fmt(geometry.voxel_volume_mm3, 4)}",
        f"Segmentation mode         : {seg.mode}",
    ]
    if seg.mode.startswith("HU"):
        lines.append(
            f"HU range used             : [{seg.hu_min:g}, {upper})  ({seg.threshold_source})"
        )
    elif seg.mode.startswith("micro-CT") and seg.hu_min is not None:
        lines.append(
            f"Threshold used            : [{seg.hu_min:g}, {upper})  ({seg.threshold_source})"
        )
    if seg.border_clipped:
        lines.append("WARNING                   : mask touches the volume border (surface clipped)")

    components_line = (
        f"Components removed        : {seg.components_removed} "
        f"(kept {seg.components_kept}, {seg.voxels_removed:,} voxels, "
        f"min {min_component_voxels} vox)"
    )
    watertight_line = (
        f"Watertight (edge audit)   : {watertight_text}  "
        f"(boundary={audit.boundary_edges}, non-manifold={audit.non_manifold_edges}, "
        f"pinch_v={audit.non_manifold_vertices})"
    )
    winding_line = f"Winding                   : {winding_text}, {direction_text}{flipped_text}"
    bbox_line = (
        f"Bounding box (mm)         : X={_fmt(audit.extents_mm[0])}  "
        f"Y={_fmt(audit.extents_mm[1])}  Z={_fmt(audit.extents_mm[2])}"
    )
    bbox_min_line = (
        f"Bounding box min (mm)     : ({_fmt(audit.bounds_min_mm[0])}, "
        f"{_fmt(audit.bounds_min_mm[1])}, {_fmt(audit.bounds_min_mm[2])})"
    )
    verified_line = (
        f"STL re-import verified    : triangles={verification['declared_triangles']:,}, "
        f"bounds_match={verification['bounds_match_source_mesh']} "
        f"({verification.get('verify_mode', 'full')})"
    )

    lines += [
        f"Foreground voxels         : {seg.voxels_raw:,} -> {seg.voxels_after_components:,}",
        components_line,
        f"Output STL                : {output.name}  ({_fmt(size_mb, 2)} MB)",
        f"Vertices / faces          : {audit.n_vertices:,} / {audit.n_faces:,}",
        watertight_line,
        f"Watertight (trimesh)      : {cross}",
        winding_line,
        f"Enclosed volume (mm^3)    : {_fmt(audit.signed_volume_mm3, 3)}",
        f"Surface area (mm^2)       : {_fmt(audit.surface_area_mm2, 3)}",
        bbox_line,
        bbox_min_line,
        f"Degenerate / duplicate    : {audit.degenerate_faces} / {audit.duplicate_faces}",
        verified_line,
        f"Metadata JSON             : {json_path.name}",
        "=" * 62,
    ]
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
