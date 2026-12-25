"""End-to-end tests of the NIfTI -> binary STL pipeline on synthetic volumes.

Every case uses an analytically known geometry so the reconstructed dimensions
can be checked in millimetres rather than only "looking plausible".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

nib = pytest.importorskip("nibabel", reason="nibabel is required for NIfTI tests")

from bone_to_stl import main  # noqa: E402  (import after the optional-dependency guard)


def _write_nifti(
    path: Path,
    data: np.ndarray,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_deg: float = 0.0,
    units: str = "mm",
    scale: float = 1.0,
) -> None:
    """Write a synthetic volume with a controlled voxel-to-millimetre affine.

    Args:
        path: Destination ``.nii.gz`` path.
        data: 3-D array in ``(i, j, k)`` index order.
        spacing: Voxel size in millimetres.
        origin: Translation of the voxel origin in millimetres.
        rotation_deg: Rotation about the S axis (oblique acquisition).
        units: NIfTI spatial unit string.
        scale: Extra divisor applied to the affine (used to test metre headers).
    """
    theta = np.deg2rad(rotation_deg)
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag(spacing) / scale
    affine[:3, 3] = np.asarray(origin) / scale

    image = nib.Nifti1Image(np.ascontiguousarray(data), affine)
    image.header.set_xyzt_units(units)
    image.header["pixdim"][1:4] = np.asarray(spacing) / scale
    image.set_data_dtype(data.dtype)
    nib.save(image, str(path))


def _model_stem(volume: Path) -> str:
    """Return the output stem the CLI derives from an input volume name.

    ``Path.stem`` only strips ``.gz`` for ``.nii.gz`` inputs, so the double
    suffix is removed explicitly here to mirror the expected naming.

    Args:
        volume: Input volume path.

    Returns:
        The base name used for the ``*.stl`` and ``*_metadata.json`` outputs.
    """
    name = volume.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)] + "_model"
    return volume.stem + "_model"


def _run(tmp_path: Path, volume: Path, *extra: str) -> int:
    """Run the CLI for one volume and return the exit code."""
    output = tmp_path / f"{_model_stem(volume)}.stl"
    argv = [str(volume), "-o", str(output), *extra]
    code = main(argv)
    assert output.is_file(), "the STL output must exist"
    return code


def _report(tmp_path: Path, volume: Path) -> dict[str, Any]:
    """Load the provenance/quality JSON written next to an output STL."""
    path = tmp_path / f"{_model_stem(volume)}_metadata.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return cast("dict[str, Any]", payload)


def test_cube_mask_has_exact_millimetre_dimensions(tmp_path: Path) -> None:
    """An 11-voxel cube with 1 mm isotropic voxels must be 11 mm and 1331 mm^3."""
    data = np.zeros((31, 31, 31), dtype=np.uint8)
    data[10:21, 10:21, 10:21] = 1  # 11 voxel centres per axis
    volume = tmp_path / "cube.nii.gz"
    _write_nifti(volume, data)

    assert _run(tmp_path, volume, "--min-component-mm3", "0", "--quiet") == 0

    geometry = _report(tmp_path, volume)["geometry"]

    assert geometry["watertight"] is True
    assert geometry["outward_oriented"] is True
    assert geometry["extents_mm"] == pytest.approx([11.0, 11.0, 11.0], abs=1e-4)
    # Marching cubes bevels the corners and edges of a voxel box, so volume and
    # area come out a few percent below the nominal 11 mm cube values. The
    # bounding box (the Octree-relevant quantity) stays exact.
    assert geometry["signed_volume_mm3"] == pytest.approx(11.0**3, rel=0.02)
    assert geometry["surface_area_mm2"] == pytest.approx(6 * 11.0**2, rel=0.06)


def test_anisotropic_spacing_is_applied_once(tmp_path: Path) -> None:
    """Anisotropic voxels must be scaled by the affine only, never twice."""
    data = np.zeros((40, 20, 12), dtype=np.uint8)
    data[5:15, 5:15, 3:9] = 1
    # A block of n voxel centres spans n * spacing with an iso-surface at level
    # 0.5: 10 * 0.5 = 5.0 mm, 10 * 0.7 = 7.0 mm, 6 * 2.5 = 15.0 mm.
    volume = tmp_path / "aniso.nii.gz"
    _write_nifti(volume, data, spacing=(0.5, 0.7, 2.5))

    assert _run(tmp_path, volume, "--min-component-mm3", "0", "--quiet") == 0

    geometry = _report(tmp_path, volume)["geometry"]
    extents = geometry["extents_mm"]

    assert extents == pytest.approx([5.0, 7.0, 15.0], abs=1e-3)
    assert geometry["signed_volume_mm3"] == pytest.approx(5.0 * 7.0 * 15.0, rel=0.03)


def test_non_zero_origin_and_oblique_affine_are_preserved(tmp_path: Path) -> None:
    """The bounding box minimum must follow the affine translation and rotation."""
    data = np.zeros((24, 24, 24), dtype=np.uint8)
    data[8:16, 8:16, 8:16] = 1  # 9 voxel centres -> 9 mm edge length
    volume = tmp_path / "oblique.nii.gz"
    _write_nifti(
        volume,
        data,
        spacing=(1.0, 1.0, 1.0),
        origin=(-50.0, 20.0, 30.0),
        rotation_deg=20.0,
    )

    assert _run(tmp_path, volume, "--min-component-mm3", "0", "--quiet") == 0

    geometry = _report(tmp_path, volume)["geometry"]
    bounds_min = np.asarray(geometry["bounds_min_mm"])

    # The iso-surface lies half a voxel outside the outermost voxel centres, so
    # the expected box spans indices 7.5 .. 15.5 before the affine is applied.
    theta = np.deg2rad(20.0)
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    corners = np.array([[i, j, k] for i in (7.5, 15.5) for j in (7.5, 15.5) for k in (7.5, 15.5)])
    expected = corners @ rotation.T + np.array([-50.0, 20.0, 30.0])
    # Corner/edge bevels of marching cubes pull the extreme vertices inwards by
    # well under one voxel; the orientation itself must match exactly.
    np.testing.assert_allclose(bounds_min, expected.min(axis=0), atol=0.35)

    expected_extent = (expected.max(axis=0) - expected.min(axis=0))[0]
    assert geometry["extents_mm"][0] == pytest.approx(expected_extent, abs=0.35)
    assert geometry["signed_volume_mm3"] == pytest.approx(8.0**3, rel=0.03)


def test_metre_header_is_converted_to_millimetres(tmp_path: Path) -> None:
    """A volume whose header is in metres must produce an identical mm model."""
    data = np.zeros((24, 24, 24), dtype=np.uint8)
    data[8:17, 8:17, 8:17] = 1

    mm_volume = tmp_path / "mm.nii.gz"
    _write_nifti(mm_volume, data, spacing=(1.0, 1.0, 1.0))
    m_volume = tmp_path / "m.nii.gz"
    _write_nifti(m_volume, data, spacing=(1.0, 1.0, 1.0), units="meter", scale=1000.0)

    assert _run(tmp_path, mm_volume, "--min-component-mm3", "0", "--quiet") == 0
    assert _run(tmp_path, m_volume, "--min-component-mm3", "0", "--quiet") == 0

    mm_geometry = _report(tmp_path, mm_volume)["geometry"]
    m_geometry = _report(tmp_path, m_volume)["geometry"]

    np.testing.assert_allclose(m_geometry["extents_mm"], mm_geometry["extents_mm"], atol=1e-3)
    spacing_mm = _report(tmp_path, m_volume)["source"]["header"]["voxel_spacing_mm"]
    assert spacing_mm == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)


def test_speckle_removal_reports_components(tmp_path: Path) -> None:
    """Small disconnected blobs must be removed and counted."""
    data = np.zeros((30, 30, 30), dtype=np.uint8)
    data[10:20, 10:20, 10:20] = 1
    data[1:3, 1:3, 1:3] = 1  # 8 voxels
    data[28, 28, 28] = 1  # 1 voxel

    volume = tmp_path / "speckle.nii.gz"
    _write_nifti(volume, data)

    assert _run(tmp_path, volume, "--min-component-voxels", "20", "--quiet") == 0

    segmentation = _report(tmp_path, volume)["segmentation"]

    assert segmentation["components_total"] == 3
    assert segmentation["components_removed"] == 2
    assert segmentation["components_kept"] == 1
    assert segmentation["voxels_removed_by_filter"] == 9


def test_hu_thresholding_selects_cortical_bone(tmp_path: Path) -> None:
    """Only the high-HU shell must survive a 300 HU threshold."""
    data = np.full((32, 32, 32), -1000.0, dtype=np.float32)
    data[8:24, 8:24, 8:24] = 60.0
    shell = np.zeros_like(data, dtype=bool)
    shell[8:24, 8:24, 8:24] = True
    shell[11:21, 11:21, 11:21] = False
    data[shell] = 1200.0

    volume = tmp_path / "hu.nii.gz"
    _write_nifti(volume, data)

    assert _run(tmp_path, volume, "--hu-min", "300", "--min-component-mm3", "0", "--quiet") == 0

    report = _report(tmp_path, volume)
    segmentation = report["segmentation"]
    geometry = report["geometry"]

    assert segmentation["mode"] == "HU threshold"
    assert segmentation["hu_min"] == 300.0
    assert geometry["watertight"] is True
    # The shell spans 16 voxel centres outside and 10 inside: 16^3 - 10^3 mm^3.
    assert geometry["signed_volume_mm3"] == pytest.approx(16.0**3 - 10.0**3, rel=0.02)


def test_label_selection(tmp_path: Path) -> None:
    """Selecting a label must ignore the other labels."""
    data = np.zeros((30, 30, 30), dtype=np.uint8)
    data[5:15, 5:15, 5:15] = 1
    data[18:28, 18:28, 18:28] = 2

    volume = tmp_path / "labels.nii.gz"
    _write_nifti(volume, data)

    assert _run(tmp_path, volume, "--label-id", "2", "--min-component-mm3", "0", "--quiet") == 0

    report = _report(tmp_path, volume)
    segmentation = report["segmentation"]
    geometry = report["geometry"]

    assert segmentation["mode"] == "label mask"
    assert segmentation["label_id"] == 2
    assert geometry["extents_mm"][0] == pytest.approx(10.0, abs=1e-3)


def test_surface_touching_fov_border_stays_watertight(tmp_path: Path) -> None:
    """A mask clipped by the field of view must still produce a closed surface."""
    data = np.zeros((20, 20, 20), dtype=np.uint8)
    data[0:10, 0:10, 5:15] = 1  # touches two borders
    volume = tmp_path / "border.nii.gz"
    _write_nifti(volume, data)

    assert _run(tmp_path, volume, "--min-component-mm3", "0", "--quiet") == 0

    report = _report(tmp_path, volume)
    assert report["geometry"]["watertight"] is True
    assert report["segmentation"]["mask_touches_fov_border"] is True


def test_empty_mask_is_rejected(tmp_path: Path) -> None:
    """An empty segmentation must fail loudly with exit code 1."""
    data = np.zeros((16, 16, 16), dtype=np.uint8)
    volume = tmp_path / "empty.nii.gz"
    _write_nifti(volume, data)

    output = tmp_path / "empty.stl"
    assert main([str(volume), "-o", str(output), "--quiet"]) == 1
    assert not output.exists()


def test_taubin_smoothing_preserves_topology_and_scale(tmp_path: Path) -> None:
    """Light Taubin smoothing must keep the mesh watertight and nearly unshrunk."""
    data = np.zeros((40, 40, 40), dtype=np.uint8)
    ii, jj, kk = np.meshgrid(np.arange(40), np.arange(40), np.arange(40), indexing="ij")
    sphere = (ii - 19.5) ** 2 + (jj - 19.5) ** 2 + (kk - 19.5) ** 2 <= 12.0**2
    data[sphere] = 1
    volume = tmp_path / "sphere.nii.gz"
    _write_nifti(volume, data)

    assert _run(tmp_path, volume, "--min-component-mm3", "0", "--quiet") == 0
    raw_report = _report(tmp_path, volume)

    smooth_json = tmp_path / "smooth.json"
    assert (
        _run(
            tmp_path,
            volume,
            "--min-component-mm3",
            "0",
            "--taubin-iterations",
            "5",
            "-o",
            str(tmp_path / "sphere_smooth.stl"),
            "--json",
            str(smooth_json),
            "--quiet",
        )
        == 0
    )

    smooth_report = json.loads(smooth_json.read_text(encoding="utf-8"))
    assert smooth_report["geometry"]["watertight"] is True
    raw_volume = raw_report["geometry"]["signed_volume_mm3"]
    smooth_volume = smooth_report["geometry"]["signed_volume_mm3"]
    assert abs(smooth_volume - raw_volume) / raw_volume < 0.05
