"""Comprehensive test suite for upgraded bone_to_stl micro-CT TIFF & NIfTI pipeline."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

nib = pytest.importorskip("nibabel", reason="nibabel is required for NIfTI tests")
tifffile = pytest.importorskip("tifffile", reason="tifffile is required for TIFF tests")

import bone_to_stl as bts  # noqa: E402


def _write_nifti(
    path: Path,
    data: np.ndarray,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> None:
    affine = np.eye(4)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    image = nib.Nifti1Image(np.ascontiguousarray(data), affine)
    image.header.set_xyzt_units("mm")
    image.header["pixdim"][1:4] = spacing
    image.set_data_dtype(data.dtype)
    nib.save(image, str(path))


def _make_hollow_bone_volume(
    shape: tuple[int, int, int] = (40, 44, 48),
    *,
    dtype: np.dtype[Any] | type[Any] = np.uint16,
    outer_val: float = 50000.0,
    marrow_val: float = 12000.0,
    air_val: float = 0.0,
) -> tuple[np.ndarray, slice, slice, slice, slice, slice, slice]:
    """Create a 3-class hollow bone block with a strictly closed internal cavity."""
    vol = np.full(shape, air_val, dtype=dtype)
    oz = slice(8, 32)  # 24
    oy = slice(8, 36)  # 28
    ox = slice(8, 40)  # 32
    iz = slice(14, 26)  # 12
    iy = slice(14, 30)  # 16
    ix = slice(14, 34)  # 20
    vol[oz, oy, ox] = outer_val
    vol[iz, iy, ix] = marrow_val
    return vol, oz, oy, ox, iz, iy, ix


def _write_tiff_dir(folder: Path, volume: np.ndarray, prefix: str = "slice_") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for z in range(volume.shape[0]):
        tifffile.imwrite(str(folder / f"{prefix}{z}.tif"), volume[z])


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


# --- 1. NIfTI backward compatibility -----------------------------------------


def test_nifti_backward_compatibility_binary_and_hu(tmp_path: Path) -> None:
    # Binary mask
    mask = np.zeros((24, 24, 24), dtype=np.uint8)
    mask[6:18, 6:18, 6:18] = 1
    mask_path = tmp_path / "mask.nii.gz"
    _write_nifti(mask_path, mask)
    mask_stl = tmp_path / "mask_out.stl"
    assert bts.main([str(mask_path), "-o", str(mask_stl), "--quiet"]) == 0
    rep = _load_json(tmp_path / "mask_out_metadata.json")
    assert rep["schema"] == "bone_to_stl/quality_report/1"
    assert rep["geometry"]["watertight"] is True
    assert rep["geometry"]["extents_mm"] == pytest.approx([12.0, 12.0, 12.0], abs=1e-3)
    assert rep["stl_verification"]["verify_mode"] == "full"
    assert "non_manifold_vertices" in rep["geometry"]

    # HU threshold
    hu = np.full((28, 28, 28), -1000.0, dtype=np.float32)
    hu[7:21, 7:21, 7:21] = 800.0
    hu_path = tmp_path / "hu.nii.gz"
    _write_nifti(hu_path, hu)
    hu_stl = tmp_path / "hu_out.stl"
    assert bts.main([str(hu_path), "-o", str(hu_stl), "--hu-min", "200", "--quiet"]) == 0
    hu_rep = _load_json(tmp_path / "hu_out_metadata.json")
    assert hu_rep["segmentation"]["mode"] == "HU threshold"
    assert hu_rep["geometry"]["watertight"] is True


# --- 2. Hollow bone micro-CT TIFF (directory + multi-page) -------------------


@pytest.mark.parametrize("as_multipage", [False, True])
def test_microct_hollow_bone_preserves_internal_cavity(
    tmp_path: Path, as_multipage: bool
) -> None:
    vol, oz, oy, ox, iz, iy, ix = _make_hollow_bone_volume(dtype=np.uint16)
    voxel_um = 20.0
    sp_mm = voxel_um * 1e-3  # 0.02 mm

    if as_multipage:
        src = tmp_path / "hollow.tif"
        tifffile.imwrite(str(src), vol)
    else:
        src = tmp_path / "hollow_slices"
        _write_tiff_dir(src, vol)

    out_stl = tmp_path / "hollow.stl"
    code = bts.main(
        [
            str(src),
            "-o",
            str(out_stl),
            "--voxel-size-um",
            str(voxel_um),
            "--threshold-min",
            "30000",
            "--no-component-filter",
            "--quiet",
        ]
    )
    assert code == 0
    rep = _load_json(tmp_path / "hollow_metadata.json")
    geom = rep["geometry"]

    expected_ext_x = (ox.stop - ox.start) * sp_mm
    expected_ext_y = (oy.stop - oy.start) * sp_mm
    expected_ext_z = (oz.stop - oz.start) * sp_mm
    outer_vol = expected_ext_x * expected_ext_y * expected_ext_z
    inner_vol = (ix.stop - ix.start) * (iy.stop - iy.start) * (iz.stop - iz.start) * (sp_mm**3)
    expected_net_vol = outer_vol - inner_vol

    assert geom["watertight"] is True
    assert geom["outward_oriented"] is True
    assert geom["non_manifold_vertices"] == 0
    assert geom["extents_mm"] == pytest.approx(
        [expected_ext_x, expected_ext_y, expected_ext_z], abs=sp_mm * 0.1
    )
    assert geom["signed_volume_mm3"] == pytest.approx(expected_net_vol, rel=0.04)

    # Confirm coordinates live in positive octant [0, X] x [0, Y] x [0, Z].
    assert all(v >= 0.0 for v in geom["bounds_min_mm"])
    assert rep["source"]["header"]["affine_determinant"] > 0.0

    # Independently split shells (process=True welds STL triangle soup) and verify
    # outer > 0 and internal cavity < 0!
    loaded = bts.trimesh.load(str(out_stl), force="mesh", process=True)
    shells = loaded.split(only_watertight=False)
    assert len(shells) == 2
    vols = sorted(float(s.volume) for s in shells)
    assert vols[0] < 0.0, "Internal marrow cavity must have negative signed volume"
    assert vols[1] > 0.0, "Outer bone shell must have positive signed volume"
    assert vols[0] == pytest.approx(-inner_vol, rel=0.05)
    assert vols[1] == pytest.approx(outer_vol, rel=0.04)


# --- 3. Natural sorting, mismatched files & voxel-size detection -------------


def test_natural_sort_and_ignores_mismatched_aux_tiff(tmp_path: Path) -> None:
    folder = tmp_path / "scan"
    folder.mkdir()
    # Deliberately create 12 slices so lexicographic order puts slice_10 before slice_2.
    for z in range(12):
        arr = np.full((16, 18), z * 1000, dtype=np.uint16)
        tifffile.imwrite(str(folder / f"slice_{z}.tif"), arr)
    # Add mismatched auxiliary files (thumbnail + different dtype flat-field).
    tifffile.imwrite(str(folder / "thumb.tif"), np.zeros((8, 8), dtype=np.uint16))
    tifffile.imwrite(str(folder / "flatfield.tif"), np.zeros((16, 18), dtype=np.uint8))

    paths = [folder / "slice_10.tif", folder / "slice_2.tif", folder / "slice_1.tif"]
    assert [p.name for p in sorted(paths, key=bts._natural_sort_key)] == [
        "slice_1.tif",
        "slice_2.tif",
        "slice_10.tif",
    ]

    vol, geom, info = bts.load_tiff_stack(folder, voxel_size_um=(10.0, 10.0, 10.0), quiet=True)
    assert vol.shape == (12, 16, 18)
    assert vol.dtype == np.uint16
    assert info["files_ignored"] == 2
    assert geom.affine[0, 2] == pytest.approx(0.01)
    # Verify natural order strictly preserved (slice_2 is index 2, slice_10 is index 10).
    assert int(vol[2, 0, 0]) == 2000
    assert int(vol[10, 0, 0]) == 10000


def test_detect_voxel_size_from_skyscan_log_and_nikon_xtekct(tmp_path: Path) -> None:
    sky = tmp_path / "skyscan"
    sky.mkdir()
    (sky / "scan.log").write_text(
        "[Acquisition]\nImage Pixel Size (um)=17.25\nSlice Spacing (um)=20.5\n",
        encoding="utf-8",
    )
    assert bts.detect_voxel_size_um(sky) == pytest.approx((17.25, 17.25, 20.5))

    nikon = tmp_path / "nikon"
    nikon.mkdir()
    (nikon / "sample.xtekct").write_text(
        "[XTekCT]\nVoxelSizeX=0.015\nVoxelSizeY=0.015\nVoxelSizeZ=0.030\n",
        encoding="utf-8",
    )
    assert bts.detect_voxel_size_um(nikon) == pytest.approx((15.0, 15.0, 30.0))

    # Missing voxel size must fail cleanly in CLI.
    empty_tiff_dir = tmp_path / "no_meta"
    vol = np.zeros((4, 8, 8), dtype=np.uint8)
    vol[1:3, 2:6, 2:6] = 1
    _write_tiff_dir(empty_tiff_dir, vol)
    assert bts.main([str(empty_tiff_dir), "-o", str(tmp_path / "fail.stl"), "--quiet"]) == 1


# --- 4. Streaming downsampling, ROI cropping, reverse_z, native dtype --------


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float32])
def test_streaming_downsample_and_roi_preserve_mm_extents_and_dtype(
    tmp_path: Path, dtype: Any
) -> None:
    vol = np.zeros((24, 32, 40), dtype=dtype)
    val = 200 if dtype == np.uint8 else 2000
    vol[4:20, 8:24, 12:32] = val
    folder = tmp_path / f"ds_{np.dtype(dtype).name}"
    _write_tiff_dir(folder, vol)

    # Anisotropic downsample (kz=2, ky=4, kx=2) with ROI crop.
    loaded, geom, info = bts.load_tiff_stack(
        folder,
        voxel_size_um=(10.0, 10.0, 15.0),
        downsample=(2, 4, 2),
        roi_bounds=(2, 22, 4, 28, 8, 36),
        reverse_z=True,
        quiet=True,
    )
    assert loaded.dtype == np.dtype(dtype)
    assert loaded.shape == (10, 6, 14)
    assert info["voxel_spacing_xyz_mm"] == pytest.approx([0.02, 0.04, 0.03])
    assert info["reverse_z"] is True
    assert float(np.linalg.det(geom.affine[:3, :3])) > 0.0


def test_rgb_tiff_extracts_channel_zero(tmp_path: Path) -> None:
    folder = tmp_path / "rgb_scan"
    folder.mkdir()
    for z in range(6):
        rgb = np.zeros((12, 12, 3), dtype=np.uint8)
        rgb[3:9, 3:9, 0] = 200  # signal only in channel 0
        rgb[:, :, 1] = 10
        tifffile.imwrite(str(folder / f"rgb_{z}.tif"), rgb)

    vol, _geom, info = bts.load_tiff_stack(folder, voxel_size_um=(10.0, 10.0, 10.0), quiet=True)
    assert vol.shape == (6, 12, 12)
    assert info["rgb_channel_0_extracted"] is True
    assert int(vol[0, 5, 5]) == 200


# --- 5. Directory SHA-256, --save-mask, --save-volume ------------------------


def test_directory_digest_and_save_mask_and_volume_on_tiff(tmp_path: Path) -> None:
    vol, *_ = _make_hollow_bone_volume(shape=(20, 24, 24), dtype=np.uint16)
    folder = tmp_path / "tiff_save"
    _write_tiff_dir(folder, vol)

    d1 = bts._compute_source_digest(folder)
    d2 = bts._compute_source_digest(folder)
    assert d1 == d2
    assert len(d1) == 64

    out_stl = tmp_path / "saved.stl"
    save_vol = tmp_path / "cached_vol.nii.gz"
    save_mask_nii = tmp_path / "mask.nii.gz"
    save_mask_tif = tmp_path / "mask.tif"

    code = bts.main(
        [
            str(folder),
            "-o",
            str(out_stl),
            "--voxel-size-um",
            "50",
            "--threshold-min",
            "30000",
            "--save-volume",
            str(save_vol),
            "--save-mask",
            str(save_mask_nii),
            "--no-component-filter",
            "--quiet",
        ]
    )
    assert code == 0
    assert save_vol.is_file()
    assert save_mask_nii.is_file()

    cached = nib.load(str(save_vol))
    assert cached.get_fdata().shape == vol.shape
    mask_img = nib.load(str(save_mask_nii))
    assert np.asarray(mask_img.dataobj).dtype == np.uint8

    # Also test TIFF mask export.
    code2 = bts.main(
        [
            str(folder),
            "-o",
            str(tmp_path / "saved2.stl"),
            "--voxel-size-um",
            "50",
            "--otsu",
            "--save-mask",
            str(save_mask_tif),
            "--no-component-filter",
            "--quiet",
        ]
    )
    assert code2 == 0
    assert save_mask_tif.is_file()
    assert tifffile.imread(str(save_mask_tif)).shape == vol.shape


# --- 6. Preprocessing, micro-CT segmentation & slice consistency -------------


def test_microct_preprocessing_segmentation_and_consistency() -> None:
    vol, *_ = _make_hollow_bone_volume(shape=(24, 32, 32), dtype=np.uint16)
    # Test slice consistency detector flags a blank slice.
    noisy = vol.copy()
    noisy[12] = 0
    cons = bts.check_slice_consistency(noisy)
    assert cons["blank_slice_count"] >= 1

    # Preprocessing (median + gaussian + ring removal).
    prep, prep_rep = bts.preprocess_microct(
        vol, median_size=3, gaussian_sigma=0.5, ring_removal=3.0, quiet=True
    )
    assert prep_rep["applied"] is True
    assert prep.shape == vol.shape

    # Otsu (uint16 - must NOT use hardcoded -1000 assumption!).
    m_otsu, s_otsu = bts.build_microct_mask(vol, use_otsu=True, quiet=True)
    assert s_otsu.mode == "micro-CT Otsu threshold"
    assert m_otsu.any()

    # 3-class Multi-Otsu (air=0, marrow=12000, bone=50000): strict '>' keeps marrow out!
    m_mo, s_mo = bts.build_microct_mask(vol, use_multi_otsu=True, fov_margin_px=1, quiet=True)
    assert s_mo.mode == "micro-CT Multi-Otsu threshold"
    assert s_mo.hu_min is not None and 10000.0 <= s_mo.hu_min < 50000.0
    assert m_mo.any()
    assert not bool((m_mo & (vol == 12000)).any())

    # Adaptive thresholding + morphology.
    m_ad, s_ad = bts.build_microct_mask(
        vol,
        adaptive_block_size=7,
        threshold_min=20000.0,
        opening_iters=1,
        closing_iters=1,
        quiet=True,
    )
    assert s_ad.mode == "micro-CT adaptive threshold"
    assert m_ad.any()


def test_keep_largest_component_filter() -> None:
    mask = np.zeros((24, 24, 24), dtype=bool)
    mask[2:10, 2:10, 2:10] = True  # 512 vox
    mask[14:19, 14:19, 14:19] = True  # 125 vox
    mask[20:22, 2:4, 2:4] = True  # 8 vox
    cleaned, summary = bts.remove_small_components(mask, min_size_voxels=1, keep_largest=1)
    assert summary.components_total == 3
    assert summary.components_kept == 1
    assert summary.voxels_after_components == 512
    assert int(np.count_nonzero(cleaned)) == 512


# --- 7. Chunked STL write, full vs --fast-verify, --origin-to-zero -----------


def test_chunked_write_fast_verify_and_origin_to_zero(tmp_path: Path) -> None:
    v = np.array(
        [
            [100, 200, 300],
            [110, 200, 300],
            [110, 210, 300],
            [100, 210, 300],
            [100, 200, 310],
            [110, 200, 310],
            [110, 210, 310],
            [100, 210, 310],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    out = tmp_path / "chunked.stl"
    # Force multiple chunks with chunk_size=5.
    bts.write_binary_stl(out, v, f, chunk_size=5)
    assert out.stat().st_size == 84 + 12 * 50

    full = bts.verify_binary_stl(out, v, fast_verify=False)
    fast = bts.verify_binary_stl(out, v, fast_verify=True, chunk_size=4)
    assert full["verify_mode"] == "full"
    assert fast["verify_mode"] == "fast"
    assert full["bounds_match_source_mesh"] is True
    assert fast["bounds_match_source_mesh"] is True
    assert fast["streaming_stats"]["signed_volume_mm3"] == pytest.approx(1000.0, rel=1e-6)
    assert fast["reimported_audit"] is None

    # CLI --origin-to-zero and --fast-verify end-to-end.
    vol = np.zeros((20, 20, 20), dtype=np.uint8)
    vol[6:14, 6:14, 6:14] = 1
    nii = tmp_path / "offset.nii.gz"
    affine = np.eye(4)
    affine[:3, 3] = [500.0, 600.0, 700.0]
    nib.save(nib.Nifti1Image(vol, affine), str(nii))

    shifted_stl = tmp_path / "shifted.stl"
    assert (
        bts.main(
            [
                str(nii),
                "-o",
                str(shifted_stl),
                "--origin-to-zero",
                "--fast-verify",
                "--quiet",
            ]
        )
        == 0
    )
    rep = _load_json(tmp_path / "shifted_metadata.json")
    assert rep["geometry"]["bounds_min_mm"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert rep["export"]["origin_shift_mm"] == pytest.approx([505.5, 605.5, 705.5], abs=1e-4)
    assert rep["stl_verification"]["verify_mode"] == "fast"


# --- 8. welded_vertices bug fix & non-manifold pinch vertex detection --------


def test_clean_mesh_reports_correct_welded_vertices() -> None:
    # Build a valid cube with completely unshared (duplicated) vertices: 36 verts, 12 faces.
    base_v = np.array(
        [
            [0, 0, 0],
            [10, 0, 0],
            [10, 10, 0],
            [0, 10, 0],
            [0, 0, 10],
            [10, 0, 10],
            [10, 10, 10],
            [0, 10, 10],
        ],
        dtype=np.float64,
    )
    base_f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    unwelded_v = base_v[base_f].reshape(-1, 3)
    unwelded_f = np.arange(36, dtype=np.int64).reshape(12, 3)

    v_out, f_out, report = bts.clean_mesh(unwelded_v, unwelded_f, taubin_iterations=0, repair=False)
    assert v_out.shape[0] == 8
    assert f_out.shape[0] == 12
    # Must report 36 - 8 = 28 welded vertices (NOT 0 or face count delta!).
    assert report["welded_vertices"] == 28


def test_audit_detects_non_manifold_pinch_vertex() -> None:
    # Two tetrahedra sharing ONLY vertex 0 -> classic pinch / bowtie vertex.
    verts = np.array(
        [
            [0, 0, 0],  # shared pinch vertex
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, -1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # tet 1
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
            # tet 2
            [0, 5, 4],
            [0, 4, 6],
            [0, 6, 5],
            [4, 5, 6],
        ],
        dtype=np.int64,
    )
    audit = bts.audit_mesh(verts, faces)
    assert audit.boundary_edges == 0
    assert audit.non_manifold_edges == 0
    assert audit.non_manifold_vertices == 1


def test_enforce_nesting_parity_fixes_inverted_cavity() -> None:
    # Two nested cubes: outer (0..10) and inner (3..7), BOTH initially positive.
    def _cube(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        v = np.array(
            [
                [lo, lo, lo],
                [hi, lo, lo],
                [hi, hi, lo],
                [lo, hi, lo],
                [lo, lo, hi],
                [hi, lo, hi],
                [hi, hi, hi],
                [lo, hi, hi],
            ],
            dtype=np.float64,
        )
        f = np.array(
            [
                [0, 2, 1],
                [0, 3, 2],
                [4, 5, 6],
                [4, 6, 7],
                [0, 1, 5],
                [0, 5, 4],
                [1, 2, 6],
                [1, 6, 5],
                [2, 3, 7],
                [2, 7, 6],
                [3, 0, 4],
                [3, 4, 7],
            ],
            dtype=np.int64,
        )
        return v, f

    vo, fo = _cube(0.0, 10.0)
    vi, fi = _cube(3.0, 7.0)
    verts = np.vstack([vo, vi])
    faces = np.vstack([fo, fi + 8])

    fixed, flips = bts._enforce_nesting_parity(verts, faces)
    assert flips == 1
    audit = bts.audit_mesh(verts, fixed)
    assert audit.signed_volume_mm3 == pytest.approx(1000.0 - 64.0, rel=1e-9)


# --- 9. Optional backend tests (skip gracefully if absent) -----------------


def test_optional_qem_decimation() -> None:
    pytest.importorskip("fast_simplification")
    vol, *_ = _make_hollow_bone_volume(
        shape=(24, 24, 24), dtype=np.uint8, outer_val=1, marrow_val=0
    )
    geom = bts.VolumeGeometry(
        affine=np.eye(4),
        spacing_mm=np.array([1.0, 1.0, 1.0]),
        shape=vol.shape,
        space="test",
        header_spacing_mm=np.array([1.0, 1.0, 1.0]),
    )
    v, f = bts.extract_mesh_index_space(vol > 0, geom)
    v2, f2, rep = bts.decimate_and_repair_mesh(v, f, target_faces=max(100, f.shape[0] // 2))
    assert f2.shape[0] < f.shape[0]
    assert rep["decimation_backend"] == "fast_simplification"
    assert v2.shape[0] > 0


def test_optional_pymeshfix_repair() -> None:
    pytest.importorskip("pymeshfix")
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 3, 2], [0, 1, 4]], dtype=np.int64)
    _v2, f2, rep = bts.decimate_and_repair_mesh(v, f, repair_manifold=True)
    assert rep["repair_backend"] == "pymeshfix"
    assert f2.shape[0] > 0


def test_optional_qc_previews(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    vol, *_ = _make_hollow_bone_volume(shape=(16, 16, 16), dtype=np.uint16)
    mask = vol > 30000
    files = bts.export_qc_previews(vol, mask, tmp_path / "qc")
    assert len(files) == 5
    assert all(p.is_file() for p in files)


def test_keep_smallest_component_id_and_list_components(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mask = np.zeros((28, 28, 28), dtype=np.uint8)
    mask[2:12, 2:12, 2:12] = 1  # #1: 1000 vox (largest)
    mask[14:21, 14:21, 14:21] = 1  # #2: 343 vox (middle)
    mask[22:26, 2:6, 2:6] = 1  # #3: 64 vox (smallest)

    nii = tmp_path / "three_bones.nii.gz"
    _write_nifti(nii, mask, spacing=(1.0, 1.0, 1.0))

    # --list-components exits 0 and prints ranked table (#1 largest .. #3 smallest).
    out_stl = tmp_path / "unused.stl"
    assert (
        bts.main(
            [str(nii), "-o", str(out_stl), "--min-component-mm3", "0", "--list-components"]
        )
        == 0
    )
    captured = capsys.readouterr().out
    assert "CONNECTED COMPONENTS" in captured
    assert "1,000" in captured and "343" in captured and "64" in captured
    assert not out_stl.exists()

    # --keep-smallest 1 selects only the 64-voxel component.
    small_stl = tmp_path / "smallest.stl"
    assert (
        bts.main(
            [
                str(nii),
                "-o",
                str(small_stl),
                "--min-component-mm3",
                "0",
                "--keep-smallest",
                "1",
                "--quiet",
            ]
        )
        == 0
    )
    rep_small = _load_json(tmp_path / "smallest_metadata.json")
    assert rep_small["segmentation"]["voxels_after_component_filter"] == 64
    assert rep_small["segmentation"]["keep_smallest"] == 1
    assert rep_small["geometry"]["watertight"] is True
    assert rep_small["geometry"]["extents_mm"] == pytest.approx([4.0, 4.0, 4.0], abs=1e-3)

    # --component-id -1 matches smallest; --component-id 2 matches middle (343 vox).
    mid_stl = tmp_path / "middle.stl"
    assert (
        bts.main(
            [
                str(nii),
                "-o",
                str(mid_stl),
                "--min-component-mm3",
                "0",
                "--component-id",
                "2",
                "--quiet",
            ]
        )
        == 0
    )
    rep_mid = _load_json(tmp_path / "middle_metadata.json")
    assert rep_mid["segmentation"]["voxels_after_component_filter"] == 343
    assert rep_mid["geometry"]["extents_mm"] == pytest.approx([7.0, 7.0, 7.0], abs=1e-3)

    neg_stl = tmp_path / "neg_smallest.stl"
    assert (
        bts.main(
            [
                str(nii),
                "-o",
                str(neg_stl),
                "--min-component-mm3",
                "0",
                "--component-id",
                "-1",
                "--quiet",
            ]
        )
        == 0
    )
    rep_neg = _load_json(tmp_path / "neg_smallest_metadata.json")
    assert rep_neg["segmentation"]["voxels_after_component_filter"] == 64


def test_export_sponge_produces_two_watertight_aligned_stls(tmp_path: Path) -> None:
    # Build a synthetic bone: solid outer cortical shell (2 mm thick) enclosing
    # a 3-D trabecular lattice inside.
    vol = np.zeros((32, 32, 32), dtype=np.uint8)
    vol[4:28, 4:28, 4:28] = 1
    # Hollow interior (marrow), then add trabecular struts inside!
    vol[7:25, 7:25, 7:25] = 0
    vol[7:25, 7:25:4, 7:25] = 1  # Y-spaced trabecular plates/struts
    vol[7:25, 7:25, 7:25:4] = 1  # X-spaced trabecular plates/struts

    nii = tmp_path / "cortex_and_sponge.nii.gz"
    _write_nifti(nii, vol, spacing=(0.5, 0.5, 0.5))

    whole_stl = tmp_path / "bone.stl"
    sponge_stl = tmp_path / "bone_sponge.stl"
    assert (
        bts.main(
            [
                str(nii),
                "-o",
                str(whole_stl),
                "--min-component-mm3",
                "0",
                "--export-sponge",
                "--cortical-thickness-mm",
                "1.5",
                "--origin-to-zero",
                "--quiet",
            ]
        )
        == 0
    )
    assert whole_stl.is_file()
    assert sponge_stl.is_file()

    rep_whole = _load_json(tmp_path / "bone_metadata.json")
    rep_sponge = _load_json(tmp_path / "bone_sponge_metadata.json")
    assert rep_whole["segmentation"]["part"] == "whole_bone"
    assert rep_sponge["segmentation"]["part"] == "trabecular_sponge_only"
    assert rep_whole["geometry"]["watertight"] is True
    assert rep_sponge["geometry"]["watertight"] is True
    # Sponge volume must be strictly smaller than whole bone (outer cortex peeled off).
    assert rep_sponge["geometry"]["signed_volume_mm3"] < rep_whole["geometry"]["signed_volume_mm3"]
    # Both STLs share the exact same origin_shift_mm so they stay aligned!
    assert rep_sponge["export"]["origin_shift_mm"] == rep_whole["export"]["origin_shift_mm"]
    assert rep_sponge["segmentation"]["sponge_extraction"]["sponge_voxels"] > 0


def test_trabecular_saddle_ties_stay_watertight_end_to_end(tmp_path: Path) -> None:
    """Binary trabecular / noisy masks must stay strictly watertight (no saddle cracks)."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(123)
    trab = ndi.gaussian_filter(rng.standard_normal((48, 48, 48)), sigma=0.7) > 0.2
    salt_pepper = rng.random((28, 28, 28)) > 0.5
    for name, mask in (("trabecular", trab), ("noise_50_50", salt_pepper)):
        geom = bts.VolumeGeometry(
            affine=np.diag([0.1, 0.1, 0.1, 1.0]),
            spacing_mm=np.array([0.1, 0.1, 0.1]),
            shape=mask.shape,
            space="test",
            header_spacing_mm=np.array([0.1, 0.1, 0.1]),
        )
        tol = bts.degenerate_area_tolerance(geom.spacing_mm)
        v, f = bts.extract_mesh_index_space(mask, geom)
        v, f, _rep = bts.clean_mesh(v, f, taubin_iterations=0, repair=True, area_tol=tol)
        audit = bts.audit_mesh(v, f, area_tol=tol)
        f, flipped = bts.orient_outward(v, f, audit=audit)
        if flipped:
            audit.signed_volume_mm3 = -audit.signed_volume_mm3

        assert audit.watertight, (
            f"{name}: not watertight ({audit.boundary_edges}, {audit.non_manifold_edges})"
        )
        assert audit.winding_consistent, f"{name}: inconsistent winding"
        assert audit.non_manifold_vertices == 0
        assert audit.duplicate_faces == 0
        assert audit.degenerate_faces == 0

        stl_path = tmp_path / f"{name}.stl"
        bts.write_binary_stl(stl_path, v, f)
        ver = bts.verify_binary_stl(stl_path, v, fast_verify=False, area_tol=tol)
        assert ver["reimported_audit"]["watertight"] is True
        assert ver["reimported_audit"]["winding_consistent"] is True


def test_lzw_compressed_tiff_stack(tmp_path: Path) -> None:
    pytest.importorskip("imagecodecs", reason="imagecodecs is required for LZW TIFF decoding")
    vol, *_ = _make_hollow_bone_volume(shape=(12, 16, 16), dtype=np.uint16)
    folder = tmp_path / "lzw_slices"
    folder.mkdir()
    for z in range(vol.shape[0]):
        tifffile.imwrite(str(folder / f"slice_{z}.tif"), vol[z], compression="lzw")

    loaded, _geom, info = bts.load_tiff_stack(
        folder, voxel_size_um=(25.0, 25.0, 25.0), quiet=True
    )
    assert loaded.shape == vol.shape
    assert loaded.dtype == np.uint16
    assert info["files_used"] == vol.shape[0]
    np.testing.assert_array_equal(loaded, vol)


def test_verify_binary_stl_normal_header_unchanged(tmp_path: Path) -> None:
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    p = tmp_path / "tet.stl"
    bts.write_binary_stl(p, v, f)
    with p.open("rb") as h:
        header = h.read(80)
        (count,) = struct.unpack("<I", h.read(4))
    assert not header.lstrip().lower().startswith(b"solid")
    assert count == 4
