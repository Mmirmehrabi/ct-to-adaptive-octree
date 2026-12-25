"""Unit tests for mesh auditing and binary STL export.

These tests exercise the pure-numpy parts of :mod:`bone_to_stl`, which are also
used as the independent validator for the exported files.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from bone_to_stl import (
    STL_HEADER_SIZE,
    STL_RECORD_SIZE,
    ReconstructionError,
    audit_mesh,
    orient_outward,
    verify_binary_stl,
    write_binary_stl,
)


def _cube_mesh(size: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Return a closed, outward-wound cube mesh centred on ``size / 2``.

    Args:
        size: Edge length of the cube in millimetres.

    Returns:
        ``(vertices, faces)`` with 12 triangles and 8 vertices.
    """
    v = np.array(
        [
            [0, 0, 0],
            [size, 0, 0],
            [size, size, 0],
            [0, size, 0],
            [0, 0, size],
            [size, 0, size],
            [size, size, size],
            [0, size, size],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom (outward = -z)
            [4, 5, 6],
            [4, 6, 7],  # top
            [0, 1, 5],
            [0, 5, 4],  # front (-y)
            [1, 2, 6],
            [1, 6, 5],  # right (+x)
            [2, 3, 7],
            [2, 7, 6],  # back (+y)
            [3, 0, 4],
            [3, 4, 7],  # left (-x)
        ],
        dtype=np.int64,
    )
    return v, f


def test_audit_closed_cube_is_watertight_and_outward() -> None:
    """A correctly wound cube must be watertight with positive volume."""
    vertices, faces = _cube_mesh(10.0)
    audit = audit_mesh(vertices, faces)

    assert audit.watertight
    assert audit.winding_consistent
    assert audit.outward_oriented
    assert audit.boundary_edges == 0
    assert audit.non_manifold_edges == 0
    assert audit.degenerate_faces == 0
    assert audit.duplicate_faces == 0
    assert audit.euler_number == 2
    assert audit.signed_volume_mm3 == pytest.approx(1000.0, rel=1e-9)
    assert audit.surface_area_mm2 == pytest.approx(600.0, rel=1e-9)
    assert audit.extents_mm == pytest.approx((10.0, 10.0, 10.0), rel=1e-12)


def test_audit_detects_missing_face_as_boundary() -> None:
    """Removing one triangle must be reported as three boundary edges."""
    vertices, faces = _cube_mesh(10.0)
    audit = audit_mesh(vertices, faces[1:])

    assert not audit.watertight
    assert audit.boundary_edges == 3
    assert not audit.winding_consistent


def test_audit_detects_duplicated_faces() -> None:
    """A duplicated triangle must be counted, and the edge becomes non-manifold."""
    vertices, faces = _cube_mesh(10.0)
    doubled = np.vstack([faces, faces[:1]])
    audit = audit_mesh(vertices, doubled)

    assert audit.duplicate_faces == 1
    assert audit.non_manifold_edges == 3
    assert not audit.watertight


def test_audit_rejects_out_of_range_indices() -> None:
    """Invalid indices must raise instead of producing nonsense metrics."""
    vertices, faces = _cube_mesh(10.0)
    broken = faces.copy()
    broken[0, 0] = 999

    with pytest.raises(ReconstructionError):
        audit_mesh(vertices, broken)


def test_orient_outward_flips_inverted_winding() -> None:
    """Inverted winding must be detected and corrected."""
    vertices, faces = _cube_mesh(10.0)
    inverted = faces[:, ::-1].copy()
    assert audit_mesh(vertices, inverted).signed_volume_mm3 < 0.0

    corrected, flipped = orient_outward(vertices, inverted)

    assert flipped
    assert audit_mesh(vertices, corrected).outward_oriented


def test_binary_stl_round_trip(tmp_path: Path) -> None:
    """The written file must be byte-valid and readable by an independent parser."""
    vertices, faces = _cube_mesh(10.0)
    target = tmp_path / "cube.stl"
    write_binary_stl(target, vertices, faces)

    expected_size = STL_HEADER_SIZE + 4 + faces.shape[0] * STL_RECORD_SIZE
    assert target.stat().st_size == expected_size

    with target.open("rb") as handle:
        header = handle.read(STL_HEADER_SIZE)
        (count,) = struct.unpack("<I", handle.read(4))
    assert not header.startswith(b"solid")
    assert header[:7] == b"bone su"
    assert count == 12

    report = verify_binary_stl(target, vertices)
    assert report["declared_triangles"] == 12
    assert report["bounds_match_source_mesh"] is True
    assert report["reimported_audit"]["watertight"] is True
    assert report["reimported_audit"]["signed_volume_mm3"] == pytest.approx(1000.0, rel=1e-6)


def test_binary_stl_normals_are_unit_and_match_winding(tmp_path: Path) -> None:
    """Each stored facet normal must equal the unit normal of its own vertices."""
    vertices, faces = _cube_mesh(4.0)
    target = tmp_path / "cube_normals.stl"
    write_binary_stl(target, vertices, faces)

    records = np.fromfile(
        target,
        dtype=np.dtype(
            [
                ("normal", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attributes", "<u2"),
            ]
        ),
        offset=84,
    )
    stored = np.stack([records["normal"]]).reshape(-1, 3).astype(np.float64)
    tri = np.stack([records["v0"], records["v1"], records["v2"]], axis=1).astype(np.float64)
    expected = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    expected /= np.linalg.norm(expected, axis=1)[:, None]

    np.testing.assert_allclose(np.linalg.norm(stored, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(stored, expected, atol=1e-6)


def test_verify_rejects_truncated_file(tmp_path: Path) -> None:
    """A truncated STL must fail verification rather than pass silently."""
    vertices, faces = _cube_mesh(10.0)
    target = tmp_path / "truncated.stl"
    write_binary_stl(target, vertices, faces)
    payload = target.read_bytes()
    target.write_bytes(payload[:-10])

    with pytest.raises(ReconstructionError):
        verify_binary_stl(target, vertices)
