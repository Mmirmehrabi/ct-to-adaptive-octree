# Contributing to `ct-to-adaptive-octree`

Thank you for your interest in contributing! This repository implements a two-stage pipeline:
1. **Stage 1 (`python_ct_to_stl/`):** NIfTI CT volume to watertight binary STL (Python).
2. **Stage 2 (`matlab_octree/`):** Watertight STL/STEP/CT/Micro-CT to 2:1-balanced adaptive 3D octree (MATLAB).

---

## Reporting Bugs & Proposing Features

- Use the [Bug Report](.github/ISSUE_TEMPLATE/bug_report.md) template for reproducible bugs (include OS, Python/MATLAB version, input format, and minimal reproduction steps).
- Use the [Feature Request](.github/ISSUE_TEMPLATE/feature_request.md) template for enhancements or benchmark proposals.
- Check existing issues before opening a new one.

---

## Development Setup

### Python (Stage 1: `bone-to-stl`)

Requires **Python ≥ 3.11**.

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e "./python_ct_to_stl[dev]"
```

Verify the CLI and run tests/linters:

```bash
bone-to-stl --help
pytest -v python_ct_to_stl/tests
ruff check python_ct_to_stl
mypy python_ct_to_stl
```

### MATLAB (Stage 2: `octree.m`)

Requires **MATLAB R2020b or newer** (no optional toolboxes needed for `.stl` and the unit test suite).

```matlab
cd('matlab_octree');
results = runtests('TestOctree');
disp(table(results));
```

---

## Code Style & Pull Requests

1. Fork the repository and create a feature branch from `main`.
2. Keep pull requests focused and minimal. Do not commit large temporary outputs (`.mat`, `.fig`, `.venv`, caches).
3. Follow PEP 8 / type annotations in Python (`ruff` + `mypy`) and modern MATLAB `arguments` validation + help headers in MATLAB.
4. Ensure all relevant tests pass (`pytest` and/or `runtests('TestOctree')`) before opening a pull request.
5. Update `README.md` or docstrings whenever public CLI flags, options, or outputs change.
6. Never fabricate benchmark or validation numbers; include logs/scripts for any new reported results.

All contributors are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
