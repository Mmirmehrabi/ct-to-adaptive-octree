"""Frozen-application entry point for the bone CT -> binary STL converter.

This module is the PyInstaller entry point (``BoneToSTL.exe``). It keeps the
command-line behaviour of :mod:`bone_to_stl` intact and adds a small Tk window
for the common case where the executable is started by double-clicking it.

Two execution paths
-------------------
* **With arguments** (shell, scheduled task, or a ``.nii``/``.nii.gz`` file
  dragged onto the executable): the arguments are forwarded to
  :func:`bone_to_stl.main` unchanged. Only when the executable runs frozen and
  no ``-o/--output`` was supplied is the output defaulted to
  ``<input name>_bone.stl`` beside the input file, so that dragging a volume
  onto the icon produces a discoverable result instead of writing into the
  current working directory.
* **Without arguments**: a Tk window collects the input file and the
  segmentation/cleanup options, then runs the same pipeline in a worker thread
  and streams the console summary into the window.

No medical decision is taken here: every option maps one-to-one onto the
documented CLI flags of :mod:`bone_to_stl`.
"""

from __future__ import annotations

import contextlib
import queue
import sys
import threading
from pathlib import Path
from typing import Any

import bone_to_stl

#: True when running from the PyInstaller bundle.
IS_FROZEN: bool = bool(getattr(sys, "frozen", False))

#: Arguments that are informational and must never be followed by a pause.
_INFORMATIONAL_FLAGS = frozenset({"-h", "--help", "--version"})

#: Volume suffixes stripped when deriving a default output name.
_VOLUME_SUFFIXES = (".nii.gz", ".nii", ".tiff", ".tif", ".zip")

_GUI_TITLE = "Bone CT / Micro-CT -> Binary STL (Octree-ready, mm)"


def _strip_volume_suffix(name: str) -> str:
    """Return ``name`` without a known NIfTI/archive suffix.

    Args:
        name: File name such as ``"scan.nii.gz"``.

    Returns:
        The base name, e.g. ``"scan"``.
    """
    lowered = name.lower()
    for suffix in _VOLUME_SUFFIXES:
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _default_output_for(input_path: Path) -> Path:
    """Return the output path used when none was requested.

    Args:
        input_path: Source volume file or TIFF slice directory.

    Returns:
        ``<input folder>/<base name>_bone.stl`` (or beside the folder for TIFF dirs).
    """
    if input_path.is_dir():
        return input_path.parent / f"{input_path.name}_bone.stl"
    return input_path.with_name(f"{_strip_volume_suffix(input_path.name)}_bone.stl")


def _has_output_flag(argv: list[str]) -> bool:
    """Report whether the argument list already selects an output path.

    Args:
        argv: Raw command line arguments (without the program name).

    Returns:
        True when ``-o``, ``--output`` or ``--output=...`` is present.
    """
    return any(arg in {"-o", "--output"} or arg.startswith("--output=") for arg in argv)


def _input_from_argv(argv: list[str]) -> Path | None:
    """Return the first positional argument that exists as a file or directory.

    Args:
        argv: Raw command line arguments (without the program name).

    Returns:
        The input path, or ``None`` when the first positional argument does not
        exist on disk.
    """
    for arg in argv:
        if arg.startswith("-"):
            continue
        candidate = Path(arg)
        return candidate if (candidate.is_file() or candidate.is_dir()) else None
    return None


def _owns_console() -> bool:
    """Report whether this process received its own freshly created console.

    Explorer (double-click or drag-and-drop onto the icon) starts the program
    with a brand-new console window that disappears the moment the process
    exits. A program started from an existing shell inherits that shell's
    console, which contains at least two processes. ``GetConsoleProcessList``
    exposes exactly that distinction.

    Returns:
        True only when this is the single process attached to its console.
    """
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        count = kernel32.GetConsoleProcessList(None, 0)
        return int(count) == 1
    except Exception:  # pragma: no cover - any ctypes quirk must not break the run
        return False


def run_cli(argv: list[str]) -> int:
    """Run the conversion as a command line program.

    Args:
        argv: Command line arguments without the program name.

    Returns:
        The process exit code of :func:`bone_to_stl.main`
        (0 watertight, 2 written but not watertight, 1 fatal error).
    """
    args = list(argv)
    if IS_FROZEN and not _has_output_flag(args):
        source = _input_from_argv(args)
        if source is not None:
            args += ["-o", str(_default_output_for(source))]

    # Decided before the run: the check is about how the process was started,
    # and it must survive a fatal error that leaves no output behind.
    keep_open = (
        IS_FROZEN
        and _owns_console()
        and not any(a in _INFORMATIONAL_FLAGS for a in args)
    )
    code = bone_to_stl.main(args)
    if keep_open:
        with contextlib.suppress(EOFError, OSError):
            input("\nPress Enter to close this window...")
    return code


class _QueueWriter:
    """Minimal text stream that forwards writes to a :class:`queue.Queue`."""

    def __init__(self, target: queue.Queue[str]) -> None:
        """Store the destination queue."""
        self._target = target

    def write(self, text: str) -> int:
        """Enqueue ``text`` (ignored when empty)."""
        if text:
            self._target.put(text)
        return len(text)

    def flush(self) -> None:
        """No-op; the queue is unbuffered."""


class LauncherWindow:
    """Tk window that gathers options and runs the reconstruction in a thread."""

    def __init__(self, root: Any) -> None:
        """Build the widgets and start the queue poller."""
        import tkinter as tk
        from tkinter import ttk

        self._tk = tk
        self._ttk = ttk
        self._root = root
        self._messages: queue.Queue[str] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._exit_code: int | None = None
        self._output_path = Path()
        self._running = False
        self._list_only = False

        root.title(_GUI_TITLE)
        root.minsize(780, 640)

        self._input = tk.StringVar()
        self._output = tk.StringVar()
        self._mode = tk.StringVar(value="auto")
        self._hu_min = tk.StringVar(value="200")
        self._hu_max = tk.StringVar(value="")
        self._label_id = tk.StringVar(value="")
        self._min_mm3 = tk.StringVar(value="")
        self._keep_largest = tk.StringVar(value="")
        self._keep_smallest = tk.StringVar(value="")
        self._component_ids = tk.StringVar(value="")
        self._export_sponge = tk.BooleanVar(value=False)
        self._cortical_mm = tk.StringVar(value="1.0")
        self._taubin = tk.StringVar(value="0")
        self._otsu = tk.BooleanVar(value=False)
        self._multi_otsu = tk.BooleanVar(value=False)
        self._fill_holes = tk.BooleanVar(value=False)
        self._voxel_um = tk.StringVar(value="")
        self._downsample = tk.StringVar(value="1")
        self._target_faces = tk.StringVar(value="")
        self._origin_zero = tk.BooleanVar(value=False)
        self._fast_verify = tk.BooleanVar(value=False)
        self._status = tk.StringVar(
            value="Select a NIfTI (.nii/.nii.gz), multi-page TIFF (.tif), or TIFF slice folder."
        )

        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(outer, text="Input volume").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(outer, textvariable=self._input).grid(row=row, column=1, sticky="ew", padx=6)
        pick_btns = ttk.Frame(outer)
        pick_btns.grid(row=row, column=2, sticky="e")
        ttk.Button(pick_btns, text="File...", command=self._pick_input).pack(side="left")
        ttk.Button(pick_btns, text="TIFF Folder...", command=self._pick_folder).pack(
            side="left", padx=(4, 0)
        )

        row += 1
        ttk.Label(outer, text="Output STL").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(outer, textvariable=self._output).grid(row=row, column=1, sticky="ew", padx=6)
        ttk.Button(outer, text="Save as...", command=self._pick_output).grid(row=row, column=2)

        row += 1
        box = ttk.LabelFrame(outer, text="Segmentation", padding=8)
        box.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(10, 4))
        for column in (1, 3, 5):
            box.columnconfigure(column, weight=1)

        ttk.Radiobutton(box, text="Auto-detect", value="auto", variable=self._mode).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Radiobutton(box, text="Binary / label mask", value="mask", variable=self._mode).grid(
            row=0, column=2, sticky="w"
        )
        ttk.Radiobutton(
            box, text="Threshold (HU / TIFF)", value="threshold", variable=self._mode
        ).grid(row=0, column=4, sticky="w")

        ttk.Label(box, text="Min threshold").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(box, textvariable=self._hu_min, width=10).grid(
            row=1, column=1, sticky="w", padx=6
        )
        ttk.Label(box, text="Max (blank = none)").grid(row=1, column=2, sticky="w")
        ttk.Entry(box, textvariable=self._hu_max, width=10).grid(
            row=1, column=3, sticky="w", padx=6
        )
        ttk.Label(box, text="Label id (blank = all)").grid(row=1, column=4, sticky="w")
        ttk.Entry(box, textvariable=self._label_id, width=10).grid(
            row=1, column=5, sticky="w", padx=6
        )
        ttk.Checkbutton(box, text="Otsu threshold", variable=self._otsu).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )
        ttk.Checkbutton(
            box, text="Multi-Otsu (3-class, TIFF)", variable=self._multi_otsu
        ).grid(row=2, column=2, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(
            box,
            text="Note: thresholds are a starting point, not a validated bone threshold.",
            foreground="#555555",
        ).grid(row=3, column=0, columnspan=6, sticky="w", pady=(6, 0))

        row += 1
        microct = ttk.LabelFrame(outer, text="Micro-CT TIFF Options (ignored for NIfTI)", padding=8)
        microct.grid(row=row, column=0, columnspan=3, sticky="ew", pady=4)
        ttk.Label(microct, text="Voxel size (um)").grid(row=0, column=0, sticky="w")
        ttk.Entry(microct, textvariable=self._voxel_um, width=16).grid(
            row=0, column=1, sticky="w", padx=6
        )
        ttk.Label(microct, text="Downsample").grid(row=0, column=2, sticky="w")
        ttk.Entry(microct, textvariable=self._downsample, width=10).grid(
            row=0, column=3, sticky="w", padx=6
        )
        ttk.Label(microct, text="Target faces (opt.)").grid(row=0, column=4, sticky="w")
        ttk.Entry(microct, textvariable=self._target_faces, width=12).grid(
            row=0, column=5, sticky="w", padx=6
        )

        row += 1
        clean = ttk.LabelFrame(outer, text="Cleanup & Export", padding=8)
        clean.grid(row=row, column=0, columnspan=3, sticky="ew", pady=4)
        ttk.Label(clean, text="Min comp. mm^3 (auto)").grid(row=0, column=0, sticky="w")
        ttk.Entry(clean, textvariable=self._min_mm3, width=8).grid(
            row=0, column=1, sticky="w", padx=6
        )
        ttk.Label(clean, text="Keep largest K").grid(row=0, column=2, sticky="w")
        ttk.Entry(clean, textvariable=self._keep_largest, width=5).grid(
            row=0, column=3, sticky="w", padx=6
        )
        ttk.Label(clean, text="Keep smallest K").grid(row=0, column=4, sticky="w")
        ttk.Entry(clean, textvariable=self._keep_smallest, width=5).grid(
            row=0, column=5, sticky="w", padx=6
        )
        ttk.Label(clean, text="Comp. IDs (-1=min)").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(clean, textvariable=self._component_ids, width=10).grid(
            row=1, column=1, sticky="w", padx=6, pady=(6, 0)
        )
        ttk.Label(clean, text="Taubin iters").grid(row=1, column=2, sticky="w", pady=(6, 0))
        ttk.Entry(clean, textvariable=self._taubin, width=5).grid(
            row=1, column=3, sticky="w", padx=6, pady=(6, 0)
        )
        ttk.Checkbutton(
            clean, text="Export sponge too (2 STLs)", variable=self._export_sponge
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(clean, text="Cortical peel (mm)").grid(row=2, column=2, sticky="w", pady=(6, 0))
        ttk.Entry(clean, textvariable=self._cortical_mm, width=6).grid(
            row=2, column=3, sticky="w", padx=6, pady=(6, 0)
        )
        ttk.Checkbutton(clean, text="Fill enclosed cavities", variable=self._fill_holes).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )
        ttk.Checkbutton(clean, text="Origin to zero", variable=self._origin_zero).grid(
            row=3, column=2, columnspan=2, sticky="w", pady=(6, 0)
        )
        ttk.Checkbutton(clean, text="Fast verify (large STL)", variable=self._fast_verify).grid(
            row=3, column=4, columnspan=2, sticky="w", pady=(6, 0)
        )

        row += 1
        actions = ttk.Frame(outer)
        actions.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(8, 4))
        self._run_button = ttk.Button(actions, text="Convert to STL", command=self._start)
        self._run_button.pack(side="left")
        self._list_button = ttk.Button(
            actions, text="List components", command=self._start_list
        )
        self._list_button.pack(side="left", padx=(8, 0))
        self._open_button = ttk.Button(
            actions, text="Open output folder", command=self._open_folder, state="disabled"
        )
        self._open_button.pack(side="left", padx=8)
        self._progress = ttk.Progressbar(actions, mode="indeterminate", length=180)
        self._progress.pack(side="right")

        row += 1
        self._log = tk.Text(outer, height=16, wrap="none", font=("Consolas", 9))
        self._log.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=(6, 0))
        outer.rowconfigure(row, weight=1)
        self._log.configure(state="disabled")

        row += 1
        ttk.Label(outer, textvariable=self._status, foreground="#1a4d8f").grid(
            row=row, column=0, columnspan=3, sticky="w", pady=(8, 0)
        )

        root.after(120, self._drain)

    # -- file pickers ------------------------------------------------------
    def _apply_selected_input(self, source: Path) -> None:
        """Populate input/output fields and auto-detect TIFF voxel spacing."""
        self._input.set(str(source))
        self._output.set(str(_default_output_for(source)))
        self._open_button.configure(state="disabled")
        if source.is_dir() or source.suffix.lower() in {".tif", ".tiff"}:
            detected = bone_to_stl.detect_voxel_size_um(source)
            if detected is not None:
                self._voxel_um.set(f"{detected[0]:g} {detected[1]:g} {detected[2]:g}")
                self._status.set(
                    f"Ready (auto-detected voxel size: {detected[0]:g} x {detected[1]:g} x "
                    f"{detected[2]:g} um)."
                )
            else:
                self._voxel_um.set("")
                self._status.set("TIFF selected: enter voxel size (um) before converting.")
        else:
            self._status.set("Ready.")

    def _pick_input(self) -> None:
        """Ask for the source NIfTI or multi-page TIFF file."""
        from tkinter import filedialog

        chosen = filedialog.askopenfilename(
            title="Select a CT / mask NIfTI or multi-page TIFF volume",
            filetypes=[
                ("Medical volumes", "*.nii *.nii.gz *.tif *.tiff"),
                ("NIfTI volumes", "*.nii *.nii.gz"),
                ("TIFF stacks", "*.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if chosen:
            self._apply_selected_input(Path(chosen))

    def _pick_folder(self) -> None:
        """Ask for a micro-CT TIFF slice folder."""
        from tkinter import filedialog

        chosen = filedialog.askdirectory(title="Select Micro-CT TIFF Slice Folder")
        if chosen:
            self._apply_selected_input(Path(chosen))

    def _pick_output(self) -> None:
        """Ask for the destination STL path."""
        from tkinter import filedialog

        chosen = filedialog.asksaveasfilename(
            title="Save binary STL as",
            defaultextension=".stl",
            filetypes=[("Binary STL", "*.stl")],
        )
        if chosen:
            self._output.set(chosen)

    def _open_folder(self) -> None:
        """Reveal the written STL in Windows Explorer."""
        import subprocess

        if not self._output_path:
            return
        subprocess.Popen(["explorer", "/select,", str(self._output_path)])

    # -- running -----------------------------------------------------------
    def _build_argv(self) -> list[str]:
        """Translate the form into :mod:`bone_to_stl` CLI arguments.

        Returns:
            Argument list without the program name.

        Raises:
            ValueError: If a numeric field cannot be parsed.
        """
        source = Path(self._input.get().strip())
        output = Path(self._output.get().strip() or _default_output_for(source))
        is_tiff = source.is_dir() or source.suffix.lower() in {".tif", ".tiff"}
        argv = [str(source), "-o", str(output)]

        if self._mode.get() == "mask":
            argv.append("--force-mask")
        elif self._mode.get() == "threshold" and not is_tiff:
            argv.append("--force-threshold")

        thr_min = self._hu_min.get().strip()
        thr_max = self._hu_max.get().strip()
        label = self._label_id.get().strip()
        if is_tiff:
            vs_raw = self._voxel_um.get().strip()
            if vs_raw:
                argv += ["--voxel-size-um", *vs_raw.split()]
            ds_raw = self._downsample.get().strip()
            if ds_raw and ds_raw != "1":
                argv += ["--downsample", *ds_raw.split()]
            faces_raw = self._target_faces.get().strip()
            if faces_raw:
                argv += ["--target-faces", faces_raw]
            if self._multi_otsu.get() and self._mode.get() != "mask":
                argv.append("--multi-otsu")
            elif self._otsu.get() and self._mode.get() != "mask":
                argv.append("--otsu")
            elif thr_min and self._mode.get() == "threshold":
                argv += ["--threshold-min", thr_min]
            if thr_max:
                argv += ["--threshold-max", thr_max]
        else:
            if thr_min and self._mode.get() != "auto":
                argv += ["--hu-min", thr_min]
            if thr_max:
                argv += ["--hu-max", thr_max]
            if self._otsu.get() and self._mode.get() != "mask":
                argv.append("--otsu")

        if label:
            argv += ["--label-id", label]

        min_mm3 = self._min_mm3.get().strip()
        if min_mm3:
            argv += ["--min-component-mm3", min_mm3]
        keep_k = self._keep_largest.get().strip()
        if keep_k:
            argv += ["--keep-largest", keep_k]
        keep_small = self._keep_smallest.get().strip()
        if keep_small:
            argv += ["--keep-smallest", keep_small]
        comp_ids = self._component_ids.get().strip()
        if comp_ids:
            argv += ["--component-id", *comp_ids.split()]
        if self._export_sponge.get():
            argv.append("--export-sponge")
            cort_mm = self._cortical_mm.get().strip()
            if cort_mm:
                argv += ["--cortical-thickness-mm", cort_mm]
        argv += ["--taubin-iterations", self._taubin.get().strip() or "0"]
        if self._fill_holes.get():
            argv.append("--fill-holes")
        if self._origin_zero.get():
            argv.append("--origin-to-zero")
        if self._fast_verify.get():
            argv.append("--fast-verify")
        return argv

    def _start_list(self) -> None:
        """Scan and list surviving connected components without meshing."""
        self._start(list_only=True)

    def _start(self, *, list_only: bool = False) -> None:
        """Validate the form and start the worker thread."""
        if self._running:
            return
        source = Path(self._input.get().strip())
        if not (source.is_file() or source.is_dir()):
            self._status.set(
                "ERROR: choose an existing .nii/.nii.gz/.tif file or TIFF slice folder."
            )
            return
        try:
            argv = self._build_argv()
        except (ValueError, OSError) as exc:
            self._status.set(f"ERROR: {exc}")
            return
        if list_only:
            argv.append("--list-components")

        self._output_path = Path(argv[argv.index("-o") + 1])
        self._list_only = list_only
        self._log.configure(state="normal")
        self._log.delete("1.0", "end")
        self._log.configure(state="disabled")
        self._exit_code = None
        self._running = True
        self._run_button.configure(state="disabled")
        self._list_button.configure(state="disabled")
        self._open_button.configure(state="disabled")
        self._progress.start(12)
        self._status.set(
            "Listing connected components..."
            if list_only
            else "Running reconstruction... this can take a while for large volumes."
        )

        self._worker = threading.Thread(target=self._work, args=(argv,), daemon=True)
        self._worker.start()

    def _work(self, argv: list[str]) -> None:
        """Execute the pipeline, forwarding stdout/stderr into the log queue."""
        writer = _QueueWriter(self._messages)
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                code = bone_to_stl.main(argv)
        except BaseException as exc:
            writer.write(f"\nUNEXPECTED ERROR: {exc!r}\n")
            code = 1
        self._exit_code = code
        self._messages.put("__DONE__")

    def _drain(self) -> None:
        """Move queued console output into the text widget."""
        finished = False
        chunks: list[str] = []
        while True:
            try:
                item = self._messages.get_nowait()
            except queue.Empty:
                break
            if item == "__DONE__":
                finished = True
                continue
            chunks.append(item)
        if chunks:
            self._log.configure(state="normal")
            self._log.insert("end", "".join(chunks))
            self._log.see("end")
            self._log.configure(state="disabled")
        if finished:
            self._finish()
        self._root.after(120, self._drain)

    def _finish(self) -> None:
        """Restore the controls and report the outcome."""
        self._running = False
        self._progress.stop()
        self._run_button.configure(state="normal")
        self._list_button.configure(state="normal")
        code = self._exit_code
        if code == 0:
            if self._list_only:
                self._status.set(
                    "Done. Enter an ID (or -1 for smallest) in Comp. IDs and convert."
                )
            else:
                self._status.set(f"Done. Written: {self._output_path}")
                if self._output_path.is_file():
                    self._open_button.configure(state="normal")
        elif code == 2:
            self._status.set(
                "STL written but the surface is NOT watertight - see the report above."
            )
            if self._output_path.is_file():
                self._open_button.configure(state="normal")
        else:
            self._status.set("Failed. No usable STL was written - see the log above.")


def _run_gui() -> int:
    """Open the Tk window and block until it is closed.

    Returns:
        Process exit code (0).
    """
    import tkinter as tk

    root = tk.Tk()
    LauncherWindow(root)
    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch between the command line and the graphical interface."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        return run_cli(args)
    try:
        return _run_gui()
    except Exception as exc:  # pragma: no cover - headless fallback
        print(f"ERROR: cannot open the graphical interface ({exc}).", file=sys.stderr)
        print("Run 'BoneToSTL.exe --help' for the command line usage.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
