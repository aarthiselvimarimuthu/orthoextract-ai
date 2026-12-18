"""OrthoExtract desktop application (Tkinter - included with Python, nothing extra to install).

Start with ``OrthoExtract.bat`` (double-click), ``python -m orthoextract gui``.

Layout
------
* Input: choose one or more GeoTIFFs (or a folder). The CRS is detected
  automatically and shown; outputs are always written in that same CRS.
* Output: choose the output folder and the file formats.
* Layers panel: every layer the configuration knows (buildings, trees, roads, ...),
  grouped, with a status. Ready layers can be ticked; layers that need a trained
  model can be unlocked by loading a model file.
* Run: progress bar, live log, and a results list with "Open output folder".
"""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import sys
import threading
import traceback
from pathlib import Path

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .catalog import FORMATS, STATUS_TEXT, apply_selection, crs_settings_for, describe_crs, layer_catalog
from .config import AppConfig, load_config
from .logging_utils import LOGGER_NAME, setup_logging

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
RASTER_TYPES = [("GeoTIFF / raster", "*.tif *.tiff *.vrt *.jp2 *.img"), ("All files", "*.*")]


class _QueueHandler(logging.Handler):
    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record):
        self.q.put(("log", self.format(record)))


class OrthoExtractApp(tk.Tk):
    def __init__(self, config_path: str | None = None):
        super().__init__()
        self.title(f"OrthoExtract {__version__} - AI feature extraction from orthophotos")
        self.geometry("1180x780")
        self.minsize(980, 640)
        self.cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG
        self.cfg: AppConfig = load_config(self.cfg_path if self.cfg_path.exists() else None)
        self.inputs: list[Path] = []
        self.crs_info: dict[Path, dict] = {}
        self.weights: dict[str, str] = {}
        self.layer_vars: dict[str, tk.BooleanVar] = {}
        self.format_vars = {k: tk.BooleanVar(value=(k == "gpkg")) for k in FORMATS}
        self.q: queue.Queue = queue.Queue()
        self.worker: threading.Thread | None = None
        self.last_output: Path | None = None

        setup_logging("INFO")
        self._handler = _QueueHandler(self.q)
        logging.getLogger(LOGGER_NAME).addHandler(self._handler)

        self._style()
        self._build()
        self._refresh_layers()
        self.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _style(self):
        st = ttk.Style(self)
        if "vista" in st.theme_names():
            st.theme_use("vista")
        elif "clam" in st.theme_names():
            st.theme_use("clam")
        st.configure("Title.TLabel", font=("Segoe UI", 13, "bold"))
        st.configure("Head.TLabel", font=("Segoe UI", 10, "bold"))
        st.configure("Ok.TLabel", foreground="#15803d")
        st.configure("Warn.TLabel", foreground="#b45309")
        st.configure("Err.TLabel", foreground="#b91c1c")
        st.configure("Run.TButton", font=("Segoe UI", 11, "bold"), padding=8)

    def _build(self):
        outer = ttk.Frame(self, padding=10)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="OrthoExtract - orthophoto to GIS vector layers", style="Title.TLabel").pack(anchor="w")

        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True, pady=(8, 0))
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(10, 0))

        # ---- 1 input
        f1 = ttk.LabelFrame(left, text=" 1. Input orthophoto ", padding=8)
        f1.pack(fill="x")
        row = ttk.Frame(f1)
        row.pack(fill="x")
        self.input_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.input_var, state="readonly").pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse files...", command=self._browse_input).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Folder...", command=self._browse_input_folder).pack(side="left", padx=(6, 0))
        self.crs_text = tk.Text(f1, height=5, wrap="word", relief="flat", background=self.cget("background"),
                                font=("Segoe UI", 9))
        self.crs_text.pack(fill="x", pady=(6, 0))
        self._set_crs_text("No image selected.")
        crs_row = ttk.Frame(f1)
        crs_row.pack(fill="x", pady=(2, 0))
        ttk.Label(crs_row, text="Output CRS:").pack(side="left")
        self.out_crs_var = tk.StringVar(value="same as input (automatic)")
        ttk.Label(crs_row, textvariable=self.out_crs_var, style="Head.TLabel").pack(side="left", padx=4)
        self.manual_crs_var = tk.StringVar()
        self.manual_crs_frame = ttk.Frame(f1)
        ttk.Label(self.manual_crs_frame, text="No CRS found in the file - enter it (e.g. EPSG:32643):",
                  style="Err.TLabel").pack(side="left")
        ttk.Entry(self.manual_crs_frame, textvariable=self.manual_crs_var, width=16).pack(side="left", padx=4)

        # ---- 2 output
        f2 = ttk.LabelFrame(left, text=" 2. Output ", padding=8)
        f2.pack(fill="x", pady=(8, 0))
        row = ttk.Frame(f2)
        row.pack(fill="x")
        ttk.Label(row, text="Folder:").pack(side="left")
        self.output_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.output_var).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(row, text="Browse...", command=self._browse_output).pack(side="left")
        frow = ttk.Frame(f2)
        frow.pack(fill="x", pady=(8, 0))
        ttk.Label(frow, text="Formats:").pack(side="left")
        for k, label in FORMATS.items():
            ttk.Checkbutton(frow, text=label, variable=self.format_vars[k]).pack(side="left", padx=6)

        # ---- settings
        f4 = ttk.LabelFrame(left, text=" Processing ", padding=8)
        f4.pack(fill="x", pady=(8, 0))
        self.device_var = tk.StringVar(value=self.cfg.runtime.device)
        self.tile_var = tk.IntVar(value=self.cfg.tiling.tile_size)
        ttk.Label(f4, text="Device:").grid(row=0, column=0, sticky="w")
        ttk.Combobox(f4, textvariable=self.device_var, values=["auto", "cuda", "cpu"], width=8,
                     state="readonly").grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(f4, text="Tile size (px):").grid(row=0, column=2, sticky="w", padx=(16, 0))
        ttk.Combobox(f4, textvariable=self.tile_var, values=[256, 384, 512, 768, 1024], width=7,
                     state="readonly").grid(row=0, column=3, sticky="w", padx=4)
        ttk.Button(f4, text="Load trained model (.pt)...", command=self._load_model).grid(row=0, column=4, padx=(16, 0))
        self.model_lbl = ttk.Label(f4, text="Model: built-in spectral only", style="Warn.TLabel")
        self.model_lbl.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))

        # ---- run + progress + log
        f5 = ttk.LabelFrame(left, text=" 4. Run ", padding=8)
        f5.pack(fill="both", expand=True, pady=(8, 0))
        brow = ttk.Frame(f5)
        brow.pack(fill="x")
        self.run_btn = ttk.Button(brow, text="Extract selected layers", style="Run.TButton", command=self._run)
        self.run_btn.pack(side="left")
        self.open_btn = ttk.Button(brow, text="Open output folder", command=self._open_output, state="disabled")
        self.open_btn.pack(side="left", padx=8)
        self.progress = ttk.Progressbar(f5, mode="determinate", maximum=100)
        self.progress.pack(fill="x", pady=(8, 2))
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(f5, textvariable=self.status_var).pack(anchor="w")
        logf = ttk.Frame(f5)
        logf.pack(fill="both", expand=True, pady=(4, 0))
        self.log = tk.Text(logf, height=10, wrap="none", font=("Consolas", 9), state="disabled")
        sb = ttk.Scrollbar(logf, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")

        # ---- 3 layers panel (right)
        f3 = ttk.LabelFrame(right, text=" 3. Layers ", padding=8)
        f3.pack(fill="both", expand=True)
        tools = ttk.Frame(f3)
        tools.pack(fill="x")
        ttk.Button(tools, text="Select all ready", command=lambda: self._select(True)).pack(side="left")
        ttk.Button(tools, text="Clear", command=lambda: self._select(False)).pack(side="left", padx=6)
        canvas = tk.Canvas(f3, highlightthickness=0, width=380)
        vs = ttk.Scrollbar(f3, orient="vertical", command=canvas.yview)
        self.layer_frame = ttk.Frame(canvas)
        self.layer_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.layer_frame, anchor="nw")
        canvas.configure(yscrollcommand=vs.set)
        canvas.pack(side="left", fill="both", expand=True, pady=(6, 0))
        vs.pack(side="left", fill="y", pady=(6, 0))
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))

        # ---- results (right, under layers)
        f6 = ttk.LabelFrame(right, text=" Results ", padding=8)
        f6.pack(fill="both", pady=(8, 0))
        self.results = ttk.Treeview(f6, columns=("layer", "count"), show="headings", height=7)
        self.results.heading("layer", text="Layer")
        self.results.heading("count", text="Features")
        self.results.column("layer", width=260)
        self.results.column("count", width=80, anchor="e")
        self.results.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ layers panel
    def _refresh_layers(self):
        prev = {k: v.get() for k, v in self.layer_vars.items()}
        for w in self.layer_frame.winfo_children():
            w.destroy()
        self.layer_vars.clear()
        cfg = apply_selection(self.cfg, [], None, self.weights)
        group = None
        r = 0
        for lay in layer_catalog(cfg):
            if lay.group != group:
                group = lay.group
                ttk.Label(self.layer_frame, text=group, style="Head.TLabel").grid(
                    row=r, column=0, columnspan=2, sticky="w", pady=(8 if r else 0, 2))
                r += 1
            default = prev.get(lay.name, self.cfg.features[lay.name].enabled) and lay.ready
            var = tk.BooleanVar(value=default)
            self.layer_vars[lay.name] = var
            cb = ttk.Checkbutton(self.layer_frame, text=lay.label, variable=var)
            cb.grid(row=r, column=0, sticky="w", padx=(12, 8))
            if not lay.ready:
                cb.state(["disabled"])
            ttk.Label(self.layer_frame, text=STATUS_TEXT[lay.status],
                      style="Ok.TLabel" if lay.ready else "Warn.TLabel").grid(row=r, column=1, sticky="w")
            r += 1
        ttk.Label(self.layer_frame, foreground="#555", wraplength=360, justify="left",
                  text="Greyed-out layers need a trained deep-learning model. Use 'Load trained model "
                       "(.pt)' to unlock them (see README > Training).").grid(
            row=r, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def _select(self, on: bool):
        cat = {lay.name: lay for lay in layer_catalog(apply_selection(self.cfg, [], None, self.weights))}
        for name, var in self.layer_vars.items():
            var.set(on and cat[name].ready)

    def _load_model(self):
        path = filedialog.askopenfilename(title="Trained model checkpoint",
                                          filetypes=[("PyTorch checkpoint", "*.pt *.pth"), ("All files", "*.*")])
        if not path:
            return
        dl_models = sorted({f.model for f in self.cfg.features.values()
                            if self.cfg.models[f.model].backend != "spectral"})
        if not dl_models:
            messagebox.showinfo("OrthoExtract", "The configuration has no deep-learning model to attach this to.")
            return
        target = dl_models[0]  # default config: 'urban' (multi-class model)
        self.weights[target] = path
        self.model_lbl.configure(text=f"Model '{target}': {Path(path).name}", style="Ok.TLabel")
        self._refresh_layers()

    # ------------------------------------------------------------------ input / output
    def _set_crs_text(self, text: str):
        self.crs_text.configure(state="normal")
        self.crs_text.delete("1.0", "end")
        self.crs_text.insert("1.0", text)
        self.crs_text.configure(state="disabled")

    def _browse_input(self):
        paths = filedialog.askopenfilenames(title="Select orthophoto(s)", filetypes=RASTER_TYPES)
        if paths:
            self._set_inputs([Path(p) for p in paths])

    def _browse_input_folder(self):
        d = filedialog.askdirectory(title="Folder with orthophotos")
        if d:
            from .wizard import find_rasters

            files = find_rasters(Path(d))
            if not files:
                messagebox.showwarning("OrthoExtract", "No GeoTIFF files in that folder.")
                return
            self._set_inputs(files)

    def _set_inputs(self, paths: list[Path]):
        lines, missing = [], False
        self.crs_info.clear()
        for p in paths:
            try:
                info = describe_crs(p)
            except Exception as exc:
                messagebox.showerror("OrthoExtract", f"Cannot read {p.name}:\n{exc}")
                return
            self.crs_info[p] = info
            missing |= not info["has_crs"]
            lines.append(f"{p.name}: {info['width']} x {info['height']} px, {info['bands']} bands, "
                         f"pixel {info['pixel_size'][0]:.4g} {info['units'] or ''}\n"
                         f"   CRS: {info['crs_label']}  (from {info['crs_source'] or '-'})")
            if not info["georeferenced"]:
                lines.append("   WARNING: no geotransform - the image is not georeferenced")
        self.inputs = list(paths)
        self.input_var.set(str(paths[0]) if len(paths) == 1 else f"{len(paths)} images in {paths[0].parent}")
        self._set_crs_text("\n".join(lines))
        crs_labels = {i["crs_label"] for i in self.crs_info.values() if i["has_crs"]}
        self.out_crs_var.set(f"same as input ({', '.join(sorted(crs_labels))})" if crs_labels
                             else "same as input")
        if missing:
            self.manual_crs_frame.pack(fill="x", pady=(4, 0))
        else:
            self.manual_crs_frame.pack_forget()
        if not self.output_var.get():
            self.output_var.set(str(paths[0].parent / "OrthoExtract_output"))

    def _browse_output(self):
        d = filedialog.askdirectory(title="Output folder")
        if d:
            self.output_var.set(d)

    def _open_output(self):
        if not self.last_output or not self.last_output.exists():
            return
        if sys.platform.startswith("win"):
            os.startfile(self.last_output)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(self.last_output)])
        else:
            subprocess.Popen(["xdg-open", str(self.last_output)])

    # ------------------------------------------------------------------ run
    def _validate(self):
        if not self.inputs:
            raise ValueError("Choose an input orthophoto (step 1).")
        if not self.output_var.get().strip():
            raise ValueError("Choose an output folder (step 2).")
        fmts = [k for k, v in self.format_vars.items() if v.get()]
        if not fmts:
            raise ValueError("Tick at least one output format (step 2).")
        layers = [k for k, v in self.layer_vars.items() if v.get()]
        if not layers:
            raise ValueError("Tick at least one layer in the Layers panel (step 3).")
        manual = self.manual_crs_var.get().strip() or None
        crs = {}
        for p, info in self.crs_info.items():
            crs[p] = crs_settings_for(info, manual)  # raises if CRS missing and none entered
        if manual:
            from rasterio.crs import CRS

            try:
                CRS.from_user_input(manual)
            except Exception as exc:
                raise ValueError(f"'{manual}' is not a valid CRS: {exc}") from exc
        return Path(self.output_var.get().strip()), fmts, layers, crs

    def _run(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            out_dir, fmts, layers, crs = self._validate()
        except ValueError as exc:
            messagebox.showwarning("OrthoExtract", str(exc))
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = apply_selection(self.cfg, layers, fmts, self.weights)
        cfg.runtime.device = self.device_var.get()
        cfg.tiling.tile_size = int(self.tile_var.get())
        cfg.tiling.overlap = min(cfg.tiling.overlap, cfg.tiling.tile_size // 4)
        self.results.delete(*self.results.get_children())
        self.run_btn.state(["disabled"])
        self.open_btn.state(["disabled"])
        self.progress["value"] = 0
        self._log(f"Output folder: {out_dir}\nLayers: {', '.join(layers)}\nFormats: {', '.join(fmts)}")
        self.worker = threading.Thread(target=self._work, args=(cfg, out_dir, crs), daemon=True)
        self.worker.start()

    def _work(self, cfg: AppConfig, out_dir: Path, crs: dict):
        from .pipeline import run_pipeline

        n = len(self.inputs)
        ok = 0
        fh = logging.FileHandler(out_dir / "orthoextract.log", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
        logging.getLogger(LOGGER_NAME).addHandler(fh)
        for i, img in enumerate(self.inputs):
            run_cfg = cfg.model_copy(deep=True)
            for k, v in crs[img].items():
                setattr(run_cfg.raster, k, v)
            stages = ["prepare", "inference", "merge", "vectorize", "export"]

            def progress(stage, frac, msg="", i=i):
                base = stage.split(":")[0]
                k = stages.index(base) if base in stages else 0
                overall = (i + (k + min(max(frac, 0), 1)) / len(stages)) / n
                self.q.put(("progress", overall * 100, f"[{i + 1}/{n}] {img.name} - {base} {int(frac * 100)}% {msg}"))

            try:
                res = run_pipeline(img, run_cfg, out_dir, progress)
                self.q.put(("result", img.name, res.summary["layers"], res.output_dir))
                ok += 1
            except Exception as exc:
                self.q.put(("log", "ERROR: " + "".join(traceback.format_exception_only(type(exc), exc)).strip()))
                self.q.put(("error", f"{img.name}: {exc}"))
        logging.getLogger(LOGGER_NAME).removeHandler(fh)
        fh.close()
        self.q.put(("done", ok, n, out_dir))

    def _log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "log":
                    self._log(item[1])
                elif kind == "progress":
                    self.progress["value"] = item[1]
                    self.status_var.set(item[2])
                elif kind == "result":
                    _, name, layers, folder = item
                    for lname, count in layers.items():
                        self.results.insert("", "end", values=(f"{name} / {lname}", count))
                    self.last_output = Path(folder)
                elif kind == "error":
                    messagebox.showerror("OrthoExtract", item[1])
                elif kind == "done":
                    _, ok, n, out_dir = item
                    self.progress["value"] = 100 if ok else 0
                    self.status_var.set(f"Finished {ok}/{n} image(s). Output: {out_dir}")
                    self.run_btn.state(["!disabled"])
                    if ok:
                        self.last_output = self.last_output if n == 1 else Path(out_dir)
                        self.open_btn.state(["!disabled"])
        except queue.Empty:
            pass
        self.after(150, self._poll)


def main(config_path: str | None = None) -> int:
    if sys.stderr is None:  # pythonw.exe has no console
        sys.stderr = open(os.devnull, "w")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w")
    app = OrthoExtractApp(config_path)
    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
