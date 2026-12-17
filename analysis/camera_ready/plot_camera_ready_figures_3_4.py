#!/usr/bin/env python3
"""Export Figure 3 (Panel A only) and Figure 4 with embedded TrueType fonts.

Run from any directory. Original plotting modules and primary-audit data are
reused without recalculating estimates or overwriting previous artifacts.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import re
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/fair-alloc-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.text import Text
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SUP = ROOT
SOURCES = ROOT / "analysis" / "main"
DATA = SUP / "results/fairness_audit/04_figure_data"
OUT = ROOT / "analysis" / "camera_ready" / "figures"
FONT = "DejaVu Sans"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Historical modules resolve paths against cwd at import time.
    previous = Path.cwd()
    try:
        os.chdir(SUP)
        spec.loader.exec_module(module)
    finally:
        os.chdir(previous)
    module.OUT_DIR = OUT
    return module


def draw_learning(module, cycles):
    assert not cycles.duplicated(["backbone_family", "condition", "macro_cycle"]).any()
    assert len(cycles.groupby(["backbone_family", "condition"])) == 35
    fig = plt.figure(figsize=(240/25.4, 48/25.4))
    # Keep the original 0:3 subplot slices, with no Panel B rows allocated.
    grid = fig.add_gridspec(3, 5, left=.075, right=.985, top=.80, bottom=.18,
                           hspace=0, wspace=.12)
    axes = module.draw_panel_a(fig, grid, cycles)
    # The historical annotation protruded from GPT into the neighboring facet.
    # Preserve its meaning as a shared footer, without covering any trajectory.
    for text in list(axes[0].texts):
        if text.get_text().startswith("Kept only private reserve"):
            text.remove()
    fig.text(.06, .035, "20 HP reference: only the private reserve retained",
             fontsize=6, color="#7F93A3", fontstyle="italic", ha="left")
    fig.text(.53, .035, "Cycle", fontsize=8, color="#262A2E", ha="center")
    handles = [patches.Patch(color=module.COND_COLORS[c], label=c) for c in module.CONDITION_ORDER]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .995),
               ncol=7, fontsize=6.5, frameon=False, handletextpad=.6, columnspacing=.8)
    # Compare each plotted trajectory directly to its frozen CSV series.
    checked = 0
    for bb, ax in zip(module.BACKBONE_ORDER, axes):
        trajectories = [line for line in ax.lines if len(line.get_xdata()) > 2]
        assert len(trajectories) == 7
        for condition, line in zip(module.CONDITION_ORDER, trajectories):
            rows = cycles[(cycles.backbone_family == bb) & (cycles.condition == condition)].sort_values("macro_cycle")
            assert np.array_equal(line.get_xdata(), rows.macro_cycle.to_numpy())
            assert np.allclose(line.get_ydata(), rows.A_i.to_numpy(), equal_nan=True)
            checked += 1
    assert all(text.get_fontfamily() == [FONT] for text in fig.findobj(Text))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width, f"Text clipped horizontally: {text.get_text()}"
        assert box.y0 >= 0 and box.y1 <= fig.bbox.height, f"Text clipped vertically: {text.get_text()}"
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT / f"figure3_learning_primary_A_only.{ext}",
                    dpi=600 if ext == "png" else 300, facecolor="white")
    plt.close(fig)
    return {"panels": "A only", "backbone_facets": len(axes),
            "trajectories_checked_against_source": checked, "source_rows": len(cycles)}


def check_fonts(pdf):
    report = subprocess.run(["pdffonts", str(pdf)], check=True, text=True, capture_output=True).stdout
    (OUT / f"{pdf.stem}_fonts.txt").write_text(report)
    entries = report.splitlines()[2:]
    assert entries, "No embedded PDF fonts detected"
    for entry in entries:
        assert "Type 3" not in entry, f"Forbidden Type 3 font: {entry}"
        assert "TrueType" in entry or "Type 1" in entry, entry
        assert re.search(r"\s+yes\s+yes\s+yes\s+\d+\s+\d+\s*$", entry), entry
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": FONT, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "pdf.use14corefonts": False,
                         "text.usetex": False, "mathtext.fontset": "dejavusans",
                         "svg.fonttype": "none"})
    source_files = [SOURCES / "fig_learning_trajectories_profiles.py",
                    SOURCES / "fig_negotiation_transition_heatmap.py"]
    data_files = [DATA / "fig_learning_A_trajectory.csv", DATA / "negotiation_heatmap_cells.csv"]
    originals = list((SUP / "results/fairness_audit/05_figures").glob("*")) + source_files + data_files
    before = {str(p): sha(p) for p in originals if p.is_file()}
    learning = load_module("original_learning", source_files[0])
    negotiation = load_module("original_negotiation", source_files[1])
    cycles, cells = (pd.read_csv(p) for p in data_files)
    fig3 = draw_learning(learning, cycles)
    assert len(cells) == 105
    assert not cells.duplicated(["metric", "system_condition", "backbone_family"]).any()
    # Reuse the original Figure 4 renderer, with only the output location and
    # global font embedding changed. Statistical estimates/markers are untouched.
    negotiation.draw_heatmap(cells)
    for ext in ("pdf", "png", "svg"):
        (OUT / f"fig_negotiation_transition_heatmap.{ext}").rename(
            OUT / f"figure4_negotiation_truetype.{ext}")
    fonts = {name: check_fonts(OUT / name) for name in
             ["figure3_learning_primary_A_only.pdf", "figure4_negotiation_truetype.pdf"]}
    assert all(sha(Path(p)) == digest for p, digest in before.items())
    manifest = {"figure3": fig3, "figure4": {"heatmap_cells": len(cells),
                "robust_direction_cells": int(cells.robust_direction.sum()), "original_renderer_reused": True},
                "font": FONT, "pdf_font_type": "embedded CID TrueType", "font_reports": fonts,
                "original_files_unchanged": len(before),
                "sources": {str(p.relative_to(ROOT)): sha(p) for p in source_files},
                "data": {str(p.relative_to(ROOT)): sha(p) for p in data_files},
                "generator_sha256": sha(Path(__file__))}
    (OUT / "verification_3_4.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
