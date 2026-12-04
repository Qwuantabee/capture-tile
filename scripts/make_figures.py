"""Generate README figures for capture-tile from real repo output (seed=42)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capture_tile.designer import DesignConfig, design_panel, export_panel  # noqa: E402
from capture_tile.simulator import simulate_capture  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})

BED = ROOT / "data" / "oncology_50genes.bed"
FASTA = ROOT / "data" / "oncology_ref.fa"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

results = {}
for tiling in ("2x", "4x"):
    r = design_panel(BED, FASTA, config=DesignConfig(tiling=tiling))
    results[tiling] = r
    export_panel(r, OUT / tiling)
    print(f"{tiling}: probes={len(r.probes)} cov={r.coverage_fraction:.4f} "
          f"tm={r.mean_tm_c:.2f} sd={r.tm_sd_c:.2f}")

# ---------------------------------------------------------------- 1. Tm distribution
fig, ax = plt.subplots(figsize=(7.0, 3.3))
for tiling, color in (("2x", "#1565c0"), ("4x", "#ef6c00")):
    tms = [p.tm_c for p in results[tiling].probes]
    ax.hist(tms, bins=28, alpha=0.6, label=f"{tiling} panel (n={len(tms)})", color=color)
ax.axvspan(72 - 2.5, 72 + 2.5, color="#2e7d32", alpha=0.10, label="design band 72 ± 2.5 °C")
ax.axvline(72, color="#2e7d32", lw=1.0, ls="--")
ax.set_xlabel("Probe melting temperature Tm (°C)")
ax.set_ylabel("Probe count")
ax.set_title("Panel Tm uniformity: every probe inside the design band", fontsize=9)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "tm-distribution.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2. Tiling tradeoff
tilings = ["2x", "4x"]
probes = [len(results[t].probes) for t in tilings]
cov = [results[t].coverage_fraction * 100 for t in tilings]
tmsd = [results[t].tm_sd_c for t in tilings]

fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.9))
for ax, vals, title, unit, color in zip(
    axes,
    [probes, cov, tmsd],
    ["Probes selected", "Target coverage", "Tm standard deviation"],
    ["count", "%", "°C"],
    ["#1565c0", "#2e7d32", "#ef6c00"],
    strict=True,
):
    bars = ax.bar(tilings, vals, color=color, width=0.55)
    ax.set_title(title, fontsize=8.5)
    ax.set_ylabel(unit)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if unit != "count" else f"{v:.0f}",
                ha="center", va="bottom", fontsize=7.5)
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.6 or max(abs(hi) * 0.1, 0.5)
    ax.set_ylim(max(0, lo - pad), hi + pad)
fig.suptitle("Tiling density tradeoff: more probes buy little coverage", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "tiling-tradeoff.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. Coverage uniformity
panel_fa = OUT / "2x" / "panel.fa"
if not panel_fa.exists():
    raise FileNotFoundError(f"expected exported panel at {panel_fa}")
sim = simulate_capture(
    panel_path=panel_fa,
    fasta_path=FASTA,
    bed_path=BED,
    depth=500.0,
    n_sims=400,
    seed=42,
)
fold80 = sim.fold_80_penalty
pct30 = sim.pct_bases_ge_30x

fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1))
ax = axes[0]
ax.bar(["observed", "ideal"], [fold80, 1.0], color=["#1565c0", "#b0bec5"], width=0.5)
ax.set_ylabel("Fold-80 penalty (1.0 = perfect)")
ax.set_title(f"Uniformity: fold-80 = {fold80:.3f}", fontsize=9)
for i, v in enumerate([fold80, 1.0]):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, max(fold80, 1.0) * 1.25)

ax = axes[1]
ax.bar(["≥30× coverage", "below 30×"], [pct30, 100 - pct30],
       color=["#2e7d32", "#c62828"], width=0.5)
ax.set_ylabel("% of target bases")
ax.set_title(f"Depth adequacy: {pct30:.1f}% at ≥30×", fontsize=9)
ax.set_ylim(0, 115)
for i, v in enumerate([pct30, 100 - pct30]):
    ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
fig.suptitle("Hybrid-capture simulation at 500× nominal, 400 Monte Carlo runs", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "capture-uniformity.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 4. GC balance
fig, ax = plt.subplots(figsize=(6.4, 3.2))
gcs = [p.gc_pct for p in results["2x"].probes]
ax.hist(gcs, bins=26, color="#6a1b9a", alpha=0.75)
ax.axvline(50, color="#c62828", lw=1.2, ls="--", label="ideal 50% GC")
ax.set_xlabel("Probe GC content (%)")
ax.set_ylabel("Probe count")
ax.set_title(f"GC balance across {len(gcs)} probes (2× panel)", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "gc-balance.png", bbox_inches="tight")
plt.close(fig)

print(f"figures written to {FIG}")
print(f"fold80={fold80:.4f} pct30={pct30:.4f}")
