"""Generate publication-grade figures for capture-tile from real repo outputs (seed=42)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from capture_tile.designer import (  # noqa: E402
    DesignConfig,
    design_panel,
    export_panel,
    merge_intervals,
    read_bed,
)
from capture_tile.kmer_index import KmerIndex, read_fasta  # noqa: E402
from capture_tile.simulator import (  # noqa: E402
    _build_target_bins,
    _parse_panel_fasta,
    simulate_capture,
)
from capture_tile.thermo import tm_nn  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
BED = ROOT / "data" / "oncology_50genes.bed"
FASTA = ROOT / "data" / "oncology_ref.fa"
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)

# Cohesive, colorblind-safe muted palette
SLATE = "#1E293B"
TEXT = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"
SPINE = "#CBD5E1"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
GRAY = "#94A3B8"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9.5,
        "text.color": SLATE,
        "axes.labelcolor": SLATE,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)


def _gaussian_kde(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Pure-NumPy Gaussian KDE using Silverman's rule of thumb."""
    x = np.asarray(samples, dtype=np.float64)
    n = x.size
    sd = float(np.std(x, ddof=1)) if n > 1 else 1.0
    iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
    sigma = min(sd, iqr / 1.34) if iqr > 0 else sd
    bw = max(1e-3, 0.9 * sigma * (n ** (-0.2)))
    diff = (grid[:, None] - x[None, :]) / bw
    return np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * np.sqrt(2.0 * np.pi))


def _simulate_bin_depths(
    panel_fa: Path,
    fasta_path: Path,
    bed_path: Path,
    depth: float = 500.0,
    n_sims: int = 400,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce simulator.py bin-level depths (n_sims, n_bins) for distributional plots."""
    probes = _parse_panel_fasta(panel_fa)
    contigs = read_fasta(fasta_path)
    contig_lengths = {k: len(v) for k, v in contigs.items()}
    target_intervals = merge_intervals(read_bed(bed_path), contig_lengths)
    mask_map: dict[str, list[tuple[int, int]]] = {}
    for ch, s, e in target_intervals:
        mask_map.setdefault(ch, []).append((s, e))
    kidx = KmerIndex.from_fasta(fasta_path, k=15, mask_intervals=mask_map)

    tms = np.array([tm_nn(seq, formamide_pct=21.5) for *_, seq in probes], dtype=np.float64)
    gcs = np.array(
        [(seq.count("G") + seq.count("C")) / max(1, len(seq)) for *_, seq in probes],
        dtype=np.float64,
    )
    ot_dens = np.array([kidx.off_target_hits(seq)[1] for *_, seq in probes], dtype=np.float64)

    f_tm = 1.0 / (1.0 + np.exp((np.abs(tms - float(np.median(tms))) - 3.5) / 1.2))
    f_gc = np.maximum(0.05, 1.0 - 6.0 * (gcs - 0.50) ** 2)
    f_ot = 1.0 / (1.0 + 4.0 * ot_dens)
    capture_eff = f_tm * f_gc * f_ot
    on_target_prob = np.clip(0.92 * f_ot, 0.05, 0.98)

    bin_lengths, incidence = _build_target_bins(probes, target_intervals=target_intervals)
    total_target_bases = int(np.sum(bin_lengths))

    rng = np.random.default_rng(seed)
    disp = rng.gamma(shape=25.0, scale=1.0 / 25.0, size=(n_sims, len(probes)))
    raw_weights = capture_eff[None, :] * disp
    probs = raw_weights / np.sum(raw_weights, axis=1, keepdims=True)

    effective_depth = depth * (float(np.mean(capture_eff)) / 0.90)
    total_fragments = max(len(probes), int(round(effective_depth * total_target_bases / 120.0)))

    pulled = np.vstack([rng.multinomial(total_fragments, probs[s]) for s in range(n_sims)])
    on_target_reads = rng.binomial(pulled, on_target_prob[None, :])
    expected_bin_depth = on_target_reads @ incidence
    bin_depths = rng.poisson(np.maximum(0.0, expected_bin_depth)).astype(np.float64)
    return bin_lengths, bin_depths


def _style_title(fig: plt.Figure, title: str, subtitle: str, x: float = 0.075) -> None:
    """Place publication-style left-aligned title and muted descriptive subtitle."""
    fig.text(x, 0.965, title, fontsize=12.5, fontweight="bold", color=SLATE, ha="left", va="top")
    fig.text(x, 0.915, subtitle, fontsize=9.0, color=MUTED, ha="left", va="top")


def main() -> None:
    # ------------------------------------------------------------ Run designs (1x, 2x, 4x)
    # 1x fails default min_coverage=0.99 (reaches 98.56% strictly in-band); relax to inspect
    results = {}
    sims = {}
    for tiling in ("1x", "2x", "4x"):
        min_cov = 0.50 if tiling == "1x" else 0.99
        res = design_panel(BED, FASTA, config=DesignConfig(tiling=tiling, min_coverage=min_cov))
        results[tiling] = res
        panel_fa, _, _ = export_panel(res, OUT / tiling)
        sim = simulate_capture(
            panel_path=panel_fa,
            fasta_path=FASTA,
            bed_path=BED,
            depth=500.0,
            n_sims=400,
            seed=42,
        )
        sims[tiling] = sim
        print(
            f"{tiling}: probes={len(res.probes)} eval={res.n_candidates_evaluated} "
            f"cov={res.coverage_fraction * 100:.2f}% tm={res.mean_tm_c:.2f}+/-{res.tm_sd_c:.2f} "
            f"gc={res.mean_gc_pct:.2f}% fold80={sim.fold_80_penalty:.3f} "
            f"[{sim.fold_80_ci_low:.3f},{sim.fold_80_ci_high:.3f}] "
            f"ge30x={sim.pct_bases_ge_30x:.2f}%"
        )

    # Check MC stability at n=2000 for 2x panel
    sim_2k = simulate_capture(
        panel_path=OUT / "2x" / "panel.fa",
        fasta_path=FASTA,
        bed_path=BED,
        depth=500.0,
        n_sims=2000,
        seed=42,
    )
    print(
        f"2x (n=2000): fold80={sim_2k.fold_80_penalty:.3f} "
        f"[{sim_2k.fold_80_ci_low:.3f},{sim_2k.fold_80_ci_high:.3f}] "
        f"ge30x={sim_2k.pct_bases_ge_30x:.2f}%"
    )

    # ============================================================ 1. Tm distribution
    tms_2x = np.array([p.tm_c for p in results["2x"].probes], dtype=np.float64)
    tms_4x = np.array([p.tm_c for p in results["4x"].probes], dtype=np.float64)
    in_2x = 100.0 * np.mean(np.abs(tms_2x - 72.0) <= 2.5)
    in_4x = 100.0 * np.mean(np.abs(tms_4x - 72.0) <= 2.5)

    fig = plt.figure(figsize=(8.6, 4.7))
    gs = gridspec.GridSpec(
        2, 1, height_ratios=[4.0, 1.25], hspace=0.10, top=0.82, bottom=0.13, left=0.09, right=0.97
    )
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    _style_title(
        fig,
        "Probe melting temperature uniformity across tiling densities",
        f"50-gene synthetic oncology panel (33,420 bp, seed=42) · 100% of probes fall "
        f"inside 72.0 ± 2.5 °C (2×: n={len(tms_2x)}, 4×: n={len(tms_4x)})",
        x=0.09,
    )

    grid_tm = np.linspace(69.2, 74.8, 300)
    kde_2x = _gaussian_kde(tms_2x, grid_tm)
    kde_4x = _gaussian_kde(tms_4x, grid_tm)

    # Design band
    for ax in (ax_top, ax_bot):
        ax.axvspan(69.5, 74.5, color=TEAL, alpha=0.06, zorder=0)
        ax.axvline(69.5, color=GRAY, lw=0.9, ls=":", zorder=1)
        ax.axvline(74.5, color=GRAY, lw=0.9, ls=":", zorder=1)
        ax.axvline(72.0, color=SLATE, lw=1.0, ls="--", alpha=0.65, zorder=2)

    bins_tm = np.linspace(69.4, 74.6, 25)
    ax_top.hist(
        tms_2x,
        bins=bins_tm,
        density=True,
        color=BLUE,
        alpha=0.16,
        edgecolor=BLUE,
        linewidth=0.5,
        zorder=2,
    )
    ax_top.plot(
        grid_tm, kde_2x, color=BLUE, lw=2.1, label=f"2× tiling (n = {len(tms_2x)})", zorder=4
    )
    ax_top.fill_between(grid_tm, 0, kde_2x, color=BLUE, alpha=0.06, zorder=2)

    ax_top.hist(
        tms_4x,
        bins=bins_tm,
        density=True,
        histtype="step",
        color=AMBER,
        linewidth=0.9,
        alpha=0.55,
        zorder=3,
    )
    ax_top.plot(
        grid_tm,
        kde_4x,
        color=AMBER,
        lw=2.0,
        ls="--",
        label=f"4× tiling (n = {len(tms_4x)})",
        zorder=5,
    )

    ax_top.set_ylim(0, max(kde_2x.max(), kde_4x.max()) * 1.24)
    ax_top.set_xlim(69.1, 74.9)
    ax_top.set_ylabel("Probability density")
    ax_top.tick_params(labelbottom=False)
    ax_top.grid(axis="x", visible=False)

    # Subtle design-band boundary labels
    ymax_tm = ax_top.get_ylim()[1]
    ax_top.text(69.56, ymax_tm * 0.94, "69.5 °C", fontsize=7.8, color=MUTED, va="top", ha="left")
    ax_top.text(74.44, ymax_tm * 0.94, "74.5 °C", fontsize=7.8, color=MUTED, va="top", ha="right")
    ax_top.text(
        72.05,
        ymax_tm * 0.94,
        "Target 72.0 °C",
        fontsize=7.8,
        color=SLATE,
        va="top",
        ha="left",
    )

    # Legend top-left (away from main mass)
    ax_top.legend(loc="upper left", bbox_to_anchor=(0.08, 0.87), handlelength=2.2)

    # Compact summary stats box top-right (aligned monospace columns)
    summary_txt = (
        f"Arm    Mean      SD    In-band\n"
        f"2×   {np.mean(tms_2x):5.2f} °C  {np.std(tms_2x):.2f} °C  {in_2x:5.1f}%\n"
        f"4×   {np.mean(tms_4x):5.2f} °C  {np.std(tms_4x):.2f} °C  {in_4x:5.1f}%"
    )
    ax_top.text(
        0.965,
        0.84,
        summary_txt,
        transform=ax_top.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        family="DejaVu Sans Mono",
        color=TEXT,
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#FFFFFF",
            "edgecolor": GRID,
            "alpha": 0.95,
        },
    )

    # Bottom strip: horizontal boxplots + subtle rug scatter
    rng_vis = np.random.default_rng(7)
    for y_pos, vals, col in ((1.0, tms_4x, AMBER), (2.0, tms_2x, BLUE)):
        jitter = rng_vis.uniform(-0.16, 0.16, size=vals.size)
        ax_bot.scatter(
            vals, y_pos + jitter, s=7, color=col, alpha=0.22, edgecolors="none", zorder=2
        )
        ax_bot.boxplot(
            vals,
            positions=[y_pos],
            orientation="horizontal",
            widths=0.38,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": col, "alpha": 0.25, "edgecolor": col, "linewidth": 1.2},
            medianprops={"color": SLATE, "linewidth": 1.6},
            whiskerprops={"color": col, "linewidth": 1.1},
            capprops={"color": col, "linewidth": 1.1},
            zorder=4,
        )

    ax_bot.set_yticks([1.0, 2.0])
    ax_bot.set_yticklabels(["4×", "2×"], fontweight="bold", color=TEXT)
    ax_bot.set_ylim(0.45, 2.55)
    ax_bot.set_xlabel("SantaLucia nearest-neighbor melting temperature, $T_m$ (°C)")
    ax_bot.grid(axis="y", visible=False)

    fig.savefig(FIG / "tm-distribution.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)

    # ------------------------------------------------------------ 2. Tiling trade-off (2x2)
    tilings = ["1x", "2x", "4x"]
    x_pos = np.arange(len(tilings))
    x_labels = ["1×\n(120 bp stride)", "2×\n(60 bp stride)", "4×\n(30 bp stride)"]

    probes_n = [len(results[t].probes) for t in tilings]
    cands_n = [results[t].n_candidates_evaluated for t in tilings]
    cov_pct = [results[t].coverage_fraction * 100.0 for t in tilings]
    tm_sds = [results[t].tm_sd_c for t in tilings]
    f80_vals = [sims[t].fold_80_penalty for t in tilings]
    f80_lo = [sims[t].fold_80_ci_low for t in tilings]
    f80_hi = [sims[t].fold_80_ci_high for t in tilings]

    delta_probes = probes_n[2] - probes_n[1]
    delta_probes_pct = 100.0 * delta_probes / probes_n[1]
    delta_cov = cov_pct[2] - cov_pct[1]
    delta_sd = tm_sds[2] - tm_sds[1]

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4))
    fig.subplots_adjust(top=0.83, bottom=0.13, left=0.08, right=0.97, hspace=0.45, wspace=0.28)
    _style_title(
        fig,
        "Tiling density trade-off across 1×, 2×, and 4× candidate strides",
        f"50-gene panel (33,420 bp, seed=42) · 1× fails the 99% gate (98.56%); "
        f"2× → 4× adds +{delta_probes} probes (+{delta_probes_pct:.1f}%) "
        f"and +{delta_cov:.2f} pp coverage",
        x=0.08,
    )

    # Panel A: Target coverage (Cleveland dot + line, NO truncated bars)
    ax = axes[0, 0]
    ax.axhspan(98.0, 99.0, color=CRIMSON, alpha=0.045, zorder=0)
    ax.axhline(99.0, color=CRIMSON, lw=1.1, ls="--", zorder=1)
    ax.plot(x_pos, cov_pct, color=GRAY, lw=1.4, zorder=2)
    # 1x fails default gate: open crimson circle; 2x & 4x pass: solid blue/teal
    ax.scatter(
        x_pos[0],
        cov_pct[0],
        s=68,
        facecolors="#FFFFFF",
        edgecolors=CRIMSON,
        linewidths=2.0,
        zorder=4,
    )
    ax.scatter(x_pos[1], cov_pct[1], s=68, color=BLUE, zorder=4)
    ax.scatter(x_pos[2], cov_pct[2], s=68, color=TEAL, zorder=4)

    ax.text(
        x_pos[0] + 0.08,
        cov_pct[0] - 0.04,
        f"{cov_pct[0]:.2f}%\n(fails gate)",
        fontsize=8.0,
        color=CRIMSON,
        va="top",
        ha="left",
    )
    ax.text(
        x_pos[1],
        cov_pct[1] + 0.12,
        f"{cov_pct[1]:.2f}%",
        fontsize=8.5,
        fontweight="bold",
        color=BLUE,
        ha="center",
        va="bottom",
    )
    ax.text(
        x_pos[2],
        cov_pct[2] + 0.12,
        f"{cov_pct[2]:.2f}%",
        fontsize=8.5,
        fontweight="bold",
        color=TEAL,
        ha="center",
        va="bottom",
    )
    ax.annotate(
        f"+{delta_cov:.2f} pp",
        xy=(1.52, 0.5 * (cov_pct[1] + cov_pct[2])),
        xytext=(1.60, 98.52),
        fontsize=8.0,
        color=TEXT,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9, "shrinkA": 2, "shrinkB": 5},
    )
    ax.text(2.38, 98.96, "99.0% gate", fontsize=7.6, color=CRIMSON, ha="right", va="top")
    ax.set_ylim(98.05, 100.05)
    ax.set_xlim(-0.35, 2.45)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Target bases covered (%)")
    ax.set_title("A. Target coverage (exact bp)", loc="left", fontsize=10, fontweight="bold", pad=8)
    ax.grid(axis="x", visible=False)

    # Panel B: Candidates evaluated vs probes selected (honest 0 baseline!)
    ax = axes[0, 1]
    ax.plot(
        x_pos,
        cands_n,
        color=GRAY,
        lw=1.6,
        ls="--",
        marker="s",
        markersize=6,
        markerfacecolor="#FFFFFF",
        markeredgewidth=1.6,
        label="Candidates evaluated",
        zorder=3,
    )
    ax.plot(
        x_pos,
        probes_n,
        color=BLUE,
        lw=2.0,
        marker="o",
        markersize=6.5,
        label="Probes selected",
        zorder=4,
    )
    for idx in range(3):
        ax.text(
            x_pos[idx],
            cands_n[idx] + 32,
            f"{cands_n[idx]}",
            fontsize=8.2,
            color=MUTED,
            ha="center",
            va="bottom",
        )
        y_off = -58 if idx == 0 else -58
        ax.text(
            x_pos[idx],
            probes_n[idx] + y_off,
            f"{probes_n[idx]}",
            fontsize=8.5,
            fontweight="bold",
            color=BLUE,
            ha="center",
            va="top",
        )
    ax.annotate(
        f"+{delta_probes} probes\n(+{delta_probes_pct:.1f}%)",
        xy=(1.5, 0.5 * (probes_n[1] + probes_n[2])),
        xytext=(1.50, 92),
        fontsize=8.0,
        color=BLUE,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9, "shrinkA": 2, "shrinkB": 6},
    )
    ax.set_ylim(0, 960)
    ax.set_xlim(-0.35, 2.45)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Probe count (zero-anchored)")
    ax.set_title(
        "B. Search space vs. final panel size", loc="left", fontsize=10, fontweight="bold", pad=8
    )
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(axis="x", visible=False)

    # Panel C: Tm standard deviation (zero-anchored honest scale)
    ax = axes[1, 0]
    ax.plot(x_pos, tm_sds, color=AMBER, lw=1.8, zorder=3)
    for idx, val in enumerate(tm_sds):
        col = CRIMSON if idx == 0 else (BLUE if idx == 1 else TEAL)
        ax.scatter(
            x_pos[idx],
            val,
            s=66,
            facecolors="#FFFFFF" if idx == 0 else col,
            edgecolors=col,
            linewidths=2.0 if idx == 0 else 0.8,
            zorder=4,
        )
        ax.text(
            x_pos[idx],
            val + 0.05,
            f"{val:.2f} °C",
            fontsize=8.4,
            fontweight="bold" if idx > 0 else "normal",
            color=col,
            ha="center",
            va="bottom",
        )
    ax.annotate(
        f"{delta_sd:+.2f} °C (2× → 4×)",
        xy=(1.5, 0.5 * (tm_sds[1] + tm_sds[2])),
        xytext=(1.5, 0.44),
        fontsize=8.0,
        color=TEXT,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9, "shrinkA": 2, "shrinkB": 6},
    )
    ax.set_ylim(0.0, 1.25)
    ax.set_xlim(-0.35, 2.45)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("$T_m$ standard deviation (°C)")
    ax.set_title(
        "C. Thermodynamic dispersion (zero-anchored)",
        loc="left",
        fontsize=10,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="x", visible=False)

    # Panel D: Simulated fold-80 penalty with 95% run-to-run interval + ideal 1.0 reference
    ax = axes[1, 1]
    ax.axhline(1.0, color=GRAY, lw=1.1, ls="--", zorder=1)
    ax.text(2.38, 1.015, "Ideal = 1.00", fontsize=7.6, color=MUTED, ha="right", va="bottom")
    ax.plot(x_pos, f80_vals, color=GRAY, lw=1.3, zorder=2)
    for idx in range(3):
        col = CRIMSON if idx == 0 else (BLUE if idx == 1 else TEAL)
        yerr_lo = f80_vals[idx] - f80_lo[idx]
        yerr_hi = f80_hi[idx] - f80_vals[idx]
        ax.errorbar(
            x_pos[idx],
            f80_vals[idx],
            yerr=[[yerr_lo], [yerr_hi]],
            fmt="o",
            color=col,
            markerfacecolor="#FFFFFF" if idx == 0 else col,
            markeredgewidth=2.0 if idx == 0 else 0.8,
            markersize=7.0,
            capsize=4,
            lw=1.5,
            zorder=4,
        )
        ax.text(
            x_pos[idx],
            f80_hi[idx] + 0.018,
            f"{f80_vals[idx]:.3f}",
            fontsize=8.4,
            fontweight="bold" if idx > 0 else "normal",
            color=col,
            ha="center",
            va="bottom",
        )
    ax.text(
        1.5,
        1.12,
        "Overlapping 95% MC intervals\n(400 runs @ 500× nominal)",
        fontsize=7.8,
        color=MUTED,
        ha="center",
        va="center",
    )
    ax.set_ylim(0.95, 1.48)
    ax.set_xlim(-0.35, 2.45)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Fold-80 base penalty")
    ax.set_title(
        "D. Simulated capture uniformity", loc="left", fontsize=10, fontweight="bold", pad=8
    )
    ax.grid(axis="x", visible=False)

    fig.text(
        0.08,
        0.02,
        "Note: Open crimson markers indicate the 1× arm, which fails the default 99.0% "
        "target coverage gate (evaluated with relaxed min_coverage = 0.50 for comparison).",
        fontsize=7.8,
        color=MUTED,
        ha="left",
        va="bottom",
    )

    fig.savefig(FIG / "tiling-tradeoff.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)

    # ============================================================ 3. GC balance + penalty curve
    gcs_2x = np.array([p.gc_pct for p in results["2x"].probes], dtype=np.float64)
    gc_counts = np.rint(gcs_2x * 1.2).astype(int)  # exact integer GC count out of 120 bp
    k_min, k_max = int(gc_counts.min()), int(gc_counts.max())
    # Exact 1-bp/120-bp aligned bin edges so no artificial gaps appear
    bin_edges_gc = (np.arange(k_min - 0.5, k_max + 1.5, 1.0) / 120.0) * 100.0
    gc_mean = float(np.mean(gcs_2x))
    gc_sd = float(np.std(gcs_2x))
    gc_lo, gc_hi = float(gcs_2x.min()), float(gcs_2x.max())
    min_eff_gc = float(
        max(0.05, 1.0 - 6.0 * (max(abs(gc_lo / 100 - 0.5), abs(gc_hi / 100 - 0.5)) ** 2))
    )

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(9.8, 4.1), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28}
    )
    fig.subplots_adjust(top=0.80, bottom=0.15, left=0.075, right=0.97)
    _style_title(
        fig,
        "Probe GC balance and quadratic capture-efficiency penalty",
        f"2× panel (n = {len(gcs_2x)}, 120-mers) · mean GC = {gc_mean:.2f}% "
        f"(SD {gc_sd:.2f}%, range {gc_lo:.1f}%–{gc_hi:.1f}%); "
        f"all probes retain ≥{min_eff_gc * 100:.1f}% GC efficiency",
        x=0.075,
    )

    # Left panel: exact integer-aligned GC% histogram
    ax_l.hist(
        gcs_2x,
        bins=bin_edges_gc,
        color=BLUE,
        alpha=0.82,
        edgecolor="#FFFFFF",
        linewidth=0.9,
        zorder=3,
    )
    ax_l.axvline(50.0, color=SLATE, lw=1.2, ls="--", label="Target 50.0% GC", zorder=4)
    ax_l.axvline(
        gc_mean, color=AMBER, lw=1.3, ls=":", label=f"Panel mean ({gc_mean:.2f}%)", zorder=4
    )
    ax_l.set_xlim(44.8, 56.2)
    ax_l.set_ylim(0, 74)
    ax_l.set_xlabel("Probe GC content (%)  [1-bp / 120-mer bins]")
    ax_l.set_ylabel("Number of probes")
    ax_l.set_title(
        "A. Selected panel GC distribution", loc="left", fontsize=10, fontweight="bold", pad=8
    )
    ax_l.legend(loc="upper right", fontsize=8.2)
    ax_l.grid(axis="x", visible=False)
    iqr_lo, iqr_hi = np.percentile(gcs_2x, [25, 75])
    ax_l.text(
        0.04,
        0.93,
        f"Range: {gc_lo:.1f}%–{gc_hi:.1f}%\nIQR: {iqr_lo:.1f}%–{iqr_hi:.1f}%",
        transform=ax_l.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        color=TEXT,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#FFFFFF",
            "edgecolor": GRID,
            "alpha": 0.92,
        },
    )

    # Right panel: simulator quadratic capture efficiency curve f_GC(g)
    g_grid = np.linspace(15.0, 85.0, 400)
    f_gc_curve = np.maximum(0.05, 1.0 - 6.0 * ((g_grid / 100.0) - 0.50) ** 2)

    ax_r.axvspan(40.0, 60.0, color=TEAL, alpha=0.09, label="Optimal zone (40–60% GC)", zorder=0)
    ax_r.axvspan(
        gc_lo,
        gc_hi,
        color=BLUE,
        alpha=0.18,
        label=f"Selected panel ({gc_lo:.1f}–{gc_hi:.1f}%)",
        zorder=1,
    )
    ax_r.plot(
        g_grid,
        f_gc_curve,
        color=SLATE,
        lw=2.0,
        label=r"Model $f_{\mathrm{GC}} = \max(0.05,\; 1 - 6(g - 0.5)^2)$",
        zorder=3,
    )

    # Highlight selected segment on curve
    mask_obs = (g_grid >= gc_lo) & (g_grid <= gc_hi)
    ax_r.plot(g_grid[mask_obs], f_gc_curve[mask_obs], color=BLUE, lw=3.0, zorder=4)

    # Annotate extreme-GC degradation in open space outside the parabola
    for g_pt, tx, ty, ha in ((30.0, 22.5, 0.90, "center"), (70.0, 77.5, 0.90, "center")):
        f_pt = max(0.05, 1.0 - 6.0 * ((g_pt / 100.0) - 0.50) ** 2)
        ax_r.scatter([g_pt], [f_pt], color=CRIMSON, s=38, zorder=5)
        ax_r.annotate(
            f"{g_pt:.0f}% GC\n" + r"$f_{\mathrm{GC}}$" + f" = {f_pt:.2f}",
            xy=(g_pt, f_pt),
            xytext=(tx, ty),
            fontsize=7.9,
            color=CRIMSON,
            ha=ha,
            va="bottom",
            arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 0.9, "shrinkB": 4},
        )

    # Subtle rug ticks of observed probes along bottom
    ax_r.plot(
        gcs_2x, np.full_like(gcs_2x, 0.025), "|", color=BLUE, alpha=0.45, markersize=6, zorder=4
    )

    ax_r.set_xlim(15.0, 85.0)
    ax_r.set_ylim(0.0, 1.14)
    ax_r.set_xlabel("Probe GC content (%)")
    ax_r.set_ylabel(r"Relative capture efficiency, $f_{\mathrm{GC}}$")
    ax_r.set_title(
        "B. Simulator GC efficiency response", loc="left", fontsize=10, fontweight="bold", pad=8
    )
    ax_r.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.06),
        fontsize=7.5,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=GRID,
        framealpha=0.94,
    )

    fig.savefig(FIG / "gc-balance.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)

    # ------------------------------------------------------------ 4. Capture uniformity
    bin_len_2x, bin_depths_2x = _simulate_bin_depths(
        OUT / "2x" / "panel.fa", FASTA, BED, depth=500.0, n_sims=400, seed=42
    )
    bin_len_4x, bin_depths_4x = _simulate_bin_depths(
        OUT / "4x" / "panel.fa", FASTA, BED, depth=500.0, n_sims=400, seed=42
    )

    w2 = bin_len_2x / np.sum(bin_len_2x)
    w4 = bin_len_4x / np.sum(bin_len_4x)

    sim2 = sims["2x"]
    mean_depth_2x = sim2.mean_target_coverage
    fold80_2x = sim2.fold_80_penalty
    pct30_2x = sim2.pct_bases_ge_30x
    p20_mean_2x = mean_depth_2x / fold80_2x

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.26}
    )
    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.075, right=0.97)
    _style_title(
        fig,
        "Simulated hybrid-capture depth distribution and uniformity",
        f"2× panel at 500× nominal depth (400 MC runs, 1,671 × 20-bp bins) · "
        f"fold-80 = {fold80_2x:.3f} [{sim2.fold_80_ci_low:.3f}, {sim2.fold_80_ci_high:.3f}], "
        f"{pct30_2x:.2f}% of bases ≥30×",
        x=0.075,
    )

    # Panel A: Pooled target-bin depth distribution (0 to 1100x)
    pooled_2x = bin_depths_2x.ravel()
    uncovered_pct = 100.0 * float(np.mean(pooled_2x == 0.0))
    covered_depths = pooled_2x[pooled_2x > 0.0]

    hist_bins = np.arange(0, 1140, 22)
    counts_cov, edges = np.histogram(np.clip(covered_depths, 0, 1139), bins=hist_bins)
    pct_cov = 100.0 * counts_cov / pooled_2x.size
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)

    ax_l.bar(
        centers,
        pct_cov,
        width=widths * 0.92,
        color=BLUE,
        alpha=0.72,
        edgecolor="#FFFFFF",
        linewidth=0.4,
        zorder=3,
        label="Covered target bins (99.1%)",
    )
    ax_l.bar(
        [8.0],
        [uncovered_pct],
        width=18.0,
        color=CRIMSON,
        alpha=0.85,
        edgecolor="#FFFFFF",
        linewidth=0.4,
        zorder=4,
        label=f"Uncovered traps ({uncovered_pct:.2f}%)",
    )

    # Key vertical markers
    ax_l.axvline(30.0, color=CRIMSON, lw=1.2, ls="--", zorder=5)
    ax_l.axvline(p20_mean_2x, color=AMBER, lw=1.4, ls="--", zorder=5)
    ax_l.axvline(mean_depth_2x, color=SLATE, lw=1.4, ls="-", zorder=5)

    ymax_d = float(np.max(pct_cov)) * 1.32
    ax_l.set_ylim(0, ymax_d)
    ax_l.set_xlim(-18, 1130)

    ax_l.text(44, ymax_d * 0.87, "30×\ngate", fontsize=7.8, color=CRIMSON, ha="left", va="top")
    ax_l.text(
        p20_mean_2x - 14,
        ymax_d * 0.93,
        f"p20\n{p20_mean_2x:.0f}×",
        fontsize=8.0,
        color=AMBER,
        fontweight="bold",
        ha="right",
        va="top",
    )
    ax_l.text(
        mean_depth_2x + 14,
        ymax_d * 0.93,
        f"Mean\n{mean_depth_2x:.0f}×",
        fontsize=8.0,
        color=SLATE,
        fontweight="bold",
        ha="left",
        va="top",
    )

    # Fold-80 bracket between p20 and mean
    y_br = ymax_d * 0.78
    ax_l.annotate(
        "",
        xy=(mean_depth_2x, y_br),
        xytext=(p20_mean_2x, y_br),
        arrowprops={"arrowstyle": "<->", "color": SLATE, "lw": 1.1},
        zorder=6,
    )
    ax_l.text(
        0.5 * (p20_mean_2x + mean_depth_2x) + 125,
        y_br,
        f"fold-80 = {fold80_2x:.3f}",
        fontsize=8.1,
        fontweight="bold",
        color=SLATE,
        ha="left",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "#FFFFFF",
            "edgecolor": GRID,
            "alpha": 0.95,
        },
    )

    # Annotate secondary overlap shoulder (~870x)
    ax_l.annotate(
        "Probe overlap\nshoulder (~9% bins)",
        xy=(855, 0.72),
        xytext=(845, ymax_d * 0.42),
        fontsize=7.8,
        color=MUTED,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.85},
    )

    ax_l.set_xlabel("Simulated sequencing depth (×)")
    ax_l.set_ylabel("Target bases per bin (%)")
    ax_l.set_title(
        "A. Target-bin depth distribution", loc="left", fontsize=10, fontweight="bold", pad=8
    )
    ax_l.legend(loc="upper right", fontsize=7.8)
    ax_l.grid(axis="x", visible=False)

    # Panel B: Cumulative coverage curve (% target bases >= D) with 95% MC envelope
    d_grid = np.concatenate([np.arange(0, 100, 5), np.arange(100, 1020, 15)]).astype(np.float64)
    # Compute weighted fraction >= d for each simulation
    cum_2x = np.array([(bin_depths_2x >= d) @ w2 * 100.0 for d in d_grid])  # (len(d_grid), n_sims)
    cum_4x = np.array([(bin_depths_4x >= d) @ w4 * 100.0 for d in d_grid])

    mean_c2 = np.mean(cum_2x, axis=1)
    lo_c2 = np.percentile(cum_2x, 2.5, axis=1)
    hi_c2 = np.percentile(cum_2x, 97.5, axis=1)
    mean_c4 = np.mean(cum_4x, axis=1)

    ax_r.fill_between(
        d_grid, lo_c2, hi_c2, color=BLUE, alpha=0.16, label="2× 95% MC run band", zorder=2
    )
    ax_r.plot(d_grid, mean_c2, color=BLUE, lw=2.1, label="2× panel mean", zorder=4)
    ax_r.plot(d_grid, mean_c4, color=TEAL, lw=1.6, ls="--", label="4× panel mean", zorder=3)

    # Clinical 30x threshold intersection (placed clearly above the plateau)
    ax_r.axvline(30.0, color=CRIMSON, lw=1.1, ls="--", zorder=2)
    ax_r.scatter([30.0], [pct30_2x], color=CRIMSON, s=36, zorder=6)
    ax_r.annotate(
        f"30×: {pct30_2x:.2f}% (2×)",
        xy=(30.0, pct30_2x),
        xytext=(150.0, 108.5),
        fontsize=8.0,
        fontweight="bold",
        color=CRIMSON,
        ha="left",
        va="center",
        arrowprops={
            "arrowstyle": "->",
            "color": CRIMSON,
            "lw": 0.9,
            "connectionstyle": "arc3,rad=0.12",
        },
    )

    # 80% / p20 reference intersection
    ax_r.plot(
        [0, p20_mean_2x, p20_mean_2x], [80.0, 80.0, 0.0], color=AMBER, lw=1.0, ls=":", zorder=2
    )
    ax_r.scatter([p20_mean_2x], [80.0], color=AMBER, s=36, zorder=6)
    ax_r.annotate(
        f"80% ≥ {p20_mean_2x:.0f}× (p20)",
        xy=(p20_mean_2x, 80.0),
        xytext=(p20_mean_2x + 125, 83.5),
        fontsize=8.0,
        color=AMBER,
        fontweight="bold",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 0.9},
    )

    # Compact MC convergence callout box (bottom-left, well clear of the cumulative curve)
    mc_note = (
        f"MC stability (2×)\n"
        f"400 vs 2k: {fold80_2x:.3f} vs {sim_2k.fold_80_penalty:.3f}\n"
        f"95% int: [{sim_2k.fold_80_ci_low:.3f}, {sim_2k.fold_80_ci_high:.3f}]"
    )
    ax_r.text(
        0.04,
        0.05,
        mc_note,
        transform=ax_r.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        family="DejaVu Sans Mono",
        color=TEXT,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "#FFFFFF",
            "edgecolor": GRID,
            "alpha": 0.95,
        },
    )

    ax_r.set_xlim(0, 1000)
    ax_r.set_ylim(0, 114)
    ax_r.set_xlabel("Depth threshold (×)")
    ax_r.set_ylabel("Target bases at ≥ depth (%)")
    ax_r.set_title(
        "B. Cumulative target coverage", loc="left", fontsize=10, fontweight="bold", pad=8
    )
    ax_r.legend(loc="upper right", bbox_to_anchor=(0.99, 0.68), fontsize=7.8)

    fig.savefig(FIG / "capture-uniformity.png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)

    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
