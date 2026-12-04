"""Typer CLI for capture-tile: design, simulate, and audit."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Literal

import typer

from capture_tile.designer import DesignConfig, design_panel
from capture_tile.kmer_index import KmerIndex, dust_score, read_fasta
from capture_tile.simulator import _parse_panel_fasta, simulate_capture
from capture_tile.thermo import screen_hairpin, screen_self_dimer, tm_nn

app = typer.Typer(
    name="capture-tile",
    help="NGS hybrid-capture 120-mer probe panel designer, QC auditor, and coverage simulator.",
    no_args_is_help=True,
)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@app.command("design")
def cmd_design(
    bed: Annotated[Path, typer.Option("--bed", help="Target intervals BED file.")],
    fasta: Annotated[Path, typer.Option("--fasta", help="Reference genome FASTA file.")],
    out: Annotated[
        Path, typer.Option("--out", help="Output directory for panel FASTA/BED/QC TSV.")
    ],
    tiling: Annotated[
        Literal["1x", "2x", "4x"],
        typer.Option("--tiling", help="Candidate probe tiling density (1x, 2x, 4x)."),
    ] = "2x",
    target_tm: Annotated[float, typer.Option("--target-tm", help="Target panel Tm in C.")] = 72.0,
    tm_tol: Annotated[
        float, typer.Option("--tm-tol", help="Allowed +/- Tm band around target Tm.")
    ] = 2.5,
    max_off_target: Annotated[
        int, typer.Option("--max-off-target", help="Max off-target 15-mer hits per probe.")
    ] = 15,
    max_dust: Annotated[
        float, typer.Option("--max-dust", help="Max DUST low-complexity score.")
    ] = 20.0,
    min_coverage: Annotated[
        float, typer.Option("--min-coverage", help="Minimum target base coverage fraction.")
    ] = 0.99,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Design a QC-filtered, Tm-balanced 120-mer probe panel."""
    _configure_logging(verbose)
    cfg = DesignConfig(
        tiling=tiling,
        target_tm_c=target_tm,
        tm_tolerance_c=tm_tol,
        max_off_target_hits=max_off_target,
        max_dust_score=max_dust,
        min_coverage=min_coverage,
    )
    res = design_panel(bed_path=bed, fasta_path=fasta, out_dir=out, config=cfg)
    typer.echo(
        f"Designed {len(res.probes)} probes | "
        f"coverage={res.coverage_fraction * 100:.2f}% "
        f"({res.covered_target_bases}/{res.total_target_bases} bp) | "
        f"mean_tm={res.mean_tm_c:.2f} C (sd={res.tm_sd_c:.2f} C) | "
        f"mean_gc={res.mean_gc_pct:.2f}% | "
        f"rejected_ot={res.n_rejected_off_target}, rejected_dust={res.n_rejected_dust}"
    )
    typer.echo(f"Outputs written to: {out}")


@app.command("simulate")
def cmd_simulate(
    panel: Annotated[Path, typer.Option("--panel", help="Designed probe panel FASTA.")],
    out: Annotated[
        Path, typer.Option("--out", help="Output TSV path for per-probe simulation stats.")
    ],
    fasta: Annotated[
        Path | None,
        typer.Option("--fasta", help="Reference FASTA for off-target 15-mer competition."),
    ] = None,
    bed: Annotated[
        Path | None,
        typer.Option("--bed", help="Optional target BED for exact target interval mapping."),
    ] = None,
    depth: Annotated[
        float, typer.Option("--depth", help="Nominal sequencing depth (e.g. 100-1000).")
    ] = 500.0,
    sims: Annotated[
        int, typer.Option("--sims", help="Number of Monte Carlo simulations.")
    ] = 200,
    seed: Annotated[int, typer.Option("--seed", help="Random seed for reproducibility.")] = 42,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Run Monte Carlo hybrid-capture enrichment simulation on a probe panel."""
    _configure_logging(verbose)
    res = simulate_capture(
        panel_path=panel,
        fasta_path=fasta,
        bed_path=bed,
        depth=depth,
        n_sims=sims,
        seed=seed,
        out_path=out,
    )
    typer.echo(
        f"Simulated {res.n_probes} probes x {res.n_sims} runs @ {res.nominal_depth:.0f}x | "
        f"mean_cov={res.mean_target_coverage:.1f}x "
        f"[{res.target_coverage_ci_low:.1f}, {res.target_coverage_ci_high:.1f}] | "
        f"fold80={res.fold_80_penalty:.3f} "
        f"[{res.fold_80_ci_low:.3f}, {res.fold_80_ci_high:.3f}] | "
        f">=30x={res.pct_bases_ge_30x:.2f}% "
        f"[{res.pct_30x_ci_low:.2f}%, {res.pct_30x_ci_high:.2f}%] | "
        f"on_target={res.mean_on_target_fraction * 100:.2f}%"
    )
    typer.echo(f"Per-probe simulation table written to: {out}")


@app.command("audit")
def cmd_audit(
    panel: Annotated[Path, typer.Option("--panel", help="Probe panel FASTA to audit.")],
    fasta: Annotated[
        Path | None,
        typer.Option("--fasta", help="Optional reference FASTA for off-target 15-mer check."),
    ] = None,
    target_tm: Annotated[float, typer.Option("--target-tm", help="Expected panel Tm (C).")] = 72.0,
    tm_tol: Annotated[float, typer.Option("--tm-tol", help="Allowed +/- Tm tolerance (C).")] = 2.5,
    max_dust: Annotated[
        float, typer.Option("--max-dust", help="Maximum allowed DUST score.")
    ] = 20.0,
    max_off_target: Annotated[
        int,
        typer.Option("--max-off-target", help="Max off-target 15-mer hits (when --fasta given)."),
    ] = 15,
    min_gc: Annotated[float, typer.Option("--min-gc", help="Minimum allowed GC%.")] = 25.0,
    max_gc: Annotated[float, typer.Option("--max-gc", help="Maximum allowed GC%.")] = 75.0,
    min_hairpin_dg: Annotated[
        float, typer.Option("--min-hairpin-dg", help="Minimum allowed hairpin dG (kcal/mol).")
    ] = -6.0,
    hyb_formamide_pct: Annotated[
        float, typer.Option("--formamide", help="Hybridization buffer formamide %.")
    ] = 21.5,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    """Audit every probe in a panel FASTA; print QC table and exit 1 if any probe fails."""
    _configure_logging(verbose)
    entries = _parse_panel_fasta(panel)

    kmer_index: KmerIndex | None = None
    if fasta is not None:
        contigs = read_fasta(fasta)
        contig_lengths = {k: len(v) for k, v in contigs.items()}
        mask_map: dict[str, list[tuple[int, int]]] = {}
        for _, ch, s, e, _ in entries:
            if ch in contig_lengths and 0 <= s < e <= contig_lengths[ch]:
                mask_map.setdefault(ch, []).append((s, e))
        kmer_index = KmerIndex.from_fasta(fasta, k=15, mask_intervals=mask_map)

    header = (
        f"{'PROBE_ID':<12} {'LEN':>4} {'TM_C':>7} {'GC%':>6} "
        f"{'DUST':>6} {'HP_DG':>7} {'DM_DG':>7} {'OT_15':>6} {'STATUS':<8} {'REASONS'}"
    )
    typer.echo(header)
    typer.echo("-" * len(header))

    n_fail = 0
    for pid, _, _, _, seq in entries:
        reasons: list[str] = []
        if len(seq) != 120:
            reasons.append(f"len={len(seq)}!=120")
        if set(seq) - {"A", "C", "G", "T"}:
            reasons.append("non-ACGT")

        if not (set(seq) - {"A", "C", "G", "T"}) and len(seq) >= 2:
            tm_val = tm_nn(seq, formamide_pct=hyb_formamide_pct)
            gc_val = (seq.count("G") + seq.count("C")) / len(seq) * 100.0
            d_val = dust_score(seq, window=64)
            hp_dg = screen_hairpin(seq).dg_kcal_mol
            dm_dg = screen_self_dimer(seq).dg_kcal_mol
            ot_hits = kmer_index.off_target_hits(seq)[0] if kmer_index is not None else 0

            if abs(tm_val - target_tm) > tm_tol:
                reasons.append(f"tm={tm_val:.2f}")
            if gc_val < min_gc or gc_val > max_gc:
                reasons.append(f"gc={gc_val:.1f}%")
            if d_val > max_dust:
                reasons.append(f"dust={d_val:.1f}")
            if hp_dg < min_hairpin_dg:
                reasons.append(f"hairpin={hp_dg:.1f}")
            if kmer_index is not None and ot_hits > max_off_target:
                reasons.append(f"ot={ot_hits}")
        else:
            tm_val = 0.0
            gc_val = 0.0
            d_val = 0.0
            hp_dg = 0.0
            dm_dg = 0.0
            ot_hits = 0

        status = "PASS" if not reasons else "FAIL"
        if reasons:
            n_fail += 1
        reason_str = ",".join(reasons) if reasons else "-"
        ot_disp = str(ot_hits) if kmer_index is not None else "n/a"
        typer.echo(
            f"{pid:<12} {len(seq):>4} {tm_val:>7.2f} {gc_val:>6.2f} "
            f"{d_val:>6.2f} {hp_dg:>7.2f} {dm_dg:>7.2f} {ot_disp:>6} {status:<8} {reason_str}"
        )

    typer.echo(f"\nAudit summary: {len(entries) - n_fail}/{len(entries)} passed, {n_fail} failed.")
    if n_fail > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
