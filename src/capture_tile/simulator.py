"""Vectorized Monte Carlo hybrid-capture target-enrichment simulator."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from capture_tile.designer import merge_intervals, read_bed
from capture_tile.kmer_index import KmerIndex, read_fasta
from capture_tile.thermo import tm_nn

logger = logging.getLogger(__name__)

_HEADER_COORD_RE = re.compile(r"chrom=(\S+)\s+start=(\d+)\s+end=(\d+)")


class ProbeSimSummary(BaseModel):
    """Per-probe Monte Carlo simulation results with 95% confidence intervals."""

    model_config = ConfigDict(frozen=True)

    probe_id: str
    chrom: str
    start: int
    end: int
    tm_c: float
    gc_pct: float
    off_target_hits: int
    capture_efficiency: float
    mean_depth: float
    depth_ci_low: float
    depth_ci_high: float
    mean_on_target_frac: float
    on_target_ci_low: float
    on_target_ci_high: float


class SimulationResult(BaseModel):
    """Aggregate panel enrichment metrics across N Monte Carlo simulations."""

    model_config = ConfigDict(frozen=True)

    n_probes: int
    n_sims: int
    nominal_depth: float
    seed: int
    total_target_bases: int
    mean_target_coverage: float
    target_coverage_ci_low: float
    target_coverage_ci_high: float
    fold_80_penalty: float
    fold_80_ci_low: float
    fold_80_ci_high: float
    pct_bases_ge_30x: float
    pct_30x_ci_low: float
    pct_30x_ci_high: float
    mean_on_target_fraction: float
    on_target_ci_low: float
    on_target_ci_high: float
    probes: list[ProbeSimSummary]


def _parse_panel_fasta(
    panel_path: str | Path,
) -> list[tuple[str, str, int, int, str]]:
    """Read panel FASTA, extracting probe_id, chrom, start, end, and sequence."""
    path = Path(panel_path)
    if not path.exists():
        raise FileNotFoundError(f"Panel FASTA not found: {path}")

    entries: list[tuple[str, str, int, int, str]] = []
    cur_header: str | None = None
    chunks: list[str] = []

    def _flush() -> None:
        if cur_header is None:
            return
        seq = "".join(chunks).upper()
        parts = cur_header.split(None, 1)
        pid = parts[0]
        meta = parts[1] if len(parts) > 1 else ""
        match = _HEADER_COORD_RE.search(meta)
        if match:
            chrom = match.group(1)
            start = int(match.group(2))
            end = int(match.group(3))
        else:
            chrom = pid
            start = 0
            end = len(seq)
        entries.append((pid, chrom, start, end, seq))

    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                _flush()
                cur_header = line[1:].strip()
                chunks = []
            else:
                if cur_header is None:
                    raise ValueError(f"FASTA sequence before header in {path}")
                chunks.append(line)
    _flush()

    if not entries:
        raise ValueError(f"No probes found in panel FASTA: {path}")
    return entries


def _build_target_bins(
    probes: list[tuple[str, str, int, int, str]],
    target_intervals: list[tuple[str, int, int]] | None,
    bin_size: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition target bases into small bins and build (n_probes, n_bins) incidence matrix."""
    if target_intervals is not None:
        intervals = target_intervals
    else:
        # Merge probe spans per chrom
        by_chrom: dict[str, list[tuple[int, int]]] = {}
        for _, chrom, start, end, _ in probes:
            by_chrom.setdefault(chrom, []).append((start, end))
        intervals = []
        for chrom in sorted(by_chrom):
            spans = sorted(by_chrom[chrom])
            cs, ce = spans[0]
            for s, e in spans[1:]:
                if s <= ce:
                    ce = max(ce, e)
                else:
                    intervals.append((chrom, cs, ce))
                    cs, ce = s, e
            intervals.append((chrom, cs, ce))

    bin_chroms: list[str] = []
    bin_starts: list[int] = []
    bin_ends: list[int] = []
    for chrom, s, e in intervals:
        pos = s
        while pos < e:
            nxt = min(e, pos + bin_size)
            bin_chroms.append(chrom)
            bin_starts.append(pos)
            bin_ends.append(nxt)
            pos = nxt

    n_bins = len(bin_chroms)
    bin_lengths = np.array(
        [e - s for s, e in zip(bin_starts, bin_ends, strict=True)], dtype=np.float64
    )
    incidence = np.zeros((len(probes), n_bins), dtype=np.float64)

    # Index bins by chrom for fast overlap fill
    chrom_bin_ranges: dict[str, tuple[int, int]] = {}
    for idx, ch in enumerate(bin_chroms):
        if ch not in chrom_bin_ranges:
            chrom_bin_ranges[ch] = (idx, idx + 1)
        else:
            lo, _ = chrom_bin_ranges[ch]
            chrom_bin_ranges[ch] = (lo, idx + 1)

    b_starts_arr = np.array(bin_starts, dtype=np.int64)
    b_ends_arr = np.array(bin_ends, dtype=np.int64)

    for p_idx, (_, p_chrom, p_s, p_e, _) in enumerate(probes):
        if p_chrom not in chrom_bin_ranges:
            continue
        lo, hi = chrom_bin_ranges[p_chrom]
        ov_start = np.maximum(p_s, b_starts_arr[lo:hi])
        ov_end = np.minimum(p_e, b_ends_arr[lo:hi])
        ov = np.maximum(0, ov_end - ov_start)
        incidence[p_idx, lo:hi] = ov / bin_lengths[lo:hi]

    return bin_lengths, incidence


def _weighted_quantile_20(depths: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute weighted 20th percentile depth across bins for each simulation row."""
    n_sims = depths.shape[0]
    total_w = float(np.sum(weights))
    threshold = 0.20 * total_w
    out = np.empty(n_sims, dtype=np.float64)
    for s in range(n_sims):
        row = depths[s]
        order = np.argsort(row, kind="mergesort")
        cum_w = np.cumsum(weights[order])
        pos = int(np.searchsorted(cum_w, threshold, side="left"))
        pos = min(pos, len(order) - 1)
        out[s] = row[order[pos]]
    return out


def simulate_capture_from_probes(
    probes: list[tuple[str, str, int, int, str]],
    kmer_index: KmerIndex | None = None,
    target_intervals: list[tuple[str, int, int]] | None = None,
    depth: float = 500.0,
    n_sims: int = 200,
    seed: int = 42,
    na_mM: float = 50.0,
    mg_mM: float = 1.5,
    probe_nM: float = 250.0,
    hyb_formamide_pct: float = 21.5,
    out_path: str | Path | None = None,
) -> SimulationResult:
    """Run vectorized Monte Carlo hybrid-capture simulation on a probe list."""
    if not probes:
        raise ValueError("Probe list must be non-empty")
    if depth <= 0:
        raise ValueError(f"depth must be > 0, got {depth}")
    if n_sims <= 0:
        raise ValueError(f"n_sims must be > 0, got {n_sims}")

    n_probes = len(probes)
    tms = np.array(
        [
            tm_nn(
                seq,
                na_mM=na_mM,
                mg_mM=mg_mM,
                probe_nM=probe_nM,
                formamide_pct=hyb_formamide_pct,
            )
            for _, _, _, _, seq in probes
        ],
        dtype=np.float64,
    )
    gcs = np.array(
        [(seq.count("G") + seq.count("C")) / max(1, len(seq)) for _, _, _, _, seq in probes],
        dtype=np.float64,
    )

    ot_hits_arr = np.zeros(n_probes, dtype=np.int64)
    ot_dens_arr = np.zeros(n_probes, dtype=np.float64)
    if kmer_index is not None:
        for i, (_, _, _, _, seq) in enumerate(probes):
            hits, dens = kmer_index.off_target_hits(seq)
            ot_hits_arr[i] = hits
            ot_dens_arr[i] = dens

    # Physical capture efficiency components
    tm_med = float(np.median(tms))
    delta_tm = np.abs(tms - tm_med)
    # Logistic falloff as |Tm - median| increases beyond 3.5 C
    f_tm = 1.0 / (1.0 + np.exp((delta_tm - 3.5) / 1.2))
    # Quadratic GC penalty at extreme GC (<30% or >70%)
    f_gc = np.maximum(0.05, 1.0 - 6.0 * (gcs - 0.50) ** 2)
    # Off-target 15-mer competition penalty
    f_ot = 1.0 / (1.0 + 4.0 * ot_dens_arr)

    capture_eff = f_tm * f_gc * f_ot
    on_target_prob = np.clip(0.92 * f_ot, 0.05, 0.98)

    bin_lengths, incidence = _build_target_bins(probes, target_intervals=target_intervals)
    total_target_bases = int(np.sum(bin_lengths))

    rng = np.random.default_rng(seed)

    # Probe-to-probe hybridization dispersion across simulations
    disp = rng.gamma(shape=25.0, scale=1.0 / 25.0, size=(n_sims, n_probes))
    raw_weights = capture_eff[None, :] * disp
    row_sums = np.sum(raw_weights, axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise RuntimeError("Degenerate zero capture weights encountered during simulation")
    probs = raw_weights / row_sums

    # Scale sequencing budget relative to mean ideal efficiency so suboptimal panels lose depth
    mean_eff = float(np.mean(capture_eff))
    effective_depth = depth * (mean_eff / 0.90)
    total_fragments = max(n_probes, int(round(effective_depth * total_target_bases / 120.0)))

    pulled = np.vstack([rng.multinomial(total_fragments, probs[s]) for s in range(n_sims)])
    on_target_reads = rng.binomial(pulled, on_target_prob[None, :])
    probe_ot_frac = np.where(pulled > 0, on_target_reads / np.maximum(1, pulled), 0.0)

    # Map probe fragments to target bins + local Poisson fragment sampling noise
    expected_bin_depth = on_target_reads @ incidence
    bin_depths = rng.poisson(np.maximum(0.0, expected_bin_depth)).astype(np.float64)

    # Per-simulation summary metrics weighted by bin lengths
    w_norm = bin_lengths / np.sum(bin_lengths)
    sim_mean_cov = bin_depths @ w_norm
    sim_pct_30x = (bin_depths >= 30.0) @ w_norm * 100.0
    sim_p20 = _weighted_quantile_20(bin_depths, bin_lengths)
    sim_fold_80 = sim_mean_cov / np.maximum(0.1, sim_p20)

    total_pulled_sim = np.sum(pulled, axis=1)
    total_ot_sim = np.sum(on_target_reads, axis=1)
    sim_ot_frac = np.where(
        total_pulled_sim > 0, total_ot_sim / np.maximum(1, total_pulled_sim), 0.0
    )

    probe_summaries: list[ProbeSimSummary] = []
    for i, (pid, chrom, start, end, _) in enumerate(probes):
        d_col = on_target_reads[:, i].astype(np.float64)
        ot_col = probe_ot_frac[:, i]
        probe_summaries.append(
            ProbeSimSummary(
                probe_id=pid,
                chrom=chrom,
                start=start,
                end=end,
                tm_c=round(float(tms[i]), 3),
                gc_pct=round(float(gcs[i] * 100.0), 2),
                off_target_hits=int(ot_hits_arr[i]),
                capture_efficiency=round(float(capture_eff[i]), 4),
                mean_depth=round(float(np.mean(d_col)), 2),
                depth_ci_low=round(float(np.percentile(d_col, 2.5)), 2),
                depth_ci_high=round(float(np.percentile(d_col, 97.5)), 2),
                mean_on_target_frac=round(float(np.mean(ot_col)), 4),
                on_target_ci_low=round(float(np.percentile(ot_col, 2.5)), 4),
                on_target_ci_high=round(float(np.percentile(ot_col, 97.5)), 4),
            )
        )

    result = SimulationResult(
        n_probes=n_probes,
        n_sims=n_sims,
        nominal_depth=depth,
        seed=seed,
        total_target_bases=total_target_bases,
        mean_target_coverage=round(float(np.mean(sim_mean_cov)), 2),
        target_coverage_ci_low=round(float(np.percentile(sim_mean_cov, 2.5)), 2),
        target_coverage_ci_high=round(float(np.percentile(sim_mean_cov, 97.5)), 2),
        fold_80_penalty=round(float(np.mean(sim_fold_80)), 3),
        fold_80_ci_low=round(float(np.percentile(sim_fold_80, 2.5)), 3),
        fold_80_ci_high=round(float(np.percentile(sim_fold_80, 97.5)), 3),
        pct_bases_ge_30x=round(float(np.mean(sim_pct_30x)), 2),
        pct_30x_ci_low=round(float(np.percentile(sim_pct_30x, 2.5)), 2),
        pct_30x_ci_high=round(float(np.percentile(sim_pct_30x, 97.5)), 2),
        mean_on_target_fraction=round(float(np.mean(sim_ot_frac)), 4),
        on_target_ci_low=round(float(np.percentile(sim_ot_frac, 2.5)), 4),
        on_target_ci_high=round(float(np.percentile(sim_ot_frac, 97.5)), 4),
        probes=probe_summaries,
    )

    if out_path is not None:
        export_simulation(result, out_path)

    return result


def simulate_capture(
    panel_path: str | Path,
    fasta_path: str | Path | None = None,
    bed_path: str | Path | None = None,
    depth: float = 500.0,
    n_sims: int = 200,
    seed: int = 42,
    na_mM: float = 50.0,
    mg_mM: float = 1.5,
    probe_nM: float = 250.0,
    hyb_formamide_pct: float = 21.5,
    out_path: str | Path | None = None,
) -> SimulationResult:
    """Simulate hybrid-capture enrichment from a panel FASTA and optional reference FASTA/BED."""
    probes = _parse_panel_fasta(panel_path)

    target_intervals: list[tuple[str, int, int]] | None = None
    kmer_index: KmerIndex | None = None

    if fasta_path is not None:
        contigs = read_fasta(fasta_path)
        contig_lengths = {k: len(v) for k, v in contigs.items()}
        mask_map: dict[str, list[tuple[int, int]]] = {}
        if bed_path is not None:
            raw_bed = read_bed(bed_path)
            target_intervals = merge_intervals(raw_bed, contig_lengths)
            for ch, s, e in target_intervals:
                mask_map.setdefault(ch, []).append((s, e))
        else:
            for _, ch, s, e, _ in probes:
                if ch in contig_lengths and 0 <= s < e <= contig_lengths[ch]:
                    mask_map.setdefault(ch, []).append((s, e))
        kmer_index = KmerIndex.from_fasta(fasta_path, k=15, mask_intervals=mask_map)
    elif bed_path is not None:
        raw_bed = read_bed(bed_path)
        # Merge without contig upper bound check when FASTA is absent
        by_chrom: dict[str, list[tuple[int, int]]] = {}
        for ch, s, e, _ in raw_bed:
            by_chrom.setdefault(ch, []).append((s, e))
        target_intervals = []
        for ch in sorted(by_chrom):
            spans = sorted(by_chrom[ch])
            cs, ce = spans[0]
            for s, e in spans[1:]:
                if s <= ce:
                    ce = max(ce, e)
                else:
                    target_intervals.append((ch, cs, ce))
                    cs, ce = s, e
            target_intervals.append((ch, cs, ce))

    return simulate_capture_from_probes(
        probes=probes,
        kmer_index=kmer_index,
        target_intervals=target_intervals,
        depth=depth,
        n_sims=n_sims,
        seed=seed,
        na_mM=na_mM,
        mg_mM=mg_mM,
        probe_nM=probe_nM,
        hyb_formamide_pct=hyb_formamide_pct,
        out_path=out_path,
    )


def export_simulation(result: SimulationResult, out_path: str | Path) -> Path:
    """Write per-probe simulation results to TSV and log summary metrics."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([p.model_dump() for p in result.probes])
    df.to_csv(path, sep="\t", index=False)
    logger.info(
        "Wrote simulation table (%d probes, fold-80=%.3f, >=30x=%.2f%%) to %s",
        result.n_probes,
        result.fold_80_penalty,
        result.pct_bases_ge_30x,
        path,
    )
    return path
