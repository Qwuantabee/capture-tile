"""Greedy set-cover + dynamic-programming 120-mer hybrid-capture probe designer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from capture_tile.kmer_index import KmerIndex, dust_score, read_fasta
from capture_tile.thermo import screen_hairpin, screen_self_dimer, tm_nn

logger = logging.getLogger(__name__)

TILING_STRIDE: dict[str, int] = {
    "1x": 120,
    "2x": 60,
    "4x": 30,
}


class DesignConfig(BaseModel):
    """Configuration for hybrid-capture probe panel design."""

    model_config = ConfigDict(frozen=True)

    probe_length: int = Field(default=120, ge=60, le=200)
    tiling: Literal["1x", "2x", "4x"] = "2x"
    target_tm_c: float = 72.0
    tm_tolerance_c: float = 2.5
    min_coverage: float = Field(default=0.99, gt=0.0, le=1.0)
    max_off_target_hits: int = Field(default=15, ge=0)
    max_dust_score: float = Field(default=20.0, gt=0.0)
    na_mM: float = 50.0
    mg_mM: float = 1.5
    probe_nM: float = 250.0
    hyb_formamide_pct: float = 21.5
    kmer_size: int = 15


class ProbeRecord(BaseModel):
    """Designed 120-mer probe with QC metrics and coverage contribution."""

    model_config = ConfigDict(frozen=True)

    probe_id: str
    chrom: str
    start: int
    end: int
    sequence: str
    tm_c: float
    gc_pct: float
    off_target_hits: int
    off_target_density: float
    dust_score: float
    hairpin_dg: float
    dimer_dg: float
    unique_bases: int
    total_covered_bases: int


class DesignResult(BaseModel):
    """Summary and probe table returned by design_panel."""

    model_config = ConfigDict(frozen=True)

    probes: list[ProbeRecord]
    total_target_bases: int
    covered_target_bases: int
    coverage_fraction: float
    mean_tm_c: float
    tm_sd_c: float
    mean_gc_pct: float
    n_candidates_evaluated: int
    n_rejected_off_target: int
    n_rejected_dust: int


@dataclass(frozen=True)
class _Candidate:
    chrom: str
    start: int
    end: int
    seq: str
    tm: float
    gc: float
    off_target_hits: int
    off_target_density: float
    dust: float
    hairpin_dg: float
    dimer_dg: float
    in_band: bool
    # Coverage span indices per merged interval: (interval_idx, rel_start, rel_end)
    iv_idx: int
    rel_start: int
    rel_end: int


def read_bed(path: str | Path) -> list[tuple[str, int, int, str]]:
    """Parse a BED file into (chrom, start, end, name) tuples."""
    bed_path = Path(path)
    if not bed_path.exists():
        raise FileNotFoundError(f"BED file not found: {bed_path}")

    intervals: list[tuple[str, int, int, str]] = []
    with bed_path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith(("#", "track ", "browser ")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                raise ValueError(f"Invalid BED line {line_no} in {bed_path}: {raw!r}")
            chrom = parts[0]
            start = int(parts[1])
            end = int(parts[2])
            if start < 0 or end <= start:
                raise ValueError(f"Invalid BED interval {chrom}:{start}-{end} at line {line_no}")
            name = parts[3] if len(parts) >= 4 else f"{chrom}:{start}-{end}"
            intervals.append((chrom, start, end, name))
    if not intervals:
        raise ValueError(f"No intervals found in BED file: {bed_path}")
    return intervals


def merge_intervals(
    intervals: list[tuple[str, int, int, str]],
    contig_lengths: dict[str, int],
) -> list[tuple[str, int, int]]:
    """Validate and merge overlapping/adjacent BED intervals in deterministic order."""
    by_chrom: dict[str, list[tuple[int, int]]] = {}
    for chrom, start, end, _ in intervals:
        if chrom not in contig_lengths:
            raise ValueError(f"BED chromosome {chrom!r} not found in reference FASTA")
        if end > contig_lengths[chrom]:
            raise ValueError(
                f"BED interval {chrom}:{start}-{end} exceeds contig length {contig_lengths[chrom]}"
            )
        by_chrom.setdefault(chrom, []).append((start, end))

    merged: list[tuple[str, int, int]] = []
    for chrom in sorted(by_chrom):
        spans = sorted(by_chrom[chrom])
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((chrom, cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((chrom, cur_s, cur_e))
    return merged


def _probe_cost(cand: _Candidate, mu_tm: float, tm_tol: float) -> float:
    """Objective cost balancing Tm variance, balanced GC, and off-target/DUST cleanliness."""
    tm_pen = ((cand.tm - mu_tm) / max(0.5, tm_tol)) ** 2
    gc_pen = ((cand.gc - 0.50) / 0.15) ** 2
    ot_pen = cand.off_target_density
    dust_pen = cand.dust / 20.0
    return 1.0 + 4.0 * tm_pen + 2.0 * gc_pen + 1.0 * ot_pen + 0.25 * dust_pen


def _generate_candidate_coords(
    iv_start: int,
    iv_end: int,
    contig_len: int,
    probe_len: int,
    stride: int,
) -> list[tuple[int, int]]:
    """Generate 120-bp candidate coordinates covering [iv_start, iv_end) at given tiling."""
    if contig_len < probe_len:
        raise ValueError(f"Contig length {contig_len} < probe_length {probe_len}")

    iv_len = iv_end - iv_start
    coords: set[tuple[int, int]] = set()
    if iv_len <= probe_len:
        center = (iv_start + iv_end) // 2
        base_start = max(0, min(contig_len - probe_len, center - probe_len // 2))
        coords.add((base_start, base_start + probe_len))
        # Offer small local shifts for higher tiling densities so optimiser can avoid bad Tm/repeats
        if stride < probe_len:
            for offset in (-stride // 2, stride // 2, -stride, stride):
                s = base_start + offset
                if s >= 0 and s + probe_len <= contig_len:
                    e = s + probe_len
                    # Must still cover most/all of the short exon
                    if s <= iv_start and e >= iv_end:
                        coords.add((s, e))
    else:
        pos = iv_start
        while pos + probe_len <= iv_end:
            coords.add((pos, pos + probe_len))
            pos += stride
        # Ensure 3' tail of the target interval is covered
        tail_s = iv_end - probe_len
        coords.add((tail_s, iv_end))

    return sorted(coords)


def _dp_tile_interval(
    candidates: list[_Candidate],
    iv_len: int,
    mu_tm: float,
    tm_tol: float,
) -> list[_Candidate] | None:
    """Exact DP shortest-cost interval cover on a single merged target interval.

    Returns an ordered list of candidates covering [0, iv_len) with zero internal
    gap and minimum total objective cost, or None if exact 0-gap cover is impossible.
    """
    if not candidates or iv_len <= 0:
        return None

    ordered = sorted(candidates, key=lambda c: (c.rel_start, c.rel_end))
    m = len(ordered)
    inf = float("inf")
    dp_cost = [inf] * m
    dp_prev = [-1] * m

    for i, ci in enumerate(ordered):
        c_cost = _probe_cost(ci, mu_tm=mu_tm, tm_tol=tm_tol)
        if ci.rel_start == 0:
            dp_cost[i] = c_cost
            dp_prev[i] = -1
        for j in range(i):
            cj = ordered[j]
            if dp_cost[j] == inf:
                continue
            if cj.rel_end >= ci.rel_start and cj.rel_end < ci.rel_end:
                cand_cost = dp_cost[j] + c_cost
                if cand_cost < dp_cost[i]:
                    dp_cost[i] = cand_cost
                    dp_prev[i] = j

    best_end_idx = -1
    best_total = inf
    for i, ci in enumerate(ordered):
        if ci.rel_end == iv_len and dp_cost[i] < best_total:
            best_total = dp_cost[i]
            best_end_idx = i

    if best_end_idx == -1:
        return None

    chosen: list[_Candidate] = []
    cur = best_end_idx
    while cur != -1:
        chosen.append(ordered[cur])
        cur = dp_prev[cur]
    chosen.reverse()
    return chosen


def _greedy_cover(
    candidates: list[_Candidate],
    iv_lengths: list[int],
    min_coverage: float,
    target_tm: float,
    tm_tol: float,
) -> list[_Candidate]:
    """Greedy weighted set cover across target intervals."""
    total_bases = sum(iv_lengths)
    target_bases_needed = int(np.ceil(min_coverage * total_bases))
    covered = [np.zeros(length, dtype=bool) for length in iv_lengths]
    covered_count = 0

    selected: list[_Candidate] = []
    used_keys: set[tuple[str, int, int]] = set()

    def _run_greedy(pool: list[_Candidate], stop_at: int) -> None:
        nonlocal covered_count
        while covered_count < stop_at:
            best_cand: _Candidate | None = None
            best_score = -1.0
            best_gain = 0
            for cand in pool:
                key = (cand.chrom, cand.start, cand.end)
                if key in used_keys:
                    continue
                gain = int(
                    cand.rel_end - cand.rel_start - np.count_nonzero(
                        covered[cand.iv_idx][cand.rel_start : cand.rel_end]
                    )
                )
                if gain <= 0:
                    continue
                score = gain / _probe_cost(cand, mu_tm=target_tm, tm_tol=tm_tol)
                if score > best_score + 1e-12 or (
                    abs(score - best_score) <= 1e-12
                    and best_cand is not None
                    and (cand.chrom, cand.start, cand.end)
                    < (best_cand.chrom, best_cand.start, best_cand.end)
                ):
                    best_score = score
                    best_cand = cand
                    best_gain = gain
            if best_cand is None or best_gain <= 0:
                break
            used_keys.add((best_cand.chrom, best_cand.start, best_cand.end))
            covered[best_cand.iv_idx][best_cand.rel_start : best_cand.rel_end] = True
            covered_count += best_gain
            selected.append(best_cand)

    in_band = [c for c in candidates if c.in_band]
    # Try to cover up to 100% with in-band clean probes first
    _run_greedy(in_band, stop_at=total_bases)

    if covered_count < target_bases_needed:
        out_band = [c for c in candidates if not c.in_band]
        if out_band:
            logger.warning(
                "In-band probes covered %d/%d bases; falling back to %d out-of-band candidates",
                covered_count,
                total_bases,
                len(out_band),
            )
            _run_greedy(out_band, stop_at=target_bases_needed)

    return selected


def _prune_redundant(
    selected: list[_Candidate],
    iv_lengths: list[int],
    mu_tm: float,
    tm_tol: float,
) -> list[_Candidate]:
    """Remove any probe with 0 uniquely covered bases so every remaining probe is essential."""
    current = list(selected)
    cov_counts = [np.zeros(length, dtype=np.int32) for length in iv_lengths]
    for cand in current:
        cov_counts[cand.iv_idx][cand.rel_start : cand.rel_end] += 1

    while True:
        worst_idx = -1
        worst_cost = -1.0
        for idx, cand in enumerate(current):
            slice_cnt = cov_counts[cand.iv_idx][cand.rel_start : cand.rel_end]
            if np.all(slice_cnt >= 2):
                cost = _probe_cost(cand, mu_tm=mu_tm, tm_tol=tm_tol)
                if cost > worst_cost:
                    worst_cost = cost
                    worst_idx = idx
        if worst_idx == -1:
            break
        removed = current.pop(worst_idx)
        cov_counts[removed.iv_idx][removed.rel_start : removed.rel_end] -= 1

    return sorted(current, key=lambda c: (c.chrom, c.start, c.end))


def design_panel(
    bed_path: str | Path,
    fasta_path: str | Path,
    out_dir: str | Path | None = None,
    config: DesignConfig | None = None,
) -> DesignResult:
    """Design a QC-filtered, Tm-balanced 120-mer hybrid-capture probe panel."""
    cfg = config or DesignConfig()
    contigs = read_fasta(fasta_path)
    contig_lengths = {k: len(v) for k, v in contigs.items()}
    raw_intervals = read_bed(bed_path)
    merged = merge_intervals(raw_intervals, contig_lengths)
    iv_lengths = [e - s for _, s, e in merged]
    total_target_bases = sum(iv_lengths)

    # Mask target intervals when indexing background off-target 15-mers
    mask_map: dict[str, list[tuple[int, int]]] = {}
    for chrom, s, e in merged:
        mask_map.setdefault(chrom, []).append((s, e))
    kmer_index = KmerIndex.from_fasta(fasta_path, k=cfg.kmer_size, mask_intervals=mask_map)

    stride = TILING_STRIDE[cfg.tiling]
    clean_candidates: list[_Candidate] = []
    n_evaluated = 0
    n_rejected_ot = 0
    n_rejected_dust = 0

    for iv_idx, (chrom, iv_s, iv_e) in enumerate(merged):
        contig_seq = contigs[chrom]
        coords = _generate_candidate_coords(
            iv_start=iv_s,
            iv_end=iv_e,
            contig_len=len(contig_seq),
            probe_len=cfg.probe_length,
            stride=stride,
        )
        for p_start, p_end in coords:
            seq = contig_seq[p_start:p_end]
            n_evaluated += 1
            if len(seq) != cfg.probe_length or set(seq) - {"A", "C", "G", "T"}:
                continue

            d_score = dust_score(seq, window=64)
            if d_score > cfg.max_dust_score:
                n_rejected_dust += 1
                continue

            ot_hits, ot_density = kmer_index.off_target_hits(seq)
            if ot_hits > cfg.max_off_target_hits:
                n_rejected_ot += 1
                continue

            tm_val = tm_nn(
                seq,
                na_mM=cfg.na_mM,
                mg_mM=cfg.mg_mM,
                probe_nM=cfg.probe_nM,
                formamide_pct=cfg.hyb_formamide_pct,
            )
            gc_val = (seq.count("G") + seq.count("C")) / cfg.probe_length
            hp_dg = screen_hairpin(seq, na_mM=cfg.na_mM, mg_mM=cfg.mg_mM).dg_kcal_mol
            dm_dg = screen_self_dimer(seq, na_mM=cfg.na_mM, mg_mM=cfg.mg_mM).dg_kcal_mol
            rel_s = max(0, p_start - iv_s)
            rel_e = min(iv_e - iv_s, p_end - iv_s)

            clean_candidates.append(
                _Candidate(
                    chrom=chrom,
                    start=p_start,
                    end=p_end,
                    seq=seq,
                    tm=tm_val,
                    gc=gc_val,
                    off_target_hits=ot_hits,
                    off_target_density=ot_density,
                    dust=d_score,
                    hairpin_dg=hp_dg,
                    dimer_dg=dm_dg,
                    in_band=abs(tm_val - cfg.target_tm_c) <= cfg.tm_tolerance_c,
                    iv_idx=iv_idx,
                    rel_start=rel_s,
                    rel_end=rel_e,
                )
            )

    if not clean_candidates:
        raise ValueError("No valid candidate probes survived DUST and off-target filtering")

    # Phase 1: Greedy Set Cover
    greedy_selected = _greedy_cover(
        clean_candidates,
        iv_lengths=iv_lengths,
        min_coverage=cfg.min_coverage,
        target_tm=cfg.target_tm_c,
        tm_tol=cfg.tm_tolerance_c,
    )

    # Group candidates and greedy selection by interval for exact DP refinement
    in_band_by_iv: dict[int, list[_Candidate]] = {}
    for cand in clean_candidates:
        if cand.in_band:
            in_band_by_iv.setdefault(cand.iv_idx, []).append(cand)
    greedy_by_iv: dict[int, list[_Candidate]] = {}
    for cand in greedy_selected:
        greedy_by_iv.setdefault(cand.iv_idx, []).append(cand)

    def _refine_all(mu_tm: float) -> list[_Candidate]:
        refined: list[_Candidate] = []
        for iv_idx, iv_len in enumerate(iv_lengths):
            dp_sol = _dp_tile_interval(
                in_band_by_iv.get(iv_idx, []),
                iv_len=iv_len,
                mu_tm=mu_tm,
                tm_tol=cfg.tm_tolerance_c,
            )
            if dp_sol is not None:
                refined.extend(dp_sol)
            else:
                refined.extend(greedy_by_iv.get(iv_idx, []))
        return _prune_redundant(
            refined, iv_lengths=iv_lengths, mu_tm=mu_tm, tm_tol=cfg.tm_tolerance_c
        )

    pass1 = _refine_all(cfg.target_tm_c)
    if pass1:
        mean_tm_1 = float(np.mean([c.tm for c in pass1]))
        clamped_mu = max(
            cfg.target_tm_c - 0.5, min(cfg.target_tm_c + 0.5, mean_tm_1)
        )
        pass2 = _refine_all(clamped_mu)
        sd_1 = float(np.std([c.tm for c in pass1]))
        sd_2 = float(np.std([c.tm for c in pass2])) if pass2 else sd_1
        final_cands = pass2 if sd_2 <= sd_1 else pass1
    else:
        final_cands = pass1

    # Compute exact coverage and per-probe unique coverage contribution
    cov_counts = [np.zeros(length, dtype=np.int32) for length in iv_lengths]
    for cand in final_cands:
        cov_counts[cand.iv_idx][cand.rel_start : cand.rel_end] += 1

    covered_bases = sum(int(np.count_nonzero(arr > 0)) for arr in cov_counts)
    coverage_fraction = covered_bases / total_target_bases if total_target_bases > 0 else 0.0
    if coverage_fraction < cfg.min_coverage:
        raise RuntimeError(
            f"Achieved target coverage {coverage_fraction:.4f} < required {cfg.min_coverage:.4f}"
        )

    probes: list[ProbeRecord] = []
    for idx, cand in enumerate(final_cands, start=1):
        assert len(cand.seq) == cfg.probe_length
        slice_cnt = cov_counts[cand.iv_idx][cand.rel_start : cand.rel_end]
        unique_bases = int(np.count_nonzero(slice_cnt == 1))
        total_cov = cand.rel_end - cand.rel_start
        probes.append(
            ProbeRecord(
                probe_id=f"PROBE_{idx:04d}",
                chrom=cand.chrom,
                start=cand.start,
                end=cand.end,
                sequence=cand.seq,
                tm_c=round(cand.tm, 3),
                gc_pct=round(cand.gc * 100.0, 2),
                off_target_hits=cand.off_target_hits,
                off_target_density=round(cand.off_target_density, 4),
                dust_score=round(cand.dust, 3),
                hairpin_dg=round(cand.hairpin_dg, 3),
                dimer_dg=round(cand.dimer_dg, 3),
                unique_bases=unique_bases,
                total_covered_bases=total_cov,
            )
        )

    tms = np.array([p.tm_c for p in probes], dtype=np.float64)
    gcs = np.array([p.gc_pct for p in probes], dtype=np.float64)
    result = DesignResult(
        probes=probes,
        total_target_bases=total_target_bases,
        covered_target_bases=covered_bases,
        coverage_fraction=coverage_fraction,
        mean_tm_c=float(np.mean(tms)),
        tm_sd_c=float(np.std(tms)),
        mean_gc_pct=float(np.mean(gcs)),
        n_candidates_evaluated=n_evaluated,
        n_rejected_off_target=n_rejected_ot,
        n_rejected_dust=n_rejected_dust,
    )

    if out_dir is not None:
        export_panel(result, out_dir)

    return result


def export_panel(result: DesignResult, out_dir: str | Path) -> tuple[Path, Path, Path]:
    """Export synthesis-ready FASTA, BED, and QC TSV files."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fa_path = out_path / "panel.fa"
    bed_path = out_path / "panel.bed"
    qc_path = out_path / "panel_qc.tsv"

    with fa_path.open("w", encoding="utf-8") as fa_f:
        for p in result.probes:
            fa_f.write(
                f">{p.probe_id} chrom={p.chrom} start={p.start} end={p.end} "
                f"tm={p.tm_c:.2f} gc={p.gc_pct:.2f}\n{p.sequence}\n"
            )

    with bed_path.open("w", encoding="utf-8") as bed_f:
        for p in result.probes:
            score = max(0, min(1000, int(round(1000.0 * (1.0 - p.off_target_density)))))
            bed_f.write(f"{p.chrom}\t{p.start}\t{p.end}\t{p.probe_id}\t{score}\t+\n")

    df = pd.DataFrame([p.model_dump() for p in result.probes])
    df.to_csv(qc_path, sep="\t", index=False)
    logger.info("Exported %d probes to %s", len(result.probes), out_path)
    return fa_path, bed_path, qc_path
