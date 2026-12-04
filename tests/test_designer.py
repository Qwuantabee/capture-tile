"""Tests for greedy + DP 120-mer probe designer and design/audit CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from capture_tile.cli import app
from capture_tile.designer import DesignConfig, design_panel, merge_intervals, read_bed


def _sample_balanced_dna(rng: np.random.Generator, length: int, gc_target: float = 0.50) -> str:
    seq: list[str] = []
    block = 30
    for pos in range(0, length, block):
        cur_len = min(block, length - pos)
        n_gc = max(0, min(cur_len, int(round(cur_len * gc_target))))
        n_at = cur_len - n_gc
        chunk = list(rng.choice(["G", "C"], size=n_gc)) + list(rng.choice(["A", "T"], size=n_at))
        rng.shuffle(chunk)
        seq.extend(chunk)
    return "".join(seq)


def test_design_20_interval_target_invariants(
    synthetic_20_target: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """Verify >=99% coverage, 120-bp probes, Tm band, determinism, and unique-region invariant."""
    bed_path, fasta_path = synthetic_20_target
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    cfg = DesignConfig(tiling="2x", target_tm_c=72.0, tm_tolerance_c=2.5)
    res_a = design_panel(bed_path=bed_path, fasta_path=fasta_path, out_dir=out_a, config=cfg)
    res_b = design_panel(bed_path=bed_path, fasta_path=fasta_path, out_dir=out_b, config=cfg)

    # 1. Coverage >= 99%
    assert res_a.coverage_fraction >= 0.99

    # 2. Every exported probe is exactly 120 bp and within Tm band 72.0 +/- 2.5 C
    for p in res_a.probes:
        assert len(p.sequence) == 120
        assert p.end - p.start == 120
        assert 69.5 <= p.tm_c <= 74.5
        assert p.dust_score <= cfg.max_dust_score
        assert p.off_target_hits <= cfg.max_off_target_hits

    # 3. Determinism
    assert res_a == res_b
    assert (out_a / "panel.fa").read_text() == (out_b / "panel.fa").read_text()
    assert (out_a / "panel.bed").read_text() == (out_b / "panel.bed").read_text()
    assert (out_a / "panel_qc.tsv").read_text() == (out_b / "panel_qc.tsv").read_text()

    # 4. Dropping a probe's unique region is impossible (every probe covers >=1 unique target base)
    raw_bed = read_bed(bed_path)
    contig_lens = {"chr1": 25_000, "chr2": 25_000}
    merged = merge_intervals(raw_bed, contig_lens)
    target_cov: dict[tuple[str, int, int], np.ndarray] = {
        iv: np.zeros(iv[2] - iv[1], dtype=np.int32) for iv in merged
    }
    for p in res_a.probes:
        for iv in merged:
            if iv[0] == p.chrom and not (p.end <= iv[1] or p.start >= iv[2]):
                os_ = max(p.start, iv[1]) - iv[1]
                oe_ = min(p.end, iv[2]) - iv[1]
                target_cov[iv][os_:oe_] += 1

    for p in res_a.probes:
        assert p.unique_bases > 0
        # Verify independently that dropping p strictly lowers covered base count
        unique_check = 0
        for iv, arr in target_cov.items():
            if iv[0] == p.chrom and not (p.end <= iv[1] or p.start >= iv[2]):
                os_ = max(p.start, iv[1]) - iv[1]
                oe_ = min(p.end, iv[2]) - iv[1]
                unique_check += int(np.count_nonzero(arr[os_:oe_] == 1))
        assert unique_check == p.unique_bases
        assert unique_check > 0

    # Verify exported QC TSV schema
    qc_df = pd.read_csv(out_a / "panel_qc.tsv", sep="\t")
    assert len(qc_df) == len(res_a.probes)
    for col in ("probe_id", "tm_c", "gc_pct", "off_target_hits", "dust_score", "unique_bases"):
        assert col in qc_df.columns


def test_designer_rejects_off_target_and_dust_spikes(tmp_path: Path) -> None:
    """Designer filters out probes hitting off-target 15-mer spikes and DUST repeats."""
    rng = np.random.default_rng(77)
    chrom = list(_sample_balanced_dna(rng, 4_000, gc_target=0.50))

    # Plant an off-target decoy at [3000, 3140) and copy into start of target [500, 540)
    decoy = list(_sample_balanced_dna(rng, 140, gc_target=0.50))
    chrom[3_000:3_140] = decoy
    chrom[500:540] = decoy[:40]
    # Plant a 40-bp low-complexity repeat at 3' tip of second target [1800, 2100)
    chrom[2_060:2_100] = list("CAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGCAGC")[:40]

    fa_path = tmp_path / "trap.fa"
    fa_path.write_text(f">chr1\n{''.join(chrom)}\n", encoding="utf-8")
    bed_path = tmp_path / "trap.bed"
    bed_path.write_text("chr1\t500\t860\tT1\nchr1\t1800\t2100\tT2\n", encoding="utf-8")

    # Wait: with small target, 40+40/660 is >1%, so test 4x tiling on a larger target or check
    # rejection counts directly with min_coverage=0.85 on this small 2-interval trap.
    res = design_panel(
        bed_path=bed_path,
        fasta_path=fa_path,
        config=DesignConfig(tiling="4x", min_coverage=0.85, max_off_target_hits=15),
    )
    assert res.n_rejected_off_target >= 1
    assert res.n_rejected_dust >= 1
    assert all(p.off_target_hits <= 15 for p in res.probes)
    assert all(p.dust_score <= 20.0 for p in res.probes)


def test_short_exon_and_cli_design_audit(tmp_path: Path) -> None:
    """Short (<120 bp) targets get centered 120-bp probes; CLI design and audit exit cleanly."""
    rng = np.random.default_rng(314)
    seq = _sample_balanced_dna(rng, 2_000, gc_target=0.50)
    fa_path = tmp_path / "short.fa"
    fa_path.write_text(f">chr1\n{seq}\n", encoding="utf-8")
    bed_path = tmp_path / "short.bed"
    bed_path.write_text(
        "chr1\t400\t480\tSHORT_EXON\nchr1\t900\t1260\tLONG_EXON\n", encoding="utf-8"
    )

    out_dir = tmp_path / "panel_out"
    runner = CliRunner()
    res_design = runner.invoke(
        app,
        [
            "design",
            "--bed",
            str(bed_path),
            "--fasta",
            str(fa_path),
            "--tiling",
            "2x",
            "--out",
            str(out_dir),
        ],
    )
    assert res_design.exit_code == 0, res_design.output
    assert (out_dir / "panel.fa").exists()

    res_audit_pass = runner.invoke(
        app,
        ["audit", "--panel", str(out_dir / "panel.fa"), "--fasta", str(fa_path)],
    )
    assert res_audit_pass.exit_code == 0, res_audit_pass.output
    assert "0 failed" in res_audit_pass.output

    # Append a failing low-complexity + wrong-length probe and verify audit exits 1
    bad_fa = tmp_path / "bad_panel.fa"
    bad_fa.write_text(
        (out_dir / "panel.fa").read_text() + f">BAD_PROBE\n{'A' * 100}\n",
        encoding="utf-8",
    )
    res_audit_fail = runner.invoke(app, ["audit", "--panel", str(bad_fa)])
    assert res_audit_fail.exit_code == 1
    assert "FAIL" in res_audit_fail.output
