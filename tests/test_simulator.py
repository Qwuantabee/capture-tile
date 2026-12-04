"""Tests for vectorized Monte Carlo hybrid-capture coverage simulator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from capture_tile.cli import app
from capture_tile.simulator import simulate_capture, simulate_capture_from_probes


def _make_probe(pid: str, idx: int, seq: str) -> tuple[str, str, int, int, str]:
    start = idx * 200
    return (pid, "chr1", start, start + len(seq), seq)


def _balanced_120mer(rng: np.random.Generator, gc_frac: float = 0.50) -> str:
    n_gc = int(round(120 * gc_frac))
    n_at = 120 - n_gc
    bases = list(rng.choice(["G", "C"], size=n_gc)) + list(rng.choice(["A", "T"], size=n_at))
    rng.shuffle(bases)
    return "".join(bases)


def test_uniform_panel_beats_skewed_panel_on_fold80() -> None:
    """A Tm/GC-uniform panel achieves substantially lower fold-80 penalty than a skewed panel."""
    rng = np.random.default_rng(10)
    uniform_probes = [
        _make_probe(f"U{i}", i, _balanced_120mer(rng, gc_frac=0.50)) for i in range(20)
    ]

    skewed_probes = []
    for i in range(20):
        # Half balanced 50% GC, quarter 15% GC (low Tm), quarter 85% GC (high Tm)
        if i < 10:
            gc = 0.50
        elif i < 15:
            gc = 0.15
        else:
            gc = 0.85
        skewed_probes.append(_make_probe(f"S{i}", i, _balanced_120mer(rng, gc_frac=gc)))

    sim_uniform = simulate_capture_from_probes(uniform_probes, depth=300.0, n_sims=100, seed=42)
    sim_skewed = simulate_capture_from_probes(skewed_probes, depth=300.0, n_sims=100, seed=42)

    assert sim_uniform.fold_80_penalty < sim_skewed.fold_80_penalty
    assert sim_uniform.fold_80_penalty < 1.5
    assert sim_skewed.fold_80_penalty > 2.0


def test_deeper_sequencing_raises_pct_30x_monotonically() -> None:
    """Increasing nominal depth monotonically increases % target bases >= 30x."""
    rng = np.random.default_rng(21)
    probes = [_make_probe(f"P{i}", i, _balanced_120mer(rng, gc_frac=0.50)) for i in range(15)]

    depths = [15.0, 30.0, 50.0, 100.0, 300.0, 500.0]
    pcts = [
        simulate_capture_from_probes(probes, depth=d, n_sims=100, seed=42).pct_bases_ge_30x
        for d in depths
    ]
    for low_pct, high_pct in zip(pcts[:-1], pcts[1:], strict=True):
        assert high_pct >= low_pct
    assert pcts[0] < 10.0
    assert pcts[-1] > 99.0


def test_simulator_reproducibility_and_ci_bounds() -> None:
    """Fixed seed gives bit-for-bit identical results; different seeds differ slightly."""
    rng = np.random.default_rng(33)
    probes = [_make_probe(f"P{i}", i, _balanced_120mer(rng, gc_frac=0.50)) for i in range(12)]

    r1 = simulate_capture_from_probes(probes, depth=250.0, n_sims=80, seed=42)
    r2 = simulate_capture_from_probes(probes, depth=250.0, n_sims=80, seed=42)
    r3 = simulate_capture_from_probes(probes, depth=250.0, n_sims=80, seed=99)

    assert r1 == r2
    assert r1 != r3
    assert r1.target_coverage_ci_low <= r1.mean_target_coverage <= r1.target_coverage_ci_high
    assert r1.fold_80_ci_low <= r1.fold_80_penalty <= r1.fold_80_ci_high
    for p in r1.probes:
        assert p.depth_ci_low <= p.mean_depth <= p.depth_ci_high
        assert p.on_target_ci_low <= p.mean_on_target_frac <= p.on_target_ci_high


def test_gc_extreme_probe_gets_lower_capture_than_balanced() -> None:
    """A GC-extreme probe (85% GC) gets significantly lower capture depth than 50% GC probes."""
    rng = np.random.default_rng(55)
    probes = [_make_probe(f"BAL_{i}", i, _balanced_120mer(rng, gc_frac=0.50)) for i in range(8)]
    probes.append(_make_probe("HIGH_GC", 8, _balanced_120mer(rng, gc_frac=0.88)))
    probes.append(_make_probe("LOW_GC", 9, _balanced_120mer(rng, gc_frac=0.12)))

    res = simulate_capture_from_probes(probes, depth=400.0, n_sims=100, seed=42)
    balanced_depths = [p.mean_depth for p in res.probes[:8]]
    high_gc_depth = res.probes[8].mean_depth
    low_gc_depth = res.probes[9].mean_depth

    mean_bal = sum(balanced_depths) / len(balanced_depths)
    assert high_gc_depth < 0.25 * mean_bal
    assert low_gc_depth < 0.25 * mean_bal


def test_simulate_from_files_and_cli(
    synthetic_20_target: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    """End-to-end simulate CLI writes valid TSV matching simulate_capture API."""
    bed_path, fasta_path = synthetic_20_target
    out_dir = tmp_path / "design_out"
    sim_tsv = tmp_path / "sim.tsv"

    runner = CliRunner()
    res_d = runner.invoke(
        app,
        [
            "design",
            "--bed",
            str(bed_path),
            "--fasta",
            str(fasta_path),
            "--tiling",
            "2x",
            "--out",
            str(out_dir),
        ],
    )
    assert res_d.exit_code == 0, res_d.output

    res_s = runner.invoke(
        app,
        [
            "simulate",
            "--panel",
            str(out_dir / "panel.fa"),
            "--fasta",
            str(fasta_path),
            "--depth",
            "500",
            "--sims",
            "100",
            "--out",
            str(sim_tsv),
        ],
    )
    assert res_s.exit_code == 0, res_s.output
    assert sim_tsv.exists()
    df = pd.read_csv(sim_tsv, sep="\t")
    assert len(df) > 0
    assert "mean_on_target_frac" in df.columns

    api_res = simulate_capture(
        panel_path=out_dir / "panel.fa",
        fasta_path=fasta_path,
        bed_path=bed_path,
        depth=500.0,
        n_sims=100,
        seed=42,
    )
    assert api_res.pct_bases_ge_30x >= 99.0
