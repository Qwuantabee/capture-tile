"""Monte Carlo convergence sweep for capture-tile.

The README's fold-80 and %>=30x rest on 200-400 simulation runs. With 200 runs
the interval on a proportion near 0.99 is roughly +-0.7 points, which is wider
than the gap between the 2x and 4x tiling arms (99.10% vs 99.55%). Running the
same panel far higher settles whether that ordering is real or MC noise.

Nothing here changes the committed numbers; it measures how much of them is
simulation error. Uses `simulate_capture`, which builds the off-target k-mer
index from the reference FASTA and BED (the from_probes entry point needs those
already built, and hand-building them is how a silent mis-score happens).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path("/home/ubuntu/.openclaw/workspace/coord/ops/bio_cpu_20261205/capture-tile")
sys.path.insert(0, str(ROOT / "src"))

from capture_tile.simulator import simulate_capture  # noqa: E402


def main():
    panel_fa = ROOT / "out/panel.fa"
    fasta = ROOT / "data/oncology_ref.fa"
    bed = ROOT / "data/oncology_50genes.bed"

    runs = [200, 500, 2000, 5000, 20000]
    rows = []
    for n in runs:
        t0 = time.time()
        res = simulate_capture(
            panel_path=panel_fa,
            fasta_path=fasta,
            bed_path=bed,
            depth=500.0,
            n_sims=n,
            seed=42,
        )
        el = time.time() - t0
        row = {
            "n_sims": n,
            "seconds": round(el, 2),
            "fold80": round(res.fold_80_penalty, 4),
            "fold80_lo": round(res.fold_80_ci_low, 4),
            "fold80_hi": round(res.fold_80_ci_high, 4),
            "pct30x": round(res.pct_bases_ge_30x, 3),
            "pct30x_lo": round(res.pct_30x_ci_low, 3),
            "pct30x_hi": round(res.pct_30x_ci_high, 3),
            "cov": round(res.mean_target_coverage, 2),
            "on_target": round(res.mean_on_target_fraction * 100, 2),
        }
        rows.append(row)
        print(row, flush=True)

    out = ROOT / "out/mc_convergence.json"
    out.write_text(json.dumps(rows, indent=2))

    print("\n=== interval width vs n_sims ===")
    print(f"{'n_sims':>8} {'sec':>8} {'fold80':>8} {'fold80 width':>14} "
          f"{'pct30x':>8} {'pct30x width':>14}")
    for r in rows:
        print(f"{r['n_sims']:>8} {r['seconds']:>8.1f} {r['fold80']:>8.4f} "
              f"{(r['fold80_hi'] - r['fold80_lo']):>14.4f} "
              f"{r['pct30x']:>8.3f} {(r['pct30x_hi'] - r['pct30x_lo']):>14.3f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
