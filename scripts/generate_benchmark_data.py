#!/usr/bin/env python3
"""Generate deterministic synthetic 50-gene oncology panel benchmark data (seed=42)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ONCOLOGY_GENES: list[str] = [
    "TP53", "EGFR", "KRAS", "BRAF", "PIK3CA", "BRCA1", "BRCA2", "APC", "PTEN", "RB1",
    "ALK", "RET", "MET", "ERBB2", "IDH1", "IDH2", "NRAS", "HRAS", "MYC", "CDKN2A",
    "VHL", "STK11", "NF1", "NF2", "ATM", "CHEK2", "PALB2", "ARID1A", "SMAD4", "FBXW7",
    "NOTCH1", "CTNNB1", "FLT3", "NPM1", "DNMT3A", "TET2", "ASXL1", "JAK2", "KIT", "PDGFRA",
    "FGFR2", "FGFR3", "TERT", "MTOR", "TSC1", "TSC2", "MLH1", "MSH2", "MSH6", "PMS2",
]


def _sample_dna(rng: np.random.Generator, length: int, gc_prob: float) -> list[str]:
    at_prob = (1.0 - gc_prob) / 2.0
    gc_each = gc_prob / 2.0
    bases = np.array(["A", "C", "G", "T"])
    probs = [at_prob, gc_each, gc_each, at_prob]
    return rng.choice(bases, size=length, p=probs).tolist()


def _sample_balanced_exon(
    rng: np.random.Generator, length: int, gc_target: float = 0.50
) -> list[str]:
    """Sample coding-like sequence in 30-bp blocks with controlled GC variance."""
    seq: list[str] = []
    block = 30
    for pos in range(0, length, block):
        cur_len = min(block, length - pos)
        n_gc = int(round(cur_len * gc_target)) + int(rng.integers(-1, 2))
        n_gc = max(0, min(cur_len, n_gc))
        n_at = cur_len - n_gc
        chunk = list(rng.choice(["G", "C"], size=n_gc)) + list(rng.choice(["A", "T"], size=n_at))
        rng.shuffle(chunk)
        seq.extend(chunk)
    return seq


def generate_benchmark_data(out_dir: Path, seed: int = 42) -> None:
    """Create synthetic 5-chromosome reference FASTA, 50-gene target BED, and gene CSV."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_chroms = 5
    chrom_len = 60_000
    chroms: dict[str, list[str]] = {}
    for c_idx in range(1, n_chroms + 1):
        chroms[f"chr{c_idx}"] = _sample_dna(rng, chrom_len, gc_prob=0.43)

    bed_rows: list[tuple[str, int, int, str]] = []
    gene_rows: list[dict[str, str | int | float]] = []

    # Plant a 250-bp paralog decoy in intergenic chr5
    paralog_seq = _sample_balanced_exon(rng, 250, gc_target=0.51)
    chroms["chr5"][55_000:55_250] = paralog_seq

    # Plant a low-complexity trinucleotide repeat block in chr4 intergenic background
    repeat_unit = list("CAGCAGCAGCAGCAGCAGCAGCAG") * 5  # 120 bp
    chroms["chr4"][56_000 : 56_000 + len(repeat_unit)] = repeat_unit

    for g_idx, gene in enumerate(ONCOLOGY_GENES):
        c_idx = (g_idx // 10) + 1
        chrom = f"chr{c_idx}"
        local_idx = g_idx % 10
        base_pos = 2_000 + local_idx * 5_000

        exon_specs = [
            (base_pos, base_pos + int(rng.choice([240, 300, 360]))),
            (base_pos + 1_800, base_pos + 1_800 + int(rng.choice([300, 360, 420]))),
        ]

        total_bp = 0
        gc_counts = 0
        for ex_num, (start, end) in enumerate(exon_specs, start=1):
            ex_len = end - start
            # Slight per-gene GC variation around 50% (within 48%-52%)
            gc_target = float(rng.uniform(0.48, 0.52))
            ex_seq = _sample_balanced_exon(rng, ex_len, gc_target=gc_target)

            # Embed short boundary paralog/repeat traps on a few exons so filters fire
            # while maintaining >=99% global panel coverage.
            if g_idx in (48, 49) and ex_num == 1:
                ex_seq[:30] = paralog_seq[:30]
            if g_idx in (5, 19) and ex_num == 2:
                ex_seq[-36:] = repeat_unit[:36]

            chroms[chrom][start:end] = ex_seq
            bed_rows.append((chrom, start, end, f"{gene}_exon{ex_num}"))
            total_bp += ex_len
            gc_counts += sum(1 for b in ex_seq if b in ("G", "C"))

        gene_rows.append(
            {
                "gene": gene,
                "chrom": chrom,
                "n_exons": 2,
                "target_bp": total_bp,
                "mean_gc_pct": round(100.0 * gc_counts / total_bp, 2),
            }
        )

    fasta_path = out_dir / "oncology_ref.fa"
    with fasta_path.open("w", encoding="utf-8") as fa_f:
        for chrom, seq_list in chroms.items():
            fa_f.write(f">{chrom}\n")
            seq = "".join(seq_list)
            for i in range(0, len(seq), 80):
                fa_f.write(seq[i : i + 80] + "\n")

    bed_path = out_dir / "oncology_50genes.bed"
    with bed_path.open("w", encoding="utf-8") as bed_f:
        for chrom, start, end, name in bed_rows:
            bed_f.write(f"{chrom}\t{start}\t{end}\t{name}\n")

    csv_path = out_dir / "oncology_genes.csv"
    with csv_path.open("w", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(
            csv_f, fieldnames=["gene", "chrom", "n_exons", "target_bp", "mean_gc_pct"]
        )
        writer.writeheader()
        writer.writerows(gene_rows)

    print(
        f"Generated benchmark data in {out_dir}: "
        f"{len(chroms)} contigs ({sum(len(s) for s in chroms.values()):,} bp), "
        f"{len(bed_rows)} intervals across {len(ONCOLOGY_GENES)} genes"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"), help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    generate_benchmark_data(out_dir=args.out, seed=args.seed)


if __name__ == "__main__":
    main()
