"""Pytest fixtures and sys.path setup for capture-tile."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def sample_balanced_dna(rng: np.random.Generator, length: int, gc_target: float = 0.50) -> str:
    """Generate deterministic balanced DNA in 30-bp blocks."""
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


@pytest.fixture()
def synthetic_20_target(tmp_path: Path) -> tuple[Path, Path]:
    """Create a 2-contig reference FASTA and 20-interval target BED for testing."""
    rng = np.random.default_rng(12345)
    chr1 = list(sample_balanced_dna(rng, 25_000, gc_target=0.43))
    chr2 = list(sample_balanced_dna(rng, 25_000, gc_target=0.43))

    # Plant a 200-bp intergenic paralog decoy on chr2
    paralog = list(sample_balanced_dna(rng, 200, gc_target=0.50))
    chr2[22_000:22_200] = paralog

    bed_lines: list[str] = []
    for idx in range(10):
        s1 = 500 + idx * 2_000
        e1 = s1 + (240 if idx % 2 == 0 else 360)
        chr1[s1:e1] = list(sample_balanced_dna(rng, e1 - s1, gc_target=0.50))
        bed_lines.append(f"chr1\t{s1}\t{e1}\tTARGET_{idx + 1:02d}")

        s2 = 500 + idx * 2_000
        e2 = s2 + (300 if idx % 2 == 0 else 240)
        chr2[s2:e2] = list(sample_balanced_dna(rng, e2 - s2, gc_target=0.50))
        bed_lines.append(f"chr2\t{s2}\t{e2}\tTARGET_{idx + 11:02d}")

    fasta_path = tmp_path / "ref.fa"
    fasta_path.write_text(
        f">chr1\n{''.join(chr1)}\n>chr2\n{''.join(chr2)}\n",
        encoding="utf-8",
    )
    bed_path = tmp_path / "targets.bed"
    bed_path.write_text("\n".join(bed_lines) + "\n", encoding="utf-8")
    return bed_path, fasta_path
