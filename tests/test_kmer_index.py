"""Tests for 2-bit canonical 15-mer index and DUST low-complexity scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from capture_tile.kmer_index import (
    KmerIndex,
    canonical_code,
    dust_score,
    encode_kmer,
    extract_canonical_kmers,
    revcomp_code,
)
from capture_tile.thermo import revcomp


def test_revcomp_canonicalisation_is_exact() -> None:
    """Forward k-mer and its reverse complement encode to identical canonical 2-bit integers."""
    rng = np.random.default_rng(99)
    bases = np.array(["A", "C", "G", "T"])
    for _ in range(100):
        kmer = "".join(rng.choice(bases, size=15).tolist())
        rc = revcomp(kmer)
        assert encode_kmer(rc) == revcomp_code(encode_kmer(kmer), k=15)
        assert canonical_code(kmer) == canonical_code(rc)

    # Palindromic 14-mer has fwd == rc
    pal14 = "ACGTACGCGTACGT"
    assert encode_kmer(pal14) == revcomp_code(encode_kmer(pal14), k=14)


def test_background_probe_hits_and_random_probe_misses(tmp_path: Path) -> None:
    """A probe drawn from background hits completely; a random probe mostly misses."""
    rng = np.random.default_rng(7)
    bases = np.array(["A", "C", "G", "T"])
    bg_seq = "".join(rng.choice(bases, size=10_000).tolist())

    fa_path = tmp_path / "bg.fa"
    fa_path.write_text(f">bg1\n{bg_seq}\n", encoding="utf-8")

    idx = KmerIndex.from_fasta(fa_path, k=15)
    assert idx.n_unique_kmers > 9_500

    # Slice taken directly from background (forward and reverse complement)
    bg_probe = bg_seq[1_000:1_120]
    hits_fwd, dens_fwd = idx.off_target_hits(bg_probe)
    assert hits_fwd == 106
    assert dens_fwd == pytest.approx(1.0)

    hits_rc, dens_rc = idx.off_target_hits(revcomp(bg_probe))
    assert hits_rc == 106
    assert dens_rc == pytest.approx(1.0)
    assert idx.contains_kmer(bg_probe[:15]) is True

    # Independent random probe of length 120 almost certainly has <= 1 random 15-mer match
    rand_rng = np.random.default_rng(2025)
    rand_probe = "".join(rand_rng.choice(bases, size=120).tolist())
    rand_hits, rand_dens = idx.off_target_hits(rand_probe)
    assert rand_hits <= 2
    assert rand_dens < 0.05


def test_mask_intervals_excludes_target_from_off_target_index(tmp_path: Path) -> None:
    """Masking target intervals prevents target sequence 15-mers from registering as off-target."""
    rng = np.random.default_rng(42)
    bases = np.array(["A", "C", "G", "T"])
    contig = "".join(rng.choice(bases, size=2_000).tolist())
    fa_path = tmp_path / "ref.fa"
    fa_path.write_text(f">chr1\n{contig}\n", encoding="utf-8")

    idx = KmerIndex.from_fasta(fa_path, k=15, mask_intervals={"chr1": [(500, 700)]})
    target_probe = contig[520:640]
    hits, _ = idx.off_target_hits(target_probe)
    assert hits == 0


def test_dust_flags_repeat_and_passes_random() -> None:
    """DUST (window=64, threshold=20) flags low-complexity repeats and passes random DNA."""
    homopolymer = "A" * 120
    dinuc = "AT" * 60
    trinuc = "CAG" * 40
    assert dust_score(homopolymer, window=64) > 20.0
    assert dust_score(dinuc, window=64) > 20.0
    assert dust_score(trinuc, window=64) > 20.0

    rng = np.random.default_rng(11)
    bases = np.array(["A", "C", "G", "T"])
    random_seq = "".join(rng.choice(bases, size=120).tolist())
    assert dust_score(random_seq, window=64) < 20.0


def test_kmer_edge_cases() -> None:
    """Verify short/N-containing sequences and validation errors."""
    codes = extract_canonical_kmers("ACGTNNNNACGTACGTACGTACGT", k=15)
    assert codes.size == 2  # 16 valid bases at the end -> 2 overlapping 15-mers
    assert extract_canonical_kmers("ACGT", k=15).size == 0

    with pytest.raises(ValueError):
        encode_kmer("ACGTN")
    with pytest.raises(ValueError):
        KmerIndex(k=16)
    with pytest.raises(ValueError):
        dust_score("ACGTACGT", window=2)
