"""Tests for SantaLucia (1998) nearest-neighbour thermodynamics and structure screening."""

from __future__ import annotations

import numpy as np
import pytest

from capture_tile.thermo import (
    analyze_duplex,
    dG,
    dg_duplex,
    monovalent_equivalent_mM,
    revcomp,
    screen_hairpin,
    screen_self_dimer,
    tm_nn,
)


def test_known_oligo_tm_within_published_values() -> None:
    """Published SantaLucia (1998) 1 M Na+, 100 uM oligo Tm predictions match +/-1.0 C."""
    # Drew-Dickerson dodecamer (self-complementary): published ~73.5 C at 1 M NaCl, 100 uM
    tm_dd = tm_nn("CGCGAATTCGCG", na_mM=1000.0, mg_mM=0.0, probe_nM=100_000.0)
    assert abs(tm_dd - 73.3) <= 1.0

    # GGAATTCC (self-complementary 8-mer): published ~43.5 C at 1 M NaCl, 100 uM
    tm_eco = tm_nn("GGAATTCC", na_mM=1000.0, mg_mM=0.0, probe_nM=100_000.0)
    assert abs(tm_eco - 43.5) <= 1.0

    # GCGCCG (non-self-complementary 6-mer) and extended GCGCCGATCGGC
    tm_6mer = tm_nn("GCGCCG", na_mM=1000.0, mg_mM=0.0, probe_nM=100_000.0)
    assert abs(tm_6mer - 51.4) <= 1.0

    # Longer oligo at standard assay salt (50 mM Na+, 1.5 mM Mg2+, 250 nM)
    tm_assay = tm_nn("GCGCCGATCGGCTAGCATCG", na_mM=50.0, mg_mM=1.5, probe_nM=250.0)
    assert 60.0 < tm_assay < 75.0


def test_monovalent_and_mg_salt_monotonicity() -> None:
    """Higher Na+ or higher Mg2+ strictly increases duplex Tm."""
    seq = "ATGCGTACGTAGCTAGCATCGATCGTAGCTAGC"
    na_tms = [tm_nn(seq, na_mM=na, mg_mM=0.0) for na in (10.0, 50.0, 150.0, 500.0, 1000.0)]
    assert na_tms == sorted(na_tms)
    assert len(set(na_tms)) == len(na_tms)

    mg_tms = [tm_nn(seq, na_mM=50.0, mg_mM=mg) for mg in (0.0, 0.5, 1.5, 5.0, 15.0)]
    assert mg_tms == sorted(mg_tms)
    assert len(set(mg_tms)) == len(mg_tms)


def test_dg_negative_and_decreasing_with_length() -> None:
    """Perfect-match duplex dG(37 C) is negative and becomes more negative with length."""
    unit = "ACGTAGCTGACT"
    dgs = [dG(unit * k, temp_c=37.0, na_mM=50.0, mg_mM=1.5) for k in (1, 2, 3, 5)]
    assert all(val < 0.0 for val in dgs)
    for earlier, later in zip(dgs[:-1], dgs[1:], strict=True):
        assert later < earlier
    assert dg_duplex(unit, temp_c=37.0) == pytest.approx(dgs[0])


def test_hairpin_detected_on_stem_loop_and_not_random() -> None:
    """Hairpin scan finds hand-built stem-loop coordinates and ignores random/unstructured DNA."""
    # Hand-built 8-bp GC-rich stem + 4-nt TTTT loop flanked by poly-A
    left = "GCGCGATC"
    loop = "TTTT"
    right = revcomp(left)  # GATCGCGC
    stem_loop = f"AAAAAA{left}{loop}{right}AAAAAA"

    hit = screen_hairpin(stem_loop)
    assert hit.detected is True
    assert hit.kind == "hairpin"
    assert hit.dg_kcal_mol < -4.0
    assert hit.stem_length >= 8
    assert hit.left_start == 6
    assert hit.left_end == 14
    assert hit.right_start == 18
    assert hit.right_end == 26
    assert hit.loop_length == 4

    # Homopolymer / non-complementary sequence has no stable hairpin
    no_hp = screen_hairpin("A" * 30 + "C" * 30)
    assert no_hp.detected is False
    assert no_hp.dg_kcal_mol >= -1.5

    # Genuine random DNA sequence without engineered palindromes has no stable hairpin
    rng = np.random.default_rng(42)
    unstructured = "".join(rng.choice(list("ACGT"), size=48).tolist())
    rand_hp = screen_hairpin(unstructured)
    assert rand_hp.detected is False
    assert rand_hp.dg_kcal_mol > -1.5


def test_self_dimer_screening_and_analyze_duplex() -> None:
    """Self-dimer detects palindromic sequence and analyze_duplex reports consistent fields."""
    palindrome = "GCGCGAATTCGCGC"
    dimer = screen_self_dimer(palindrome)
    assert dimer.detected is True
    assert dimer.stem_length == len(palindrome)
    assert dimer.dg_kcal_mol < -10.0

    non_dimer = screen_self_dimer("A" * 24)
    assert non_dimer.detected is False

    res = analyze_duplex(palindrome, na_mM=50.0, mg_mM=1.5, probe_nM=250.0)
    assert res.is_self_complementary is True
    assert res.length == len(palindrome)
    assert res.na_eq_mM == pytest.approx(monovalent_equivalent_mM(50.0, 1.5))
    assert res.tm_c == pytest.approx(tm_nn(palindrome, na_mM=50.0, mg_mM=1.5, probe_nM=250.0))


def test_thermo_validation_errors() -> None:
    """Invalid inputs raise clear ValueError exceptions."""
    with pytest.raises(ValueError, match="length >= 2"):
        tm_nn("A")
    with pytest.raises(ValueError, match="non-ACGT"):
        tm_nn("ACGTN")
    with pytest.raises(ValueError, match="non-negative"):
        monovalent_equivalent_mM(na_mM=-1.0, mg_mM=1.5)
    with pytest.raises(ValueError, match="> 0 mM"):
        monovalent_equivalent_mM(na_mM=0.0, mg_mM=0.0)
    with pytest.raises(ValueError, match="probe_nM"):
        tm_nn("ACGTACGT", probe_nM=0.0)
    with pytest.raises(ValueError, match="formamide_pct"):
        tm_nn("ACGTACGT", formamide_pct=110.0)
