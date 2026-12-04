"""SantaLucia (1998) unified nearest-neighbour DNA thermodynamics.

References:
- SantaLucia, J. Jr. (1998). A unified view of polymer, dumbbell, and
  oligonucleotide DNA nearest-neighbor thermodynamics. PNAS 95(4):1460-1465.
- von Ahsen, N., Wittwer, C. T., & Schutz, E. (2001). Oligonucleotide melting
  temperatures under PCR conditions: nearest-neighbor corrections for Mg2+,
  deoxynucleotide triphosphate, and dimethyl sulfoxide concentrations with
  comparison to alternative empirical formulas. Clin. Chem. 47(11):1956-1961.
- SantaLucia, J. Jr. & Hicks, D. (2004). The thermodynamics of DNA structural
  motifs. Annu. Rev. Biophys. Biomol. Struct. 33:415-440.
- Blake, R. D. & Delcourt, S. G. (1996). Thermodynamic effects of formamide on
  DNA stability. Nucleic Acids Res. 24(11):2095-2103.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict

# Gas constant in cal / (mol * K)
R_CAL: float = 1.98720425864083

# SantaLucia (1998) Table 2 unified NN parameters: (dH kcal/mol, dS cal/(mol*K))
# All 16 dinucleotides collapse to the 10 unique Watson-Crick NN doublets.
NN_PARAMS: dict[str, tuple[float, float]] = {
    "AA": (-7.9, -22.2),
    "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4),
    "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7),
    "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4),
    "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0),
    "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2),
    "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2),
    "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9),
    "CC": (-8.0, -19.9),
}

# Initiation corrections per terminal base pair (SantaLucia 1998 Table 2)
INIT_GC: tuple[float, float] = (0.1, -2.8)
INIT_AT: tuple[float, float] = (2.3, 4.1)
SYMMETRY_DS: float = -1.4

# DNA hairpin loop initiation dG(37 C) in kcal/mol (SantaLucia & Hicks 2004)
_HAIRPIN_LOOP_DG_37: dict[int, float] = {
    3: 3.5,
    4: 3.5,
    5: 3.3,
    6: 4.0,
    7: 4.2,
    8: 4.3,
}

_COMPLEMENT_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")
_VALID_BASES = frozenset("ACGT")


class ThermoResult(BaseModel):
    """Full thermodynamic summary for a DNA duplex."""

    model_config = ConfigDict(frozen=True)

    length: int
    gc_fraction: float
    dh_kcal_mol: float
    ds_cal_mol_k: float
    na_eq_mM: float
    tm_c: float
    dg_37_kcal_mol: float
    is_self_complementary: bool


class StructureHit(BaseModel):
    """Best stem-loop hairpin or self-dimer secondary structure hit."""

    model_config = ConfigDict(frozen=True)

    kind: str
    detected: bool
    dg_kcal_mol: float
    stem_length: int
    left_start: int
    left_end: int
    right_start: int
    right_end: int
    loop_length: int


def _normalize_dna(seq: str) -> str:
    cleaned = seq.strip().upper()
    if len(cleaned) < 2:
        raise ValueError(f"Sequence must have length >= 2, got {len(cleaned)}")
    invalid = set(cleaned) - _VALID_BASES
    if invalid:
        raise ValueError(f"Sequence contains non-ACGT bases: {sorted(invalid)}")
    return cleaned


def revcomp(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    return seq.translate(_COMPLEMENT_TABLE)[::-1]


def monovalent_equivalent_mM(na_mM: float = 50.0, mg_mM: float = 1.5) -> float:
    """Convert Na+ and Mg2+ concentrations (mM) to monovalent equivalent [Na+]_eq (mM).

    Uses the von Ahsen, Wittwer, & Schutz (2001) empirical conversion:
        [Na+]_eq (mM) = [Na+] (mM) + 120 * sqrt(max(0, [Mg2+] (mM)))
    """
    if na_mM < 0 or mg_mM < 0:
        raise ValueError(f"Salt concentrations must be non-negative, got Na={na_mM}, Mg={mg_mM}")
    na_eq = na_mM + 120.0 * math.sqrt(mg_mM)
    if na_eq <= 0.0:
        raise ValueError("Effective monovalent salt concentration must be > 0 mM")
    return na_eq


def _duplex_enthalpy_entropy(seq: str, na_eq_mM: float) -> tuple[float, float, bool]:
    """Compute salt-corrected (dH kcal/mol, dS cal/mol/K, is_self_complementary)."""
    dh = 0.0
    ds_1m = 0.0
    for idx in range(len(seq) - 1):
        pair_dh, pair_ds = NN_PARAMS[seq[idx : idx + 2]]
        dh += pair_dh
        ds_1m += pair_ds

    for terminal in (seq[0], seq[-1]):
        init_dh, init_ds = INIT_GC if terminal in ("G", "C") else INIT_AT
        dh += init_dh
        ds_1m += init_ds

    is_sym = seq == revcomp(seq)
    if is_sym:
        ds_1m += SYMMETRY_DS

    na_eq_molar = na_eq_mM / 1000.0
    # SantaLucia (1998) Eq. 5 salt-dependent entropy correction
    ds_salt = ds_1m + 0.368 * (len(seq) - 1) * math.log(na_eq_molar)
    return dh, ds_salt, is_sym


def tm_nn(
    seq: str,
    na_mM: float = 50.0,
    mg_mM: float = 1.5,
    probe_nM: float = 250.0,
    formamide_pct: float = 0.0,
) -> float:
    """Calculate nearest-neighbour duplex Tm (C) using SantaLucia (1998).

    Args:
        seq: DNA sequence (A/C/G/T, length >= 2).
        na_mM: Monovalent Na+ concentration in mM.
        mg_mM: Divalent Mg2+ concentration in mM.
        probe_nM: Total strand concentration C_T in nM.
        formamide_pct: Optional formamide percentage (v/v), applying the
            McConaughy / Blake & Delcourt linear correction (-0.65 C per %).

    Returns:
        Predicted melting temperature in degrees Celsius.
    """
    if probe_nM <= 0.0:
        raise ValueError(f"probe_nM must be > 0, got {probe_nM}")
    if formamide_pct < 0.0 or formamide_pct > 100.0:
        raise ValueError(f"formamide_pct must be in [0, 100], got {formamide_pct}")

    dna = _normalize_dna(seq)
    na_eq = monovalent_equivalent_mM(na_mM=na_mM, mg_mM=mg_mM)
    dh, ds, is_sym = _duplex_enthalpy_entropy(dna, na_eq)

    ct_molar = probe_nM * 1e-9
    c_eff = ct_molar if is_sym else ct_molar / 4.0
    denom = ds + R_CAL * math.log(c_eff)
    tm_kelvin = (dh * 1000.0) / denom
    return tm_kelvin - 273.15 - 0.65 * formamide_pct


def dg_duplex(
    seq: str,
    temp_c: float = 37.0,
    na_mM: float = 50.0,
    mg_mM: float = 1.5,
) -> float:
    """Calculate duplex free energy dG (kcal/mol) at temp_c and requested salt."""
    dna = _normalize_dna(seq)
    na_eq = monovalent_equivalent_mM(na_mM=na_mM, mg_mM=mg_mM)
    dh, ds, _ = _duplex_enthalpy_entropy(dna, na_eq)
    temp_k = temp_c + 273.15
    return dh - temp_k * (ds / 1000.0)


# Alias matching the brief specification
dG = dg_duplex


def analyze_duplex(
    seq: str,
    na_mM: float = 50.0,
    mg_mM: float = 1.5,
    probe_nM: float = 250.0,
    formamide_pct: float = 0.0,
) -> ThermoResult:
    """Return full thermodynamic parameters for a DNA sequence."""
    dna = _normalize_dna(seq)
    na_eq = monovalent_equivalent_mM(na_mM=na_mM, mg_mM=mg_mM)
    dh, ds, is_sym = _duplex_enthalpy_entropy(dna, na_eq)
    ct_molar = probe_nM * 1e-9
    c_eff = ct_molar if is_sym else ct_molar / 4.0
    tm_c = (dh * 1000.0) / (ds + R_CAL * math.log(c_eff)) - 273.15 - 0.65 * formamide_pct
    dg_37 = dh - 310.15 * (ds / 1000.0)
    gc = (dna.count("G") + dna.count("C")) / len(dna)
    return ThermoResult(
        length=len(dna),
        gc_fraction=gc,
        dh_kcal_mol=dh,
        ds_cal_mol_k=ds,
        na_eq_mM=na_eq,
        tm_c=tm_c,
        dg_37_kcal_mol=dg_37,
        is_self_complementary=is_sym,
    )


def _hairpin_loop_dg(loop_len: int, temp_c: float) -> float:
    """DNA hairpin loop initiation penalty (SantaLucia & Hicks 2004)."""
    temp_k = temp_c + 273.15
    if loop_len <= 8:
        dg_37 = _HAIRPIN_LOOP_DG_37[loop_len]
    else:
        dg_37 = 4.3 + 1.75 * (R_CAL / 1000.0) * 310.15 * math.log(loop_len / 8.0)
    # Loop initiation is primarily entropic (dH_loop ~ 0), so scale with T/310.15
    return dg_37 * (temp_k / 310.15)


def _stem_dg(
    stem_seq: str,
    temp_c: float,
    na_eq_mM: float,
    include_both_ends_init: bool,
) -> float:
    """Compute SantaLucia (1998) stem dG (kcal/mol) for a complementary arm."""
    dh = 0.0
    ds = 0.0
    for idx in range(len(stem_seq) - 1):
        pair_dh, pair_ds = NN_PARAMS[stem_seq[idx : idx + 2]]
        dh += pair_dh
        ds += pair_ds

    terminals = (stem_seq[0], stem_seq[-1]) if include_both_ends_init else (stem_seq[0],)
    for base in terminals:
        init_dh, init_ds = INIT_GC if base in ("G", "C") else INIT_AT
        dh += init_dh
        ds += init_ds

    ds += 0.368 * (len(stem_seq) - 1) * math.log(na_eq_mM / 1000.0)
    return dh - (temp_c + 273.15) * (ds / 1000.0)


def _is_wc_pair(b1: str, b2: str) -> bool:
    return (b1 == "A" and b2 == "T") or (b1 == "T" and b2 == "A") or (
        b1 == "G" and b2 == "C"
    ) or (b1 == "C" and b2 == "G")


def screen_hairpin(
    seq: str,
    temp_c: float = 37.0,
    na_mM: float = 50.0,
    mg_mM: float = 1.5,
    min_stem: int = 3,
    min_loop: int = 3,
    dg_threshold: float = -1.5,
) -> StructureHit:
    """Scan for intramolecular stem-loop hairpins with stem >= min_stem bp.

    Evaluates all maximal contiguous complementary stems separated by at least
    min_loop bases and returns the most stable (lowest dG) hit.
    """
    dna = _normalize_dna(seq)
    n = len(dna)
    na_eq = monovalent_equivalent_mM(na_mM=na_mM, mg_mM=mg_mM)

    best_dg = 0.0
    best_hit: StructureHit | None = None

    # Anti-diagonal scan: pairs (i, j) with i < j and i + j = s form a stem.
    for s in range(min_stem * 2 + min_loop - 1, 2 * n - 1):
        i_min = max(0, s - n + 1)
        # Ensure j - i - 1 >= min_loop  =>  s - 2*i - 1 >= min_loop
        i_max = min(n - 1, (s - 1 - min_loop) // 2)
        if i_max - i_min + 1 < min_stem:
            continue

        run_start = -1
        for i in range(i_min, i_max + 2):
            j = s - i
            match = i <= i_max and _is_wc_pair(dna[i], dna[j])
            if match:
                if run_start == -1:
                    run_start = i
            elif run_start != -1:
                run_len = i - run_start
                if run_len >= min_stem:
                    left_start = run_start
                    left_end = i
                    right_start = s - (i - 1)
                    right_end = s - run_start + 1
                    loop_len = right_start - left_end
                    if loop_len >= min_loop:
                        stem_seq = dna[left_start:left_end]
                        dg = _stem_dg(
                            stem_seq,
                            temp_c=temp_c,
                            na_eq_mM=na_eq,
                            include_both_ends_init=False,
                        ) + _hairpin_loop_dg(loop_len, temp_c=temp_c)
                        if best_hit is None or dg < best_dg:
                            best_dg = dg
                            best_hit = StructureHit(
                                kind="hairpin",
                                detected=dg < dg_threshold,
                                dg_kcal_mol=dg,
                                stem_length=run_len,
                                left_start=left_start,
                                left_end=left_end,
                                right_start=right_start,
                                right_end=right_end,
                                loop_length=loop_len,
                            )
                run_start = -1

    if best_hit is None:
        return StructureHit(
            kind="hairpin",
            detected=False,
            dg_kcal_mol=0.0,
            stem_length=0,
            left_start=-1,
            left_end=-1,
            right_start=-1,
            right_end=-1,
            loop_length=0,
        )
    return best_hit


def screen_self_dimer(
    seq: str,
    temp_c: float = 37.0,
    na_mM: float = 50.0,
    mg_mM: float = 1.5,
    min_stem: int = 3,
    dg_threshold: float = -3.0,
) -> StructureHit:
    """Scan for intermolecular homodimer stems >= min_stem bp.

    Aligns sequence 5'->3' against its 3'->5' complement across all offsets
    and returns the most stable contiguous Watson-Crick duplex stem.
    """
    dna = _normalize_dna(seq)
    n = len(dna)
    na_eq = monovalent_equivalent_mM(na_mM=na_mM, mg_mM=mg_mM)

    best_dg = 0.0
    best_hit: StructureHit | None = None

    # Anti-diagonal scan without loop restriction (two distinct molecules)
    for s in range(min_stem - 1, 2 * n - min_stem):
        i_min = max(0, s - n + 1)
        i_max = min(n - 1, s)
        if i_max - i_min + 1 < min_stem:
            continue

        run_start = -1
        for i in range(i_min, i_max + 2):
            j = s - i
            match = i <= i_max and _is_wc_pair(dna[i], dna[j])
            if match:
                if run_start == -1:
                    run_start = i
            elif run_start != -1:
                run_len = i - run_start
                if run_len >= min_stem:
                    left_start = run_start
                    left_end = i
                    right_start = s - (i - 1)
                    right_end = s - run_start + 1
                    stem_seq = dna[left_start:left_end]
                    dg = _stem_dg(
                        stem_seq,
                        temp_c=temp_c,
                        na_eq_mM=na_eq,
                        include_both_ends_init=True,
                    )
                    if best_hit is None or dg < best_dg:
                        best_dg = dg
                        best_hit = StructureHit(
                            kind="self_dimer",
                            detected=dg < dg_threshold,
                            dg_kcal_mol=dg,
                            stem_length=run_len,
                            left_start=left_start,
                            left_end=left_end,
                            right_start=right_start,
                            right_end=right_end,
                            loop_length=0,
                        )
                run_start = -1

    if best_hit is None:
        return StructureHit(
            kind="self_dimer",
            detected=False,
            dg_kcal_mol=0.0,
            stem_length=0,
            left_start=-1,
            left_end=-1,
            right_start=-1,
            right_end=-1,
            loop_length=0,
        )
    return best_hit
