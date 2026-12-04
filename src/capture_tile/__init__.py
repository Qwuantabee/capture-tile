"""capture-tile: NGS hybrid-capture probe designer, k-mer filter, and coverage simulator."""

from capture_tile.designer import DesignConfig, DesignResult, ProbeRecord, design_panel
from capture_tile.kmer_index import KmerIndex, dust_score
from capture_tile.simulator import (
    ProbeSimSummary,
    SimulationResult,
    simulate_capture,
)
from capture_tile.thermo import (
    StructureHit,
    ThermoResult,
    analyze_duplex,
    dG,
    dg_duplex,
    monovalent_equivalent_mM,
    revcomp,
    screen_hairpin,
    screen_self_dimer,
    tm_nn,
)

__all__ = [
    "DesignConfig",
    "DesignResult",
    "KmerIndex",
    "ProbeRecord",
    "ProbeSimSummary",
    "SimulationResult",
    "StructureHit",
    "ThermoResult",
    "analyze_duplex",
    "dG",
    "design_panel",
    "dg_duplex",
    "dust_score",
    "monovalent_equivalent_mM",
    "revcomp",
    "screen_hairpin",
    "screen_self_dimer",
    "simulate_capture",
    "tm_nn",
]

__version__ = "0.1.0"
