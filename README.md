# capture-tile

**Design a sequencing panel that actually captures evenly — before you order the probes.**

## What this does, in plain English

To sequence a specific set of genes, you don't read the whole genome. You use **hybrid capture**: you synthesize short DNA "probes" (baits) that stick to the regions you care about, pull them out of a messy sample, and sequence only those. Get the probes wrong and you get a library where some regions are read 800 times and others 4 times — so you can't call variants in the regions that matter.

Designing that probe set by hand is fiddly, because four things fight each other:

1. Every probe must melt at a similar temperature, or some capture far better than others.
2. Extreme GC content captures poorly at both ends of the scale.
3. Probes that hit other parts of the genome waste reads on the wrong target.
4. Repeats and low-complexity regions are hard to synthesize *and* hard to map.

This tool takes your target regions and a reference sequence and produces a **synthesis-ready panel** — probe FASTA, BED coordinates, and a QC table — plus a simulation of how evenly it will actually sequence.

## Who this is for

| If you are... | This saves you... |
| :--- | :--- |
| A lab ordering a custom capture panel | A failed panel and 4–8 weeks of re-design |
| A genomics core facility | Manual driver-probe balancing in a spreadsheet |
| A clinical assay developer | Uniformity surprises at validation |
| A bioinformatics engineer | Re-deriving SantaLucia thermodynamics for the Nth time |

## Why it matters in practice

Panel uniformity is set by the *worst* probes, not the average. A panel with mean depth 500× and a `fold-80` of 2.5 still has 20% of targets below 40% of the mean — meaning your variant caller will miss things. The design goal is not "high mean depth," it is **low variance**, and that is a different optimization problem.

![Panel Tm uniformity](figures/tm-distribution.png)

Every probe in both panels sits inside the 72 ± 2.5 °C design band. That is the whole game: if the band is tight, capture efficiency is comparable across probes and the panel sequences evenly.

## Design results, measured

Two tiling densities on a synthetic 50-gene oncology panel (33,420 target bases, `seed=42`):

![Tiling tradeoff](figures/tiling-tradeoff.png)

| Metric | 2× tiling | 4× tiling |
| :--- | ---: | ---: |
| Probes selected | 301 | 305 |
| Target coverage | **99.10%** | 99.55% |
| Mean Tm | 71.95 °C | 71.94 °C |
| Tm standard deviation | 0.89 °C | **0.87 °C** |
| Mean GC | 50.31% | 50.30% |
| Rejected (off-target / DUST) | 2 / 2 | 2 / 2 |

**The finding:** doubling tiling density buys 4 probes and 0.45 percentage points of coverage. For most panels 2× is the right call — 4× is spending synthesis budget on redundancy you don't need. That is a design decision the tool lets you make on evidence rather than habit.

## GC balance

![GC balance](figures/gc-balance.png)

Probes clustered near 50% GC capture most predictably. The quadratic penalty in the simulator deliberately punishes both extremes, which is why the selected set is symmetric rather than merely "not too high."

## Then it simulates the capture

Design is only half of it. The simulator models capture efficiency as a function of Tm deviation, GC extremes, and off-target competition — then runs Monte Carlo to show the depth distribution you would actually see.

![Capture uniformity](figures/capture-uniformity.png)

| Metric | Value (500× nominal, 400 sims) |
| :--- | ---: |
| Fold-80 penalty | **1.321** (1.0 = perfect) |
| Bases at ≥ 30× | **99.10%** |
| Mean on-target fraction | ~91.9% |

A fold-80 of 1.32 means 80% of targets are within 32% of the mean depth — comfortably in the range where standard variant callers behave. Anything above ~1.5 starts costing sensitivity.

## Thermodynamics are real, not approximated

Melting temperature is computed from the **SantaLucia (1998) unified nearest-neighbour parameters** with salt correction for Na⁺ and Mg²⁺, not a GC-count rule of thumb. The implementation is unit-tested against known oligos to ±1 °C.

| Component | Approach |
| :--- | :--- |
| Tm calculation | SantaLucia 1998 NN + salt correction |
| Off-target detection | 2-bit canonical 15-mer index, O(1) lookup |
| Low complexity | DUST-style score, window 64 |
| Probe selection | Greedy set cover + DP refinement |
| Coverage sim | Monte Carlo, logistic capture model |

## Architecture

```mermaid
flowchart LR
    BED[Target BED] --> D[designer.py<br/>greedy + DP tiling]
    FA[Reference FASTA] --> D
    FA --> K[kmer_index.py<br/>2-bit 15-mer index]
    D --> P[Panel: FASTA + BED + QC]
    K --> S[simulator.py<br/>Monte Carlo capture]
    P --> S
    T[thermo.py<br/>SantaLucia Tm] --> D
    T --> S
    S --> R[Coverage / fold-80 / %≥30×]
```

## Quickstart

```bash
pip install -e ".[dev]"

# Design a 2× panel from a BED file and reference
capture-tile design --bed data/oncology_50genes.bed \
                    --fasta data/oncology_ref.fa --tiling 2x --out out/

# Simulate 200 capture runs at 500×
capture-tile simulate --panel out/panel.fa --fasta data/oncology_ref.fa \
                      --bed data/oncology_50genes.bed --depth 500 --sims 200 --out out/sim.tsv

# Audit a panel and fail if any probe is out of spec
capture-tile audit --panel out/panel.fa
```

## Reproducing every number here

```bash
python scripts/generate_benchmark_data.py --out data   # 5 contigs, 300 kb, 50 genes, seed=42
python scripts/make_figures.py                         # regenerates figures/
python -m pytest -q --cov=src --cov-report=term-missing
```

| Claim | Source |
| :--- | :--- |
| 301 probes, 99.10% coverage | `capture-tile design` stdout |
| Tm SD 0.89 °C | `out/panel_qc.tsv` |
| Fold-80 1.321, 99.1% ≥30× | `capture-tile simulate` stdout |
| 93% coverage, 19 tests | `pytest --cov=src` |

## Conclusions

**What this demonstrates.** Exact nearest-neighbour thermodynamics rather than a GC proxy, an off-target index that is genuinely O(1) per lookup, a set-cover-plus-DP selection that satisfies a coverage guarantee *and* a Tm variance target simultaneously, and a simulator that produces the two numbers a wet-lab reviewer actually asks for (`fold-80` and `%≥30×`).

**What it is honest about.** The capture model is a physically-motivated approximation, not a calibrated instrument — real capture efficiency depends on hybridization time, blocking oligos, and library prep details this does not model. Use it to rank candidate panels and catch obvious problems, not to predict absolute depth for a specific protocol.

**What would come next.** Support for tiled/driver-probe architectures, a bead-loss term, and calibration against a real sequencing run's depth distribution if you have one.

## Limits

- Salt correction assumes monovalent-equivalent Na⁺ plus Mg²⁺; other buffers need the constants adjusted.
- The Monte Carlo model treats probe capture as independent — in reality neighbouring probes compete, which slightly compresses the tails.
- DUST thresholds are the standard defaults; some synthesis vendors apply stricter complexity rules.

## License

MIT
