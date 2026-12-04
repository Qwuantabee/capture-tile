# capture-tile

**NGS hybrid-capture 120-mer probe panel designer, thermodynamic balancer, off-target k-mer filter, and Monte Carlo target-enrichment coverage simulator.**

`capture-tile` turns a target BED file and reference FASTA into a synthesis-ready biotinylated probe panel (`panel.fa`, `panel.bed`, `panel_qc.tsv`), audits every oligo before synthesis, and models downstream sequencing uniformity (`fold-80`, `% bases >= 30x`, per-probe on-target fraction) across Monte Carlo capture simulations.

---

## Why This Matters (and Practical Panel-Design Judgment)

Shipping a custom hybrid-capture panel to an oligonucleotide synthesis vendor is an irreversible, expensive commit: once probes are biotinylated and pooled, thermodynamic outliers and repeat-cross-reacting baits drag down every subsequent sequencing run. Four field lessons drive this codebase:

1. **Why 120-mer probes are the sweet spot.** Shorter baits (60–80 nt) tolerate small indels poorly and lose affinity across heterozygous SNVs; longer baits (150+ nt) suffer sharply lower full-length coupling yield during solid-phase synthesis and higher intramolecular hairpin formation. At 120 nt, a single mismatch perturbs duplex $\Delta G^\circ$ by only a few percent while remaining short enough for high-purity synthesis and strong mismatch discrimination at stringent wash temperatures.
2. **Why panel $T_m$ variance matters more than mean $T_m$.** Hybridization occurs in a single multiplexed reaction at one temperature. A panel with mean $T_m = 72^\circ\text{C}$ and $\sigma = 5^\circ\text{C}$ forces high-$T_m$ GC-rich baits into non-specific off-target binding while low-$T_m$ AT-rich baits fail to hybridize. Tightening $\sigma(T_m)$ under $1^\circ\text{C}$ within a $72.0 \pm 2.5^\circ\text{C}$ band matters far more than hitting a nominal average.
3. **Why repeats and low-complexity tracts must be flagged before ordering.** Even a single 30-bp pseudogene match (`PMS2`/`PMS2CL`-like) or low-complexity trinucleotide repeat inside a probe acts as an enrichment sink, pulling down thousands of off-target genomic fragments and inflating sequencing cost. Screening canonical 15-mers against the masked off-target reference and running DUST ($W=64, \text{threshold}=20$) catches these traps pre-order.
4. **What `fold-80` uniformity means for variant calling.** Defined by Picard's `CollectHsMetrics` as $\text{mean target coverage} / P_{20}(\text{coverage})$, `fold-80` measures how much extra sequencing you must buy so that 80% of target bases reach the mean depth. A `fold-80` of `1.32` means ~32% overhead; a poorly balanced panel at `fold-80 = 2.5` doubles your sequencing bill per sample just to rescue the bottom 20% of exons above the `30x` somatic/germline variant-calling floor.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A[Target BED + Reference FASTA] --> B[Mask Targets & Build 2-bit Canonical 15-mer Index]
    A --> C[Generate 120-mer Candidates at 1x / 2x / 4x Tiling]
    B --> D[Filter Off-Target 15-mer Spikes & DUST > 20]
    C --> D
    D --> E[SantaLucia 1998 NN Tm & Hairpin/Dimer Screening]
    E --> F[Greedy Set Cover + Exact DP Tm-Variance Minimizer]
    F --> G[Unique-Coverage Pruning: >=99% Target Coverage]
    G --> H[panel.fa / panel.bed / panel_qc.tsv]
    H --> I[capture-tile audit: Pass/Fail QC Gate]
    H --> J[capture-tile simulate: Vectorized Monte Carlo]
```

---

## Exact Formulas Implemented

### 1. Nearest-Neighbour Thermodynamics (`thermo.py`)
- **Unified SantaLucia (1998)** parameters for all 10 Watson-Crick nearest-neighbour doublets ($\Delta H^\circ$ in kcal/mol, $\Delta S^\circ$ in cal/(mol·K)), plus terminal $\text{G}\cdot\text{C}$ ($+0.1, -2.8$) and $\text{A}\cdot\text{T}$ ($+2.3, +4.1$) initiation corrections and $-1.4\ \text{cal/(mol}\cdot\text{K)}$ symmetry correction for self-complementary strands.
- **Monovalent-equivalent $\text{Mg}^{2+}$ conversion** (von Ahsen et al., 2001):
  $$[\text{Na}^+]_{\text{eq}}\ (\text{mM}) = [\text{Na}^+] + 120 \sqrt{\max(0, [\text{Mg}^{2+}])}$$
- **Salt-adjusted entropy and melting temperature** (SantaLucia 1998, Eq. 5; McConaughy / Blake & Delcourt formamide depression $-0.65^\circ\text{C}/\%$ in $21.5\%$ capture hybridization buffer):
  $$\Delta S^\circ([\text{Na}^+]) = \Delta S^\circ(1\text{ M}) + 0.368 \cdot (N - 1) \cdot \ln([\text{Na}^+]_{\text{eq, M}})$$
  $$T_m\ (^\circ\text{C}) = \frac{1000\,\Delta H^\circ}{\Delta S^\circ([\text{Na}^+]) + R \ln(C_T / f)} - 273.15 - 0.65\,F_{\%}$$
  with $R = 1.9872\ \text{cal/(mol}\cdot\text{K)}$ and $f = 1$ (self-complementary) or $4$ (non-self-complementary).
- **Duplex free energy** at temperature $T$ ($^\circ\text{C}$):
  $$\Delta G^\circ(T) = \Delta H^\circ - (T + 273.15)\,\frac{\Delta S^\circ([\text{Na}^+])}{1000}$$
- **Secondary structure screening**: anti-diagonal stem scan ($\ge 3\text{ bp}$) scoring stems with SantaLucia (1998) + DNA hairpin loop initiation penalties (SantaLucia & Hicks, 2004).

### 2. Off-Target 15-mer Index & Low-Complexity DUST (`kmer_index.py`)
- **Canonical 2-bit 15-mer index**: encodes `A=0, C=1, G=2, T=3` vectorized via `numpy` strided windows, takes $\min(\text{fwd}, \text{revcomp})$ per 15-mer, and packs presence into a `uint8` bitset for $O(1)$ membership lookup while masking target intervals.
- **DUST score** (Morgulis et al., 2006) across sliding windows of $W = 64\text{ bp}$ ($N_t$ valid trinucleotides):
  $$S(w) = \frac{10 \sum_{t=0}^{63} \binom{c_t}{2}}{\max(1, N_t - 1)}$$
  Candidates exceeding `20.0` are rejected.

### 3. Hybrid-Capture Monte Carlo Model (`simulator.py`)
For each probe $i$ across $N_{\text{sims}}$ vectorized simulations (`seed=42`), capture weight combines:
- **Logistic $T_m$ falloff**: $f_{T_m}(i) = \left[1 + \exp\left(\frac{|T_{m,i} - \text{median}(T_m)| - 3.5}{1.2}\right)\right]^{-1}$
- **Quadratic GC penalty**: $f_{\text{GC}}(i) = \max\left(0.05,\; 1 - 6.0(\text{GC}_i - 0.50)^2\right)$
- **Off-target 15-mer competition**: $f_{\text{OT}}(i) = \left(1 + 4.0\,d_{\text{OT}}(i)\right)^{-1}$

Probes sample Gamma-dispersed hybridization noise, Multinomial fragment pull-down, Binomial on-target specificity, and Poisson bin-level coverage to estimate `fold-80`, `% >= 30x`, and per-probe on-target fractions with 95% confidence intervals.

---

## Benchmark: 50-Gene Synthetic Oncology Panel (`seed=42`)

Generated with `scripts/generate_benchmark_data.py --out data` (5 synthetic chromosomes, `300,000 bp` reference, `100` exon intervals across `50` named oncology genes totaling `33,420 bp`, including embedded paralog decoys and trinucleotide repeats):

| Tiling | Probes Selected | Target Coverage | Mean $T_m$ ($^\circ\text{C}$) | $T_m$ SD ($^\circ\text{C}$) | Mean GC | Filtered (OT / DUST) | Mean Depth @ 500x | `fold-80` Penalty [95% CI] | `% >= 30x` [95% CI] | On-Target % |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: | ---: |
| `2x` | **301** | **99.10%** (`33,120 / 33,420 bp`) | **71.95** | **0.89** | 50.31% | 2 / 2 | 460.0x | **1.322** [1.293, 1.356] | **99.10%** [99.10%, 99.10%] | 91.89% |
| `4x` | **305** | **99.55%** (`33,270 / 33,420 bp`) | **71.94** | **0.87** | 50.30% | 2 / 2 | 461.1x | **1.330** [1.298, 1.365] | **99.70%** [99.70%, 99.70%] | 91.90% |

All `301` probes in the `2x` panel passed `capture-tile audit` (`301/301 passed, 0 failed`).

---

## CLI Walkthrough

```bash
# 1. Generate synthetic 50-gene oncology benchmark dataset
python scripts/generate_benchmark_data.py --out data

# 2. Design a 120-mer panel at 2x tiling
capture-tile design \
  --bed data/oncology_50genes.bed \
  --fasta data/oncology_ref.fa \
  --tiling 2x \
  --out out/

# 3. Simulate 200 Monte Carlo capture runs at 500x nominal depth
capture-tile simulate \
  --panel out/panel.fa \
  --fasta data/oncology_ref.fa \
  --bed data/oncology_50genes.bed \
  --depth 500 \
  --sims 200 \
  --out out/sim.tsv

# 4. Audit every probe before ordering synthesis (exits 1 if any probe fails)
capture-tile audit --panel out/panel.fa --fasta data/oncology_ref.fa
```

---

## Development & Verification

```bash
ruff check .
pytest -q --cov=src --cov-report=term-missing
```
