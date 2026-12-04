"""2-bit canonical 15-mer off-target numpy index and DUST low-complexity scorer.

DUST implementation follows Morgulis et al. (2006), J. Comput. Biol. 13(5):1028-1040:
for each sliding window of length W (default 64), count overlapping trinucleotides
and compute S(w) = 10 * sum(c_t * (c_t - 1) / 2) / (N_t - 1).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Lookup table mapping ASCII byte -> 2-bit base (A=0, C=1, G=2, T=3, invalid=255)
_BASE_LUT = np.full(256, 255, dtype=np.uint8)
for _ch, _code in (("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3)):
    _BASE_LUT[ord(_ch)] = _code


def read_fasta(path: str | Path) -> dict[str, str]:
    """Read a FASTA file into an ordered dict of {contig_name: uppercase_sequence}."""
    fasta_path = Path(path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    records: dict[str, str] = {}
    current_name: str | None = None
    chunks: list[str] = []

    with fasta_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_name is not None:
                    records[current_name] = "".join(chunks).upper()
                header = line[1:].strip()
                current_name = header.split()[0] if header else ""
                if not current_name:
                    raise ValueError("Encountered empty FASTA header")
                chunks = []
            else:
                if current_name is None:
                    raise ValueError(f"FASTA sequence data before first header in {fasta_path}")
                chunks.append(line)

    if current_name is not None:
        records[current_name] = "".join(chunks).upper()

    return records


def encode_kmer(kmer: str) -> int:
    """Encode an ACGT k-mer string (k <= 15) into a 2-bit integer."""
    k = len(kmer)
    if k == 0 or k > 15:
        raise ValueError(f"k-mer length must be in 1..15, got {k}")
    arr = _BASE_LUT[np.frombuffer(kmer.encode("ascii"), dtype=np.uint8)]
    if np.any(arr >= 4):
        raise ValueError(f"k-mer contains non-ACGT characters: {kmer!r}")
    code = 0
    for val in arr.tolist():
        code = (code << 2) | val
    return code


def revcomp_code(code: int, k: int = 15) -> int:
    """Compute the 2-bit integer reverse complement of an encoded k-mer."""
    if k <= 0 or k > 15:
        raise ValueError(f"k must be in 1..15, got {k}")
    rc = 0
    cur = code
    for _ in range(k):
        rc = (rc << 2) | ((cur & 0b11) ^ 0b11)
        cur >>= 2
    return rc


def canonical_code(kmer: str) -> int:
    """Return min(fwd, revcomp) 2-bit integer code for a k-mer."""
    fwd = encode_kmer(kmer)
    rc = revcomp_code(fwd, k=len(kmer))
    return fwd if fwd <= rc else rc


def extract_canonical_kmers(seq: str, k: int = 15, chunk_size: int = 250_000) -> np.ndarray:
    """Extract all valid canonical 2-bit k-mer codes from a DNA sequence using numpy."""
    if k <= 0 or k > 15:
        raise ValueError(f"k must be in 1..15, got {k}")
    if len(seq) < k:
        return np.empty(0, dtype=np.uint32)

    raw = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    encoded = _BASE_LUT[raw]

    shifts_fwd = np.arange(2 * (k - 1), -1, -2, dtype=np.uint32)
    shifts_rc = np.arange(0, 2 * k, 2, dtype=np.uint32)

    parts: list[np.ndarray] = []
    n = len(encoded)
    step = max(chunk_size, k)
    for start in range(0, n - k + 1, step):
        end = min(n, start + step + k - 1)
        sub = encoded[start:end]
        windows = np.lib.stride_tricks.sliding_window_view(sub, k)
        valid_mask = np.all(windows < 4, axis=1)
        if not np.any(valid_mask):
            continue
        valid_w = windows[valid_mask].astype(np.uint32)
        fwd = np.sum(valid_w << shifts_fwd, axis=1, dtype=np.uint32)
        rc = np.sum((valid_w ^ 3) << shifts_rc, axis=1, dtype=np.uint32)
        parts.append(np.minimum(fwd, rc))

    if not parts:
        return np.empty(0, dtype=np.uint32)
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts)


class KmerIndex:
    """Bitset-backed 2-bit canonical k-mer index in numpy for O(1) membership lookup."""

    def __init__(self, k: int = 15) -> None:
        if k <= 0 or k > 15:
            raise ValueError(f"k must be in 1..15, got {k}")
        self.k = k
        n_bits = 1 << (2 * k)
        n_bytes = max(1, n_bits >> 3)
        self._bitset = np.zeros(n_bytes, dtype=np.uint8)
        self._n_unique: int = 0

    @property
    def n_unique_kmers(self) -> int:
        """Approximate count of unique canonical k-mers inserted into the index."""
        return self._n_unique

    def add_sequence(self, seq: str) -> int:
        """Index all valid canonical k-mers from a DNA sequence."""
        codes = extract_canonical_kmers(seq, k=self.k)
        if codes.size == 0:
            return 0
        unique_codes = np.unique(codes)
        byte_idx = unique_codes >> 3
        bit_mask = (np.uint8(1) << (unique_codes & 7).astype(np.uint8))
        # Count newly set bits without allocating a copy of the whole bitset
        before = (self._bitset[byte_idx] & bit_mask) != 0
        np.bitwise_or.at(self._bitset, byte_idx, bit_mask)
        added = int(unique_codes.size - np.count_nonzero(before))
        self._n_unique += added
        return added

    @classmethod
    def from_sequences(
        cls,
        sequences: Iterable[str],
        k: int = 15,
    ) -> KmerIndex:
        """Build a KmerIndex from an iterable of DNA strings."""
        index = cls(k=k)
        for seq in sequences:
            index.add_sequence(seq)
        return index

    @classmethod
    def from_fasta(
        cls,
        fasta_path: str | Path,
        k: int = 15,
        mask_intervals: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    ) -> KmerIndex:
        """Build a KmerIndex from a FASTA file, optionally masking target intervals."""
        contigs = read_fasta(fasta_path)
        index = cls(k=k)
        for chrom, seq in contigs.items():
            intervals = mask_intervals.get(chrom) if mask_intervals else None
            if intervals:
                buf = bytearray(seq.encode("ascii"))
                n_len = len(buf)
                for start, end in intervals:
                    s = max(0, start)
                    e = min(n_len, end)
                    if e > s:
                        buf[s:e] = b"N" * (e - s)
                masked_seq = buf.decode("ascii")
                index.add_sequence(masked_seq)
            else:
                index.add_sequence(seq)
        logger.debug(
            "Indexed %d contigs (%d unique canonical %d-mers)",
            len(contigs),
            index.n_unique_kmers,
            k,
        )
        return index

    def contains_code(self, code: int) -> bool:
        """O(1) membership check for an encoded canonical k-mer integer."""
        return bool((int(self._bitset[code >> 3]) >> (code & 7)) & 1)

    def contains_kmer(self, kmer: str) -> bool:
        """O(1) membership check for a k-mer string (canonicalized)."""
        if len(kmer) != self.k:
            raise ValueError(f"Expected {self.k}-mer, got length {len(kmer)}")
        return self.contains_code(canonical_code(kmer))

    def contains_codes(self, codes: np.ndarray) -> np.ndarray:
        """Vectorized O(1) membership lookup for an array of uint32 canonical codes."""
        if codes.size == 0:
            return np.empty(0, dtype=bool)
        return ((self._bitset[codes >> 3] >> (codes & 7).astype(np.uint8)) & 1).astype(bool)

    def off_target_hits(self, seq: str) -> tuple[int, float]:
        """Return (hit_count, hit_density) of canonical k-mers from seq present in the index."""
        codes = extract_canonical_kmers(seq, k=self.k)
        total_possible = max(1, len(seq) - self.k + 1)
        if codes.size == 0:
            return 0, 0.0
        hits = int(np.count_nonzero(self.contains_codes(codes)))
        return hits, hits / total_possible


def dust_score(seq: str, window: int = 64) -> float:
    """Compute the maximum DUST low-complexity score across sliding windows.

    Implements Morgulis et al. (2006) Eq. 1:
        S(w) = 10 * sum_t(c_t * (c_t - 1) / 2) / (N_t - 1)
    where c_t is the count of trinucleotide t in the window and N_t is the
    number of valid trinucleotides in the window. Standard mask threshold is 20.0.
    """
    if window < 4:
        raise ValueError(f"DUST window must be >= 4, got {window}")

    cleaned = seq.strip().upper()
    n = len(cleaned)
    if n < 4:
        return 0.0

    raw = np.frombuffer(cleaned.encode("ascii", errors="replace"), dtype=np.uint8)
    bases = _BASE_LUT[raw]
    n_tri = n - 2
    tri_codes = np.full(n_tri, -1, dtype=np.int16)
    for i in range(n_tri):
        b0, b1, b2 = int(bases[i]), int(bases[i + 1]), int(bases[i + 2])
        if b0 < 4 and b1 < 4 and b2 < 4:
            tri_codes[i] = (b0 << 4) | (b1 << 2) | b2

    win_tri = min(window, n) - 2
    if win_tri <= 1:
        return 0.0

    counts = np.zeros(64, dtype=np.int32)
    valid_in_win = 0
    for i in range(win_tri):
        code = int(tri_codes[i])
        if code >= 0:
            counts[code] += 1
            valid_in_win += 1

    def _window_score(cnt: np.ndarray, n_valid: int) -> float:
        if n_valid <= 1:
            return 0.0
        pairs = int(np.sum(cnt * (cnt - 1) // 2))
        return (10.0 * pairs) / (n_valid - 1)

    max_score = _window_score(counts, valid_in_win)
    for i in range(win_tri, n_tri):
        out_code = int(tri_codes[i - win_tri])
        if out_code >= 0:
            counts[out_code] -= 1
            valid_in_win -= 1
        in_code = int(tri_codes[i])
        if in_code >= 0:
            counts[in_code] += 1
            valid_in_win += 1
        score = _window_score(counts, valid_in_win)
        if score > max_score:
            max_score = score

    return max_score
