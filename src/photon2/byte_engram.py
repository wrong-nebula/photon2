"""Incremental 64-bit UTF-8 Byte-Engram Index & 4-Stage Evidence Retriever.

Clean-room implementation designed for Fork-on-Query exactness over cached prefixes:
1. Per-block 64-bit UTF-8 lexical + byte-shingle hashes (CJK, code, and Latin safe).
2. O(1) parent-linked overlay (`fork()`) so suffix blocks layer cleanly over an
   immutable cached prefix index with zero copying of archived postings.
3. Four-stage query scoring:
   - Stage 1: IDF-weighted lexical + byte-engram match.
   - Stage 2: 2-Hop bridge expansion from top seed blocks via salient bridge terms.
   - Stage 3: Post-2Hop multi-term proximity synergy (`±3` blocks, `df_cap=256`).
   - Stage 4: Zero-regression uncovered-term proximity rescue (strict no-op when
     all rare query terms are already covered, disabled for >16-term multi-choice).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Iterable, Sequence

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u3040-\u30ff\u3400-\u9fff]+", re.UNICODE)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "for", "of",
        "to", "in", "on", "at", "by", "with", "from", "as", "is", "are", "was",
        "were", "be", "been", "being", "it", "its", "this", "that", "these",
        "those", "what", "which", "who", "whom", "where", "when", "why", "how",
        "do", "does", "did", "can", "could", "should", "would", "will", "shall",
        "have", "has", "had", "not", "no", "yes", "all", "any", "each", "some",
        "into", "over", "under", "about", "after", "before", "between", "through",
        "during", "without", "within", "using", "only", "also", "very", "more",
        "most", "other", "such", "than", "too", "just", "there", "here", "their",
        "they", "them", "you", "your", "we", "our", "he", "she", "his", "her",
    }
)


def hash64(data: bytes) -> int:
    """Deterministic 64-bit BLAKE2b digest."""
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def extract_terms(text: str) -> list[str]:
    """Extract normalized content terms preserving case hints for entity weighting."""
    terms: list[str] = []
    for match in _WORD_RE.finditer(text):
        tok = match.group(0)
        low = tok.lower()
        if len(low) <= 1 and low.isascii():
            continue
        if low in _STOPWORDS:
            continue
        terms.append(low)
    return terms


def extract_byte_engrams(text: str, shingle_bytes: int = 4) -> set[int]:
    """Extract 64-bit hashes of normalized words and UTF-8 byte shingles."""
    hashes: set[int] = set()
    for term in extract_terms(text):
        b = term.encode("utf-8")
        hashes.add(hash64(b"T:" + b))
        if len(b) >= shingle_bytes:
            # Winnow-lite: cap shingles per long token to bound O(1) memory
            step = max(1, (len(b) - shingle_bytes) // 8 + 1)
            for i in range(0, len(b) - shingle_bytes + 1, step):
                hashes.add(hash64(b"B:" + b[i : i + shingle_bytes]))
    return hashes


@dataclass(frozen=True)
class RetrievalHit:
    """Scored block selected for dynamic raw restoration."""

    block_index: int
    score: float
    stage1_score: float
    bridge_score: float
    synergy_score: float
    rescued: bool = False


class ByteEngramIndex:
    """Incremental, parent-linkable 64-bit Byte-Engram & term inverted index."""

    def __init__(self, *, parent: ByteEngramIndex | None = None) -> None:
        self._parent = parent
        self._local_blocks: dict[int, set[str]] = {}
        self._local_engrams: dict[int, set[int]] = {}
        self._term_postings: dict[str, set[int]] = defaultdict(set)
        self._engram_postings: dict[int, set[int]] = defaultdict(set)

    @property
    def num_blocks(self) -> int:
        parent_n = self._parent.num_blocks if self._parent is not None else 0
        return parent_n + len(self._local_blocks)

    def fork(self) -> ByteEngramIndex:
        """Create an O(1) copy-on-write overlay over this immutable prefix index."""
        return ByteEngramIndex(parent=self)

    def add_block(self, block_index: int, text: str) -> None:
        """Index one left-aligned block by terms and 64-bit UTF-8 byte-engrams."""
        terms = set(extract_terms(text))
        engrams = extract_byte_engrams(text)
        self._local_blocks[block_index] = terms
        self._local_engrams[block_index] = engrams
        for t in terms:
            self._term_postings[t].add(block_index)
        for h in engrams:
            self._engram_postings[h].add(block_index)

    def add_blocks(self, pairs: Iterable[tuple[int, str]]) -> None:
        for block_index, text in pairs:
            self.add_block(block_index, text)

    def _get_term_blocks(self, term: str) -> set[int]:
        out: set[int] = set()
        node: ByteEngramIndex | None = self
        while node is not None:
            hits = node._term_postings.get(term)
            if hits:
                out.update(hits)
            node = node._parent
        return out

    def _get_engram_blocks(self, h: int) -> set[int]:
        out: set[int] = set()
        node: ByteEngramIndex | None = self
        while node is not None:
            hits = node._engram_postings.get(h)
            if hits:
                out.update(hits)
            node = node._parent
        return out

    def _get_block_terms(self, block_index: int) -> set[str]:
        node: ByteEngramIndex | None = self
        while node is not None:
            terms = node._local_blocks.get(block_index)
            if terms is not None:
                return terms
            node = node._parent
        return set()

    def _idf(self, df: int, total_blocks: int) -> float:
        return math.log(1.0 + (total_blocks + 1.0) / (df + 1.0))

    def retrieve(
        self,
        query_text: str,
        *,
        top_k: int = 8,
        df_cap: int = 256,
        prox_radius: int = 3,
        bridge_discount: float = 0.45,
        synergy_weight: float = 0.24,
        max_block_index: int | None = None,
    ) -> list[RetrievalHit]:
        """Run 4-stage retrieval (IDF -> 2-Hop Bridge -> Proximity Synergy -> Uncovered Rescue)."""
        n_blocks = self.num_blocks
        if n_blocks == 0 or top_k <= 0:
            return []

        query_terms = list(dict.fromkeys(extract_terms(query_text)))
        query_engrams = extract_byte_engrams(query_text)
        if not query_terms and not query_engrams:
            return []

        eff_df_cap = min(df_cap, max(2, int(math.ceil(0.45 * n_blocks))))

        def _filter_range(blocks: set[int]) -> set[int]:
            if max_block_index is None:
                return blocks
            return {b for b in blocks if b <= max_block_index}

        # Stage 1: IDF lexical + 64-bit Byte-Engram scoring
        stage1: dict[int, float] = defaultdict(float)
        term_blocks_map: dict[str, set[int]] = {}

        for term in query_terms:
            postings = _filter_range(self._get_term_blocks(term))
            if not postings:
                continue
            term_blocks_map[term] = postings
            idf = self._idf(len(postings), n_blocks)
            # Subtle boost for digits/identifiers/rare tokens
            rarity_mul = 1.35 if (any(ch.isdigit() for ch in term) or len(postings) <= 3) else 1.0
            w = idf * rarity_mul
            for b in postings:
                stage1[b] += w

        for h in query_engrams:
            postings = _filter_range(self._get_engram_blocks(h))
            if not postings or len(postings) > eff_df_cap:
                continue
            w = 0.20 * self._idf(len(postings), n_blocks)
            for b in postings:
                stage1[b] += w

        if not stage1:
            return []

        # Stage 2: 2-Hop Bridge Expansion from top seed blocks
        seed_count = min(max(2, top_k // 2), len(stage1))
        seeds = sorted(stage1.items(), key=lambda kv: (-kv[1], kv[0]))[:seed_count]
        seed_ids = {b for b, _ in seeds}

        bridge_scores: dict[int, float] = defaultdict(float)
        query_term_set = set(query_terms)

        for seed_b, _ in seeds:
            seed_terms = self._get_block_terms(seed_b)
            # Pick salient non-query anchor terms in this seed block
            salient: list[tuple[float, str, set[int]]] = []
            for cand_term in seed_terms:
                if cand_term in query_term_set:
                    continue
                postings = _filter_range(self._get_term_blocks(cand_term))
                df = len(postings)
                if df < 2 or df > eff_df_cap:
                    continue
                salient.append((self._idf(df, n_blocks), cand_term, postings))
            salient.sort(key=lambda item: (-item[0], item[1]))
            for idf, _, postings in salient[:8]:
                for target_b in postings:
                    if target_b != seed_b:
                        bridge_scores[target_b] += bridge_discount * idf

        # Stage 3: Post-2Hop Multi-Term Proximity Synergy (±prox_radius blocks, bounded df_cap)
        synergy_scores: dict[int, float] = defaultdict(float)
        eligible_terms = [
            t for t, postings in term_blocks_map.items() if len(postings) <= eff_df_cap
        ]
        candidate_blocks = set(stage1.keys()) | set(bridge_scores.keys())
        if len(eligible_terms) >= 2:
            for b in candidate_blocks:
                distinct_near = 0
                for t in eligible_terms:
                    postings = term_blocks_map[t]
                    if any((b + d) in postings for d in range(-prox_radius, prox_radius + 1)):
                        distinct_near += 1
                if distinct_near >= 2:
                    # Bounded boost: synergy_weight < bridge_discount
                    synergy_scores[b] = synergy_weight * (distinct_near - 1)

        combined: dict[int, float] = {}
        for b in candidate_blocks:
            combined[b] = stage1.get(b, 0.0) + bridge_scores.get(b, 0.0) + synergy_scores.get(b, 0.0)

        ranked = sorted(combined.keys(), key=lambda b: (-combined[b], b))
        selected = ranked[:top_k]
        selected_set = set(selected)
        rescued_set: set[int] = set()

        # Stage 4: Zero-Regression Uncovered-Term Proximity Rescue
        # Disabled on long (>16 term) multi-choice prompts to avoid distractor noise.
        if len(query_terms) <= 16 and selected:
            covered_terms: set[str] = set()
            for b in selected:
                covered_terms.update(self._get_block_terms(b))
            uncovered = [
                t
                for t in eligible_terms
                if t not in covered_terms and len(term_blocks_map[t]) <= max(8, eff_df_cap // 4)
            ]
            # Strict no-op if all rare terms are already covered!
            if uncovered:
                anchors = selected[: max(1, len(selected) // 2)]
                for term in uncovered:
                    candidates = [b for b in term_blocks_map[term] if b not in selected_set]
                    if not candidates:
                        continue
                    best_cand = min(
                        candidates,
                        key=lambda c: (
                            min(abs(c - a) for a in anchors),
                            -combined.get(c, 0.0),
                            c,
                        ),
                    )
                    if len(selected) >= top_k:
                        # Replace lowest-ranked non-rescued tail slot without displacing top anchor
                        for drop_idx in range(len(selected) - 1, 0, -1):
                            if selected[drop_idx] not in rescued_set:
                                selected_set.remove(selected[drop_idx])
                                selected.pop(drop_idx)
                                break
                    selected.append(best_cand)
                    selected_set.add(best_cand)
                    rescued_set.add(best_cand)

        hits = [
            RetrievalHit(
                block_index=b,
                score=combined.get(b, 0.0),
                stage1_score=stage1.get(b, 0.0),
                bridge_score=bridge_scores.get(b, 0.0),
                synergy_score=synergy_scores.get(b, 0.0),
                rescued=(b in rescued_set),
            )
            for b in selected
        ]
        hits.sort(key=lambda h: (-h.score, h.block_index))
        return hits
