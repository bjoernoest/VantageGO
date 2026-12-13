"""GO for the CAFA5 track: all three aspects, propagation over the CAFA5 relation set.

``gobp.ontology`` is BP-only and propagates over is_a + part_of (thesis rule). CAFA5's evaluation propagates
over is_a, part_of, regulates, positively_regulates and negatively_regulates, so the closure here takes the
relation set as a parameter.
The OBO parser is gobp's (it already keeps all five relation types).
"""

from pathlib import Path

import numpy as np
import scipy.sparse as sp

from cafa5 import NAMESPACE
from gobp.ontology import parse_obo

CAFA5_RELS = ("is_a", "part_of", "regulates", "positively_regulates", "negatively_regulates")
THESIS_RELS = ("is_a", "part_of")


class GoGraph:
    """All non-obsolete terms of the OBO file, sorted by id; parents restricted to the same aspect."""

    def __init__(self, obo: Path, rels: tuple[str, ...] = CAFA5_RELS):
        terms = [t for t in parse_obo(obo) if not t.obsolete]
        self.rels = tuple(rels)
        self.ids = sorted(t.id for t in terms)
        self.index = {t: i for i, t in enumerate(self.ids)}
        self.alt = {a: t.id for t in terms for a in t.alt_ids}
        by_id = {t.id: t for t in terms}
        self.aspect = np.array([NAMESPACE.get(by_id[t].namespace, "") for t in self.ids])
        self.parents: list[list[int]] = []
        for t in self.ids:
            ps = [
                self.index[p]
                for rel, p in by_id[t].edges
                if rel in self.rels
                and p in self.index
                and self.aspect[self.index[p]] == self.aspect[self.index[t]]
            ]
            self.parents.append(sorted(set(ps)))
        self._closure: sp.csr_matrix | None = None

    def primary(self, term: str) -> str | None:
        """Current id of ``term`` (alt_id resolved); None if it is not a current term."""
        term = self.alt.get(term, term)
        return term if term in self.index else None

    def closure(self) -> sp.csr_matrix:
        """C (n x n, uint8): C[i, j] = 1 iff j is i or an ancestor of i over ``self.rels``."""
        if self._closure is not None:
            return self._closure
        n = len(self.ids)
        anc: dict[int, frozenset[int]] = {}
        for start in range(n):
            stack = [start]
            while stack:
                i = stack[-1]
                if i in anc:
                    stack.pop()
                    continue
                missing = [p for p in self.parents[i] if p not in anc]
                if missing:
                    stack.extend(missing)
                    continue
                s = {i}
                for p in self.parents[i]:
                    s |= anc[p]
                anc[i] = frozenset(s)
                stack.pop()
        rows = np.repeat(np.arange(n), [len(anc[i]) for i in range(n)])
        cols = np.concatenate([np.fromiter(sorted(anc[i]), dtype=np.int64) for i in range(n)])
        self._closure = sp.csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n))
        return self._closure

    def propagate(self, y: sp.csr_matrix) -> sp.csr_matrix:
        """Binary (proteins x terms) label matrix -> every ancestor of a labelled term is labelled too."""
        out = (y.astype(np.float32) @ self.closure().astype(np.float32)).tocsr()
        out.data[:] = 1.0
        return out
