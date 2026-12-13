"""Gene Ontology parsing: BP term set, alt_id map, relations, ancestor closure and depth.

python -m gobp.ontology      # writes processed/go_terms.parquet and processed/go_edges.parquet
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gobp import paths

log = logging.getLogger(__name__)

ROOT_BP = "GO:0008150"
BP_NS = "biological_process"
# relation -> kept? Only PROPAGATE_RELS are used for label propagation.
REL_TYPES = ("is_a", "part_of", "regulates", "positively_regulates", "negatively_regulates")
PROPAGATE_RELS = ("is_a", "part_of")


@dataclass
class Term:
    id: str
    name: str = ""
    definition: str = ""
    namespace: str = ""
    obsolete: bool = False
    alt_ids: list[str] = field(default_factory=list)
    replaced_by: list[str] = field(default_factory=list)
    edges: list[tuple[str, str]] = field(default_factory=list)  # (rel, parent)


def _definition(value: str) -> str:
    if value.startswith('"'):
        return value[1 : value.rindex('"')]
    return value


def parse_obo(path: Path) -> list[Term]:
    terms: list[Term] = []
    cur: Term | None = None
    in_term = False
    with open(path) as f:
        for raw in f:
            line = raw.rstrip("\n")
            if line.startswith("["):
                in_term = line == "[Term]"
                cur = None
                continue
            if not in_term or not line:
                continue
            key, _, val = line.partition(": ")
            if key == "id":
                cur = Term(id=val)
                terms.append(cur)
            elif cur is None:
                continue
            elif key == "name":
                cur.name = val
            elif key == "def":
                cur.definition = _definition(val)
            elif key == "namespace":
                cur.namespace = val
            elif key == "is_obsolete":
                cur.obsolete = val == "true"
            elif key == "alt_id":
                cur.alt_ids.append(val)
            elif key in ("replaced_by", "consider"):
                if key == "replaced_by":
                    cur.replaced_by.append(val)
            elif key == "is_a":
                cur.edges.append(("is_a", val.split(" ")[0]))
            elif key == "relationship":
                rel, parent = val.split(" ")[:2]
                if rel in REL_TYPES:  # has_part, occurs_in, ... are ignored
                    cur.edges.append((rel, parent))
    return terms


class Ontology:
    """Biological-process part of the GO, indexed by sorted term id."""

    def __init__(self, terms: list[Term]):
        self.alt_to_primary: dict[str, str] = {}
        self.obsolete: set[str] = set()
        bp: dict[str, Term] = {}
        for t in terms:
            if t.obsolete:
                self.obsolete.add(t.id)
                continue
            for a in t.alt_ids:
                self.alt_to_primary[a] = t.id
            if t.namespace == BP_NS:
                bp[t.id] = t
        self.terms = bp
        self.ids = sorted(bp)
        self.index = {t: i for i, t in enumerate(self.ids)}
        # edges restricted to BP terms (cross-namespace parents are dropped)
        self.edges = [(c, rel, p) for c in self.ids for rel, p in bp[c].edges if p in bp]
        log.info("BP terms: %d, edges: %d, obsolete: %d", len(self.ids), len(self.edges), len(self.obsolete))
        self._closure: sp.csr_matrix | None = None

    @classmethod
    def load(cls, path: Path | None = None) -> "Ontology":
        if path is None:
            path = paths.RAW / "go-basic" / "2024-06-17" / "go-basic.obo"
        return cls(parse_obo(path))

    def primary(self, term: str) -> str | None:
        """Map an id (possibly alt_id) to a current BP primary id; None if obsolete or not BP."""
        term = self.alt_to_primary.get(term, term)
        return term if term in self.index else None

    def parents(self, term: str, rels: tuple[str, ...] = PROPAGATE_RELS) -> list[str]:
        return [p for rel, p in self.terms[term].edges if rel in rels and p in self.index]

    def closure(self) -> sp.csr_matrix:
        """Boolean matrix C (n x n): C[i, j] = 1 iff j is i or an ancestor of i (is_a + part_of)."""
        if self._closure is not None:
            return self._closure
        n = len(self.ids)
        anc: dict[int, frozenset[int]] = {}
        # iterative DFS to avoid recursion limits
        for start in range(n):
            if start in anc:
                continue
            stack = [start]
            while stack:
                i = stack[-1]
                if i in anc:
                    stack.pop()
                    continue
                ps = [self.index[p] for p in self.parents(self.ids[i])]
                missing = [p for p in ps if p not in anc]
                if missing:
                    stack.extend(missing)
                    continue
                s = {i}
                for p in ps:
                    s |= anc[p]
                anc[i] = frozenset(s)
                stack.pop()
        rows = np.repeat(np.arange(n), [len(anc[i]) for i in range(n)])
        cols = np.concatenate([np.fromiter(sorted(anc[i]), dtype=np.int64) for i in range(n)])
        self._closure = sp.csr_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n))
        return self._closure

    def ancestors(self, term: str, include_self: bool = False) -> set[str]:
        row = self.closure()[self.index[term]].indices
        out = {self.ids[j] for j in row}
        if not include_self:
            out.discard(term)
        return out

    def depths(self) -> tuple[np.ndarray, np.ndarray]:
        """(min, max) path length to the root over is_a + part_of; root = 0. -1 if unreachable."""
        n = len(self.ids)
        dmin = np.full(n, -1, dtype=np.int32)
        dmax = np.full(n, -1, dtype=np.int32)
        memo: dict[int, tuple[int, int]] = {}
        root = self.index.get(ROOT_BP)
        for start in range(n):
            stack = [start]
            while stack:
                i = stack[-1]
                if i in memo:
                    stack.pop()
                    continue
                if i == root:
                    memo[i] = (0, 0)
                    stack.pop()
                    continue
                ps = [self.index[p] for p in self.parents(self.ids[i])]
                missing = [p for p in ps if p not in memo]
                if missing:
                    stack.extend(missing)
                    continue
                ok = [memo[p] for p in ps if memo[p][0] >= 0]
                memo[i] = (min(a for a, _ in ok) + 1, max(b for _, b in ok) + 1) if ok else (-1, -1)
                stack.pop()
        for i, (a, b) in memo.items():
            dmin[i], dmax[i] = a, b
        return dmin, dmax

    def tables(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        dmin, dmax = self.depths()
        terms = pd.DataFrame(
            {
                "term": self.ids,
                "name": [self.terms[t].name for t in self.ids],
                "def": [self.terms[t].definition for t in self.ids],
                "depth_min": dmin,
                "depth_max": dmax,
            }
        )
        edges = pd.DataFrame(self.edges, columns=["child", "rel", "parent"])[["child", "parent", "rel"]]
        return terms, edges


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    onto = Ontology.load()
    terms, edges = onto.tables()
    unreachable = int((terms.depth_min < 0).sum())
    log.info("BP terms unreachable from root: %d", unreachable)
    assert unreachable == 0, "every BP term must reach GO:0008150"
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    terms.to_parquet(paths.PROCESSED / "go_terms.parquet")
    edges.to_parquet(paths.PROCESSED / "go_edges.parquet")


if __name__ == "__main__":
    main()
