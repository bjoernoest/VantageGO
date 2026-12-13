"""EL normal-form axioms of the GO for DeepGOZero (ontology embeddings), from the CAFA5 ``go-basic.obo``.

DeepGOZero (Kulmanov and Hoehndorf 2022) embeds every GO class as a ball and trains the embeddings so that the
axioms of ``go.owl`` hold, after the OWL file is normalised into four forms (``go.norm``, produced by their
``Normalizer.groovy`` with the Java tooling in the repository):

    nf1  C  SubClassOf D          nf3  R some C  SubClassOf D
    nf2  C and D  SubClassOf E    nf4  C  SubClassOf R some D

``go-basic.obo`` (the CAFA5 ontology release, 2023-01-01) has no logical definitions, so what can be recovered here is
the part that does not need them: ``is_a`` gives nf1, every ``relationship`` (part_of, regulates, positively_regulates,
negatively_regulates) gives nf4. nf2 / nf3 (intersection definitions, property chains) are empty. This is a **reduction
of the published method**, stated in the report; ``--go-norm FILE`` reads the authors' own normalised file instead
(same format as theirs, e.g. produced with their Groovy script from ``go.owl``) when the owner provides one.

Classes: the trained terms come first (their index = column of the label matrix), every other class that occurs in an
axiom becomes a "zero class" with an index after them: it has an embedding that only the axioms shape, and the model
can score it without a single training annotation (zero-shot).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from gobp.ontology import parse_obo

log = logging.getLogger(__name__)
RELATIONS = ("part_of", "regulates", "positively_regulates", "negatively_regulates")


@dataclass
class NormalForms:
    nf1: list[tuple[int, int]] = field(default_factory=list)
    nf2: list[tuple[int, int, int]] = field(default_factory=list)
    nf3: list[tuple[int, int, int]] = field(default_factory=list)  # (relation, C, D)
    nf4: list[tuple[int, int, int]] = field(default_factory=list)  # (C, relation, D)
    relations: dict[str, int] = field(default_factory=dict)
    zero: dict[str, int] = field(default_factory=dict)  # class id -> index (>= number of trained terms)

    def counts(self) -> dict[str, int]:
        return {
            "nf1": len(self.nf1),
            "nf2": len(self.nf2),
            "nf3": len(self.nf3),
            "nf4": len(self.nf4),
            "relations": len(self.relations),
            "zero_classes": len(self.zero),
        }


class _Index:
    """Class and relation indices: trained terms first, zero classes appended on demand (as in DeepGOZero)."""

    def __init__(self, terms: dict[str, int]):
        self.terms, self.nf = terms, NormalForms()

    def cls(self, go_id: str) -> int:
        if go_id in self.terms:
            return self.terms[go_id]
        if go_id not in self.nf.zero:
            self.nf.zero[go_id] = len(self.terms) + len(self.nf.zero)
        return self.nf.zero[go_id]

    def rel(self, name: str) -> int:
        return self.nf.relations.setdefault(name, len(self.nf.relations))


def from_obo(obo: Path, terms: dict[str, int], relations: tuple[str, ...] = RELATIONS) -> NormalForms:
    """nf1 from ``is_a``, nf4 from ``relationship`` (see the module docstring); obsolete terms are skipped."""
    idx = _Index(terms)
    live = [t for t in parse_obo(obo) if not t.obsolete]
    ids = {t.id for t in live}
    for t in sorted(live, key=lambda t: t.id):
        for rel, parent in t.edges:
            if parent not in ids:
                continue
            if rel == "is_a":
                idx.nf.nf1.append((idx.cls(t.id), idx.cls(parent)))
            elif rel in relations:
                idx.nf.nf4.append((idx.cls(t.id), idx.rel(rel), idx.cls(parent)))
    log.info("axioms from %s: %s", obo, idx.nf.counts())
    return idx.nf


def from_go_norm(path: Path, terms: dict[str, int]) -> NormalForms:
    """The authors' ``go.norm`` (one axiom per line, ``_`` for ``:``), same parsing as their ``load_normal_forms``."""
    idx = _Index(terms)
    with open(path) as f:
        for line in f:
            line = line.strip().replace("_", ":")
            if "SubClassOf" not in line:
                continue
            left, right = line.split(" SubClassOf ")
            if len(left) == 10 and len(right) == 10:
                idx.nf.nf1.append((idx.cls(left), idx.cls(right)))
            elif " and " in left:
                a, b = left.split(" and ")
                idx.nf.nf2.append((idx.cls(a), idx.cls(b), idx.cls(right)))
            elif " some " in left:
                rel, c = left.split(" some ")
                idx.nf.nf3.append((idx.rel(rel), idx.cls(c), idx.cls(right)))
            elif " some " in right:
                rel, d = right.split(" some ")
                idx.nf.nf4.append((idx.cls(left), idx.rel(rel), idx.cls(d)))
    log.info("axioms from %s: %s", path, idx.nf.counts())
    return idx.nf
