"""GO term features for zero-shot link prediction (BPO first).

The frozen GNN-GO describes a term only by its position in the ontology and, for training terms, a learned ID
embedding. A term that has no training annotations therefore gets neither semantics nor an ID. This module adds
what a zero-shot model needs:

* **text**: GO name + definition encoded by a sentence model, otherwise a deterministic TF-IDF/SVD embedding fitted
  on the GO text itself. ``source="sentence-transformers"`` loads the model through the ``sentence-transformers``
  package like ``gobp.features.term.load_text_model`` (a local folder, the project cache data/raw/hf, the package's
  default cache, then a download) and fails rather than fall back; ``source="auto"`` (v2) uses a local folder only and
  falls back to TF-IDF/SVD;
* **structure**: aspect, ancestor/descendant/parent/child counts from the GO graph (the same information the
  frozen model has);
* **provenance**: the source, dimensionality and GO release are written to a manifest so a run cannot mix
  feature sets by accident.
* **rich text** (``text_mode="rich"``, v3): name, definition, exact/narrow/related synonyms and the names of the
  ``is_a`` / ``part_of`` parents, so a term with a terse definition still carries its context. ``model_path`` names
  another model: a local sentence-transformers folder, a key of ``gobp.features.term.TEXT_MODELS`` (``minilm``,
  ``pubmedbert``) or a Hugging Face name.

    python -m gobp.features.term --fetch-only           # once, on a node with internet: MiniLM into data/raw/hf
    python -m cafa5stack.extensions.term_features --source tfidf
    python -m cafa5stack.extensions.term_features --source sentence-transformers --model minilm
    python -m cafa5stack.extensions.term_features --source sentence-transformers --text-mode rich \
        --model-path /path/to/local/sentence-model

Outputs go to ``data_cafa5stack/ext/term_features/`` (new files only).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path

import numpy as np

from cafa5stack.extensions import DATA

log = logging.getLogger(__name__)
CACHE = DATA / "term_features"


def obo_extras(obo_path: Path) -> dict[str, dict]:
    """Synonyms and ``is_a`` / ``part_of`` parents per term, read straight from the OBO text.

    ``gobp.ontology.parse_obo`` keeps names and definitions only; this small reader adds what the rich text needs.
    """
    out: dict[str, dict] = {}
    cur: dict | None = None
    with open(obo_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("["):
                cur = {"synonyms": [], "is_a": [], "part_of": []} if line == "[Term]" else None
                continue
            if cur is None or ":" not in line:
                continue
            key, _, val = line.partition(": ")
            if key == "id":
                out[val.strip()] = cur
            elif key == "synonym":
                m = re.match(r'"(.*?)"\s+(EXACT|NARROW|RELATED|BROAD)', val)
                if m and m.group(2) in ("EXACT", "NARROW", "RELATED"):
                    cur["synonyms"].append(m.group(1))
            elif key == "is_a":
                cur["is_a"].append(val.split("!")[0].strip())
            elif key == "relationship" and val.startswith("part_of "):
                cur["part_of"].append(val.split()[1].strip())
    return out


def go_text(
    go, obo_path: Path | None = None, mode: str = "basic", max_synonyms: int = 5
) -> tuple[list[str], list[str], list[str]]:
    """Names, definitions and combined texts in ``go.ids`` order.

    ``cafa5.ontology.GoGraph`` does not keep names/definitions; ``gobp.ontology.parse_obo`` does. The OBO is the
    CAFA5 evaluation ontology unless a path is supplied. ``mode="basic"`` is the v2 text (name + definition);
    ``mode="rich"`` adds synonyms and parent names.
    """
    from gobp.ontology import parse_obo

    if mode not in ("basic", "rich"):
        raise ValueError(f"unknown text mode {mode!r}")
    if obo_path is None:
        from cafa5 import EVAL

        obo_path = EVAL / "go-basic.obo"
    terms = {t.id: t for t in parse_obo(obo_path)}
    extras = obo_extras(Path(obo_path)) if mode == "rich" else {}
    names, defs, texts = [], [], []
    for gid in go.ids:
        t = terms.get(gid)
        name = t.name if t else ""
        definition = t.definition if t else ""
        names.append(name)
        defs.append(definition)
    by_id = dict(zip(go.ids, names, strict=True))
    for gid, name, definition in zip(go.ids, names, defs, strict=True):
        text = f"{name}. {definition}".strip()
        if mode == "rich":
            e = extras.get(gid, {})
            syn = [x for x in dict.fromkeys(e.get("synonyms", [])) if x and x != name][:max_synonyms]
            isa = [by_id[p] for p in e.get("is_a", []) if by_id.get(p)]
            part = [by_id[p] for p in e.get("part_of", []) if by_id.get(p)]
            if syn:
                text += " Also known as: " + "; ".join(syn) + "."
            if isa:
                text += " Is a: " + "; ".join(isa) + "."
            if part:
                text += " Part of: " + "; ".join(part) + "."
        texts.append(text)
    return names, defs, texts


def _normalise(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-9)


def tfidf_svd(texts: list[str], dim: int = 128, seed: int = 0) -> np.ndarray:
    """Deterministic offline text embedding: TF-IDF over words and bigrams, then truncated SVD."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=1, max_df=0.995, sublinear_tf=True,
        max_features=50_000, dtype=np.float64,
    )
    x = vec.fit_transform(texts)
    k = int(min(dim, max(1, min(x.shape) - 1)))
    svd = TruncatedSVD(n_components=k, random_state=seed)
    emb = svd.fit_transform(x)
    if k < dim:  # pad so the feature dimension is stable across GO subsets
        emb = np.pad(emb, ((0, 0), (0, dim - k)))
    return _normalise(emb)


def load_sentence_model(model_key: str = "minilm", model_path: str | Path | None = None):
    """The sentence-transformers model, always through the ``sentence-transformers`` package.

    ``model_path`` may be a local folder, a key of ``gobp.features.term.TEXT_MODELS`` or a Hugging Face name; without it,
    ``model_key`` is loaded. Registry models go through ``gobp.features.term.load_text_model``: a local folder
    (``GOBP_TEXT_MODELS_DIR`` / ``text_model_dirs``), the project cache data/raw/hf, the package's default cache, then a
    download, so compute nodes without internet work once ``python -m gobp.features.term --fetch-only`` has run.
    """
    from gobp.features.term import TEXT_MODELS, load_text_model

    if model_path is None:
        return load_text_model(model_key)
    spec = str(model_path)
    path = Path(spec).expanduser()
    if path.exists():
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(str(path), device="cpu")
    key = spec if spec in TEXT_MODELS else next((k for k, v in TEXT_MODELS.items() if v == spec), None)
    if key is not None:
        return load_text_model(key)
    if "/" in spec and not spec.startswith(("/", ".", "~")):  # a Hugging Face name outside the registry
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(spec, device="cpu")
    raise FileNotFoundError(
        f"sentence model {spec}: no such folder, not a key of {sorted(TEXT_MODELS)}, not a Hugging Face name"
    )


def sentence_embeddings(
    texts: list[str], model_key: str = "minilm", model_path: str | Path | None = None, required: bool = False
) -> np.ndarray | None:
    """Sentence embeddings, or None when ``source="auto"`` finds no local model folder.

    ``required`` (``source="sentence-transformers"``) or an explicit ``model_path`` loads the model through the package
    (``load_sentence_model``) and raises instead of falling back to TF-IDF. Without either, only a downloaded folder is
    used, as in v2, so the v2 features do not change.
    """
    try:
        if model_path is None and not required:
            from gobp.features.term import local_model_dir

            if local_model_dir(model_key) is None:
                return None
        model = load_sentence_model(model_key, model_path)
        log.info("term text encoded by %s", model_path or model_key)
        return np.asarray(
            model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
    except Exception as e:  # noqa: BLE001
        if model_path is not None or required:
            raise  # an explicitly requested model must not silently fall back to TF-IDF
        log.warning("sentence embeddings unavailable (%s): using TF-IDF/SVD", e)
        return None


def topology_features(go) -> np.ndarray:
    """Aspect one-hot and log ancestor/descendant/parent/child counts (the frozen GNN-GO structure features)."""
    from cafa5.gnn_go import go_structure

    return go_structure(go)[0]


def build(
    go,
    source: str = "auto",
    dim: int = 128,
    model_key: str = "minilm",
    cache_dir: Path = CACHE,
    use_cache: bool = True,
    obo_path: Path | None = None,
    text_mode: str = "basic",
    model_path: str | Path | None = None,
) -> dict:
    """Build (or load) term features for all terms of ``go``.

    Returns a dict with ``ids``, ``text``, ``topology``, ``features`` (standardised concatenation), ``names``,
    ``definitions`` and ``source``. ``source`` is ``auto`` (sentence model when local, otherwise TF-IDF/SVD),
    ``tfidf`` or ``sentence-transformers``. ``text_mode`` and ``model_path`` are part of the cache tag, so v2 (basic
    text) and v3 (rich text, own model) feature files never overwrite each other.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    import hashlib

    signature = hashlib.sha1("\n".join(go.ids).encode()).hexdigest()[:12]
    tag = f"{source}_{model_key}_{dim}_{signature}"
    if text_mode != "basic":
        tag += f"_{text_mode}"
    if model_path is not None:
        tag += "_" + re.sub(r"[^A-Za-z0-9]+", "-", Path(model_path).name).strip("-")
    f = cache_dir / f"term_features_{tag}.npz"
    meta_f = cache_dir / f"term_features_{tag}.json"
    if use_cache and f.exists() and meta_f.exists():
        meta = json.loads(meta_f.read_text())
        used_source = str(meta.get("source", ""))
        source_ok = (
            source == "auto"
            or (source == "tfidf" and used_source == "tfidf-svd")
            or (source == "sentence-transformers" and used_source.startswith("sentence-transformers"))
        )
        if source_ok:
            z = np.load(f)
            if list(z["ids"]) == list(go.ids) and z["features"].shape[1] == meta.get("dim_total"):
                return {
                    "ids": list(z["ids"]),
                    "names": list(z["names"]),
                    "definitions": list(z["definitions"]),
                    "text": z["text"],
                    "topology": z["topology"],
                    "features": z["features"],
                    "source": meta["source"],
                }
            z.close()
    names, defs, texts = go_text(go, obo_path, text_mode)
    emb = None
    used = source
    if source in ("auto", "sentence-transformers"):
        emb = sentence_embeddings(texts, model_key, model_path, required=source == "sentence-transformers")
        if emb is not None:
            used = f"sentence-transformers:{Path(model_path).name if model_path is not None else model_key}"

    if emb is None:
        emb = tfidf_svd(texts, dim)
        used = "tfidf-svd"
    topo = topology_features(go)
    feats = np.concatenate([emb, topo], axis=1).astype(np.float32)
    feats = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-6)
    out = {
        "ids": list(go.ids),
        "names": names,
        "definitions": defs,
        "text": emb.astype(np.float32),
        "topology": topo.astype(np.float32),
        "features": feats,
        "source": used,
    }
    if use_cache:  # temporary files and os.replace: the zero-shot folds build the same cache at the same time
        tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
        np.savez(
            tmp,
            ids=np.array(out["ids"]),
            names=np.array(names),
            definitions=np.array(defs),
            text=out["text"],
            topology=out["topology"],
            features=feats,
        )
        os.replace(tmp, f)
        tmp_meta = meta_f.with_name(f"{meta_f.name}.{os.getpid()}.tmp")
        tmp_meta.write_text(json.dumps({
            "source": used,
            "dim_total": int(feats.shape[1]),
            "requested_source": source,
            "model_key": model_key,
            "model_path": str(model_path) if model_path is not None else None,
            "text_mode": text_mode,
            "go_terms": len(go.ids),
        }, indent=1) + "\n")
        os.replace(tmp_meta, meta_f)
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default="auto", choices=["auto", "tfidf", "sentence-transformers"])
    ap.add_argument("--model", default="minilm")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--text-mode", default="basic", choices=["basic", "rich"])
    ap.add_argument("--model-path", default=None, help="local folder, registry key (minilm) or Hugging Face name")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args(argv)
    from cafa5 import EVAL
    from cafa5.ontology import GoGraph

    go = GoGraph(EVAL / "go-basic.obo")
    out = build(
        go, a.source, a.dim, a.model, use_cache=not a.no_cache, text_mode=a.text_mode, model_path=a.model_path
    )
    print("source:", out["source"])
    print({k: (v.shape if hasattr(v, "shape") else (len(v) if isinstance(v, list) else v)) for k, v in out.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
