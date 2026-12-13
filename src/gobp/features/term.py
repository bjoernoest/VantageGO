"""M3.3 term features for all non-obsolete BP terms.

    python -m gobp.features.term [--text-model minilm [pubmedbert]] [--fetch-only]

Outputs: processed/term_text_{model}.npy, processed/term_spectral.npy, and per split
``splits/<split>/term_scalars.npy`` (depth_max / max_depth, log1p(train_count), IA; split-specific, rule L5).
"""

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from gobp import paths
from gobp.ia import read_ia
from gobp.ontology import Ontology
from gobp.splits import SPLITS, split_dir

log = logging.getLogger(__name__)

TEXT_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",  # 384-d, default
    "pubmedbert": "pritamdeka/S-PubMedBert-MS-MARCO",  # 768-d, ablation
}
SPECTRAL_DIM = 64


def term_sentences(onto: Ontology) -> list[str]:
    return [f"{onto.terms[t].name}. {onto.terms[t].definition}".strip() for t in onto.ids]


def config_model_dirs() -> list[Path]:
    """Folders from ``text_model_dirs`` in ``configs/data.yaml`` that may hold downloaded model folders."""
    import yaml

    cfg = yaml.safe_load((paths.CONFIGS / "data.yaml").read_text())
    return [Path(p).expanduser() for p in cfg.get("text_model_dirs") or []]


def is_model_folder(d: Path) -> bool:
    """A sentence-transformers folder (``modules.json``) or a plain transformers folder (``config.json``)."""
    return d.is_dir() and ((d / "modules.json").exists() or (d / "config.json").exists())


def local_model_dir(model_key: str) -> Path | None:
    """A downloaded copy of the model on disk, searched in ``$GOBP_TEXT_MODELS_DIR`` (folders separated by
    ``:``) and then in ``text_model_dirs`` of ``data.yaml``.

    Each entry may be the folder that holds the model folders (``/home/sentence-transformer`` finds
    ``/home/sentence-transformer/all-MiniLM-L6-v2``, i.e. the hub name without the organisation) or the model
    folder itself."""
    name = TEXT_MODELS[model_key].split("/")[-1]
    env = [Path(p).expanduser() for p in os.environ.get("GOBP_TEXT_MODELS_DIR", "").split(os.pathsep) if p]
    for base in [*env, *config_model_dirs()]:
        for d in (base / name, base):
            if (d == base and base.name != name) or not is_model_folder(d):
                continue
            return d
    return None


def load_text_model(model_key: str):
    """The sentence-transformers model, always loaded through the ``sentence-transformers`` package. Tried in
    this order: a downloaded folder (``GOBP_TEXT_MODELS_DIR`` / ``text_model_dirs``); the project cache in
    data/raw/hf; the package's own default cache (``~/.cache/huggingface``, ``HF_HOME``,
    ``SENTENCE_TRANSFORMERS_HOME``), where a model that was ever loaded by name already sits; finally the
    download into the project cache.

    Once the model is anywhere on the machine nothing is requested from the network, so nodes without internet
    work as long as it was fetched once (``--fetch-only``) or sits in one of these places.
    """
    from sentence_transformers import SentenceTransformer

    local = local_model_dir(model_key)
    if local is not None:
        try:
            log.info("loading the text model from the local folder %s", local)
            return SentenceTransformer(str(local), device="cpu")
        except Exception as e:  # noqa: BLE001
            log.warning(
                "could not load the local model folder %s (%s): trying the cache / download", local, e
            )
    cache = paths.RAW / "hf"
    cache.mkdir(parents=True, exist_ok=True)
    name = TEXT_MODELS[model_key]
    try:
        return SentenceTransformer(name, cache_folder=str(cache), device="cpu", local_files_only=True)
    except Exception as e:  # noqa: BLE001  (OSError, ValueError, ... depending on the hub client version)
        log.info("%s is not cached in %s (%s)", name, cache, type(e).__name__)
    try:  # the package's default cache, as when the model is loaded by name without any cache_folder
        model = SentenceTransformer(name, device="cpu", local_files_only=True)
        log.info("%s found in the default sentence-transformers / Hugging Face cache", name)
        return model
    except Exception as e:  # noqa: BLE001
        log.info("%s is not in the default cache either (%s), downloading it", name, type(e).__name__)
    try:
        return SentenceTransformer(name, cache_folder=str(cache), device="cpu")
    except Exception as e:  # noqa: BLE001  (offline nodes raise OSError, httpx or requests errors)
        offline = [k for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE") if os.environ.get(k)]
        hints = [
            f"the text model {name} is not cached in {cache.resolve()} or in the default Hugging Face cache "
            f"and could not be downloaded "
            f"({type(e).__name__}: {e}).",
            *([f"{', '.join(offline)} is set in this environment: it forbids downloads."] if offline else []),
            "Either run 'python -m gobp.features.term --fetch-only' once on a node with internet",
            "(the data stage does), or copy the folder data/raw/hf from a machine that has the model,",
            "or set HF_ENDPOINT / HTTPS_PROXY if the hub is only reachable through a mirror or proxy,",
            "or point GOBP_TEXT_MODELS_DIR at a folder that holds the downloaded model folder",
            f"({name.split('/')[-1]}/modules.json), e.g. GOBP_TEXT_MODELS_DIR=/home/sentence-transformer.",
            "Nodes that already have",
            "processed/term_text_<model>.npy (e.g. from DATA_TAR) do not need the model at all.",
        ]
        raise RuntimeError("\n  ".join(hints)) from e


def cached_text_embeddings(onto: Ontology, model_key: str) -> np.ndarray | None:
    """``processed/term_text_<model>.npy`` if it exists and has one row per term, else None.

    The sentence model is then not needed at all, so nodes without internet (``DATA_TAR``) can run
    ``prepare``."""
    f = paths.PROCESSED / f"term_text_{model_key}.npy"
    if not f.exists():
        return None
    emb = np.load(f)
    return emb if emb.ndim == 2 and emb.shape[0] == len(onto.ids) else None


def text_embeddings(onto: Ontology, model_key: str = "minilm", batch_size: int = 128) -> np.ndarray:
    """L2-normalised sentence embeddings of ``"{name}. {def}"``; the HF cache lives in data/raw/hf."""
    model = load_text_model(model_key)
    emb = model.encode(
        term_sentences(onto), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
    return emb.astype(np.float32)


def undirected_adjacency(onto: Ontology) -> sp.csr_matrix:
    """Symmetric 0/1 adjacency of the BP DAG over all relation types (regulates etc. included)."""
    rows = [onto.index[c] for c, _, p in onto.edges]
    cols = [onto.index[p] for _, _, p in onto.edges]
    n = len(onto.ids)
    a = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    a = ((a + a.T) > 0).astype(float).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def spectral_embedding(onto: Ontology, dim: int = SPECTRAL_DIM) -> np.ndarray:
    """Smallest non-trivial eigenvectors of the normalised Laplacian, scaled by D^-1/2 and standardised."""
    a = undirected_adjacency(onto)
    deg = np.asarray(a.sum(axis=1)).ravel()
    dinv = np.where(deg > 0, deg**-0.5, 0.0)
    lap = sp.identity(a.shape[0]) - sp.diags(dinv) @ a @ sp.diags(dinv)
    vals, vecs = eigsh(lap.tocsc(), k=dim + 1, sigma=-1e-3, which="LM")  # shift-invert: smallest eigenvalues
    order = np.argsort(vals)
    vecs = vecs[:, order][:, 1:]  # drop the trivial (constant) eigenvector
    emb = vecs * dinv[:, None]
    emb = (emb - emb.mean(axis=0)) / (emb.std(axis=0) + 1e-12)
    return emb.astype(np.float32)


def term_scalars(onto: Ontology, split: str) -> np.ndarray:
    """(n_terms, 3): depth_max / max_depth, log1p(training count), IA of the split."""
    _, dmax = onto.depths()
    d = split_dir(split)
    counts = np.asarray(sp.load_npz(d / "train_labels.npz").sum(axis=0)).ravel()
    ia_map = read_ia(d / f"IA_{split}.txt")
    ia = np.array([ia_map.get(t, 0.0) for t in onto.ids])
    return np.stack([dmax / max(dmax.max(), 1), np.log1p(counts), ia], axis=1).astype(np.float32)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-model", nargs="+", default=["minilm"], choices=list(TEXT_MODELS))
    ap.add_argument("--skip-text", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute text embeddings that already exist")
    ap.add_argument(
        "--fetch-only",
        action="store_true",
        help="only download the text models into data/raw/hf (needs internet)",
    )
    a = ap.parse_args(argv)
    if a.fetch_only:
        for key in a.text_model:
            load_text_model(key)
            log.info("text model %s is cached", TEXT_MODELS[key])
        return
    onto = Ontology.load()
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    if not a.skip_text:
        for key in a.text_model:
            have = None if a.force else cached_text_embeddings(onto, key)
            if have is not None:
                log.info(
                    "text embeddings %s %s already exist: the model is not loaded (--force)", key, have.shape
                )
                continue
            try:
                emb = text_embeddings(onto, key)
            except RuntimeError as e:
                if key == "minilm":  # the default text input of every model
                    raise
                log.warning("skipping the %s text embeddings (only the E15 ablation uses them): %s", key, e)
                continue
            np.save(paths.PROCESSED / f"term_text_{key}.npy", emb)
            log.info("text embeddings %s %s", key, emb.shape)
    spec = spectral_embedding(onto)
    np.save(paths.PROCESSED / "term_spectral.npy", spec)
    log.info("spectral embeddings %s", spec.shape)
    for split in SPLITS:
        np.save(split_dir(split) / "term_scalars.npy", term_scalars(onto, split))


if __name__ == "__main__":
    main()
