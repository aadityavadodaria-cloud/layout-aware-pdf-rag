"""Build and publish a consistent local snapshot of PDFs, rows and embeddings."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile

from filelock import FileLock

from . import CHILD_WORDS, DOCUMENTS, EMBED, LANG, STORAGE, VISION, layout


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(data)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED)


def _file_id(name, blob):
    settings = [name, EMBED, CHILD_WORDS, LANG, VISION, layout.pdf.__version__,
                sha256(Path(layout.__file__).read_bytes()).hexdigest()]
    return sha256(json.dumps(settings).encode() + blob).hexdigest()


def _embedding_text(row):
    return f"{row['metadata']['section']}\n{row['document']}".strip()


def _prior_vectors(collection, source):
    # Same embedding model and exact text only. Metadata can be updated without
    # re-encoding every unchanged paragraph in a revised document.
    result = collection.get(where={"source": source}, include=["documents", "metadatas", "embeddings"])
    if not result["ids"]:
        return {}
    return {_embedding_text(dict(document=text, metadata=meta)): vector.tolist()
            for text, meta, vector in zip(result["documents"], result["metadatas"], result["embeddings"])}


def _prepare(name, blob, collection, rebuild, status):
    version = _file_id(name, blob)
    cache = STORAGE / "extracted" / (version + ".json")
    if cache.exists() and not rebuild:
        doc = json.loads(cache.read_text(encoding="utf-8"))
        indexed = collection.get(where={"version": version}, include=[])["ids"]
        if set(indexed) == {r["id"] for r in doc["children"]}:
            return doc
    status(f"Reading {name}")
    doc = layout.extract(blob, name, version)
    doc["digest"] = sha256(blob).hexdigest()
    rows = doc["children"]
    previous = {} if rebuild else _prior_vectors(collection, name)
    status(f"{name} | {doc['pages']} pages, {len(doc['tables'])} tables, {len(rows)} chunks")
    for start in range(0, len(rows), 64):
        group = rows[start:start+64]
        texts = [_embedding_text(r) for r in group]
        needed = list(dict.fromkeys(t for t in texts if t not in previous))
        if needed:
            vectors = encoder().encode(needed, batch_size=16, normalize_embeddings=True,
                                       show_progress_bar=False)
            previous.update(zip(needed, vectors.tolist()))
        collection.upsert(ids=[r["id"] for r in group], documents=[r["document"] for r in group],
                          metadatas=[r["metadata"] for r in group], embeddings=[previous[t] for t in texts])
    atomic_write(cache, json.dumps(doc, ensure_ascii=False).encode())
    return doc


def synchronize(uploads=None, *, rebuild=False, status=print):
    import chromadb
    DOCUMENTS.mkdir(exist_ok=True, parents=True)
    STORAGE.mkdir(exist_ok=True, parents=True)
    uploads = uploads or {}
    for name in uploads:
        if Path(name).name != name or Path(name).suffix.lower() != ".pdf" or ":" in name:
            raise ValueError("An uploaded PDF must have a plain filename.")
    with FileLock(str(STORAGE / "write.lock")):
        client = chromadb.PersistentClient(path=str(STORAGE))
        # Embedding models with incompatible dimensions must never share a collection.
        collection = client.get_or_create_collection(
            name="pdf_" + sha256(EMBED.encode()).hexdigest()[:16],
            metadata={"hnsw:space": "cosine"}, embedding_function=None)
        files = {p.name for p in DOCUMENTS.iterdir() if p.is_file() and p.suffix.lower()==".pdf"}
        if os.name == "nt":
            files = {name for name in files if name.casefold() not in {n.casefold() for n in uploads}}
        documents = {}
        for name in sorted(files | uploads.keys()):
            blob = uploads[name] if name in uploads else (DOCUMENTS / name).read_bytes()
            doc = _prepare(name, blob, collection, rebuild, status)
            documents[doc["version"]] = doc
            for warning in doc["warnings"]:
                status(f"{name} | {warning}")
        for name, blob in uploads.items():
            atomic_write(DOCUMENTS / name, blob)
        pointer = STORAGE / "active.json"
        snapshot = json.dumps(sorted(documents)).encode()
        atomic_write(pointer, snapshot)
        records = [r for doc in documents.values() for r in doc["children"]]
        live = {r["id"] for r in records}
        obsolete = set(collection.get(include=[])["ids"]) - live
        if obsolete:
            collection.delete(ids=list(obsolete))
        for path in (STORAGE / "extracted").glob("*.json"):
            if len(path.stem) == 64 and all(c in "0123456789abcdef" for c in path.stem) and path.stem not in documents:
                path.unlink()
        return dict(collection=collection, documents=documents, records=records,
                    by_id={r["id"]: r for r in records}, snapshot=snapshot, files=_files())


def _files():
    return sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns)
                  for p in DOCUMENTS.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")


def current(state):
    pointer = STORAGE / "active.json"
    return pointer.is_file() and state["snapshot"] == pointer.read_bytes() and state["files"] == _files()
