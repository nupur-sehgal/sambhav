import os
import re
from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from db import list_targets, describe_collection, get_collection_schema_dict

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

STOPWORDS = {
    "how", "many", "much", "what", "which", "who", "are", "is", "the", "of",
    "a", "an", "in", "on", "for", "to", "have", "has", "with", "and", "or",
    "list", "show", "all", "give", "me", "total", "number", "count", "there",
}


class LocalEmbeddings(Embeddings):
    """Runs sentence-transformers on this computer: no API, no quota."""

    @staticmethod
    @lru_cache(maxsize=1)
    def _model():
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(MODEL_NAME)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model().encode(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model().encode(text).tolist()


def _tokens(text: str) -> set[str]:
    """Lowercase words, plus the parts of snake_case words and simple singulars."""
    out: set[str] = set()
    for word in re.findall(r"[a-z0-9_]+", text.lower()):
        out.add(word)
        for part in word.split("_"):
            if part:
                out.add(part)
                if len(part) > 3 and part.endswith("s"):
                    out.add(part[:-1])
    return out - STOPWORDS


_store = None
_keywords: dict[tuple[str, str], set[str]] = {}
_doc_freq: dict[str, int] = {}


def _get_store() -> InMemoryVectorStore:
    """Build the vector store and the keyword index once."""
    global _store
    if _store is None:
        store = InMemoryVectorStore(LocalEmbeddings())
        texts, metas = [], []

        for db_name, coll_name in list_targets():
            schema = get_collection_schema_dict(db_name, coll_name)
            if not schema:
                continue  # skip empty collections

            texts.append(describe_collection(db_name, coll_name))
            metas.append({"db": db_name, "collection": coll_name})

            # Words from names, field names and every stored value.
            words = _tokens(f"{db_name} {coll_name}")
            for field, info in schema.items():
                words |= _tokens(field)
                for example in info.get("values", []):
                    words |= _tokens(str(example))
            _keywords[(db_name, coll_name)] = words

        for words in _keywords.values():
            for word in words:
                _doc_freq[word] = _doc_freq.get(word, 0) + 1

        store.add_texts(texts, metadatas=metas)
        _store = store
    return _store


def retrieve_targets(question: str, k: int = 3) -> list[tuple[str, str]]:
    """Top k (db, collection) pairs, combining meaning and exact-word matches."""
    store = _get_store()
    question_words = _tokens(question)

    # Meaning-based: a small bonus that fades with rank.
    vector_hits = store.similarity_search(question, k=10)
    scores: dict[tuple[str, str], float] = {}
    for rank, doc in enumerate(vector_hits):
        key = (doc.metadata["db"], doc.metadata["collection"])
        scores[key] = scores.get(key, 0.0) + 0.5 * (10 - rank) / 10

    # Word-based: rare matching words count more (1 / number of collections with it).
    for key, words in _keywords.items():
        lexical = sum(1.0 / _doc_freq[w] for w in question_words if w in words)
        if lexical:
            scores[key] = scores.get(key, 0.0) + lexical

    ranked = sorted(scores, key=scores.get, reverse=True)
    return ranked[:k]