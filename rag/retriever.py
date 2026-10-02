"""Search the knowledge base index."""

import re
import sys
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "rag" / "faiss_index"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
K = 3
FETCH_K = 12
COURSE_CODES = ["CSE321", "CSE322", "CSE323"]
COURSE_CODE_PATTERN = re.compile(r"\bcse\s*-?\s*32[123]\b", re.IGNORECASE)

_vectorstore = None


def get_embeddings():
    """Embedding model shared by the index builder and the retriever."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def _load():
    global _vectorstore
    if _vectorstore is None:
        if not INDEX_DIR.exists():
            raise FileNotFoundError(
                "The FAISS index is missing. Build it with:  python -m rag.build_rag"
            )
        # the index is a pickle we built ourselves
        _vectorstore = FAISS.load_local(
            str(INDEX_DIR), get_embeddings(), allow_dangerous_deserialization=True
        )


def wrong_course(source, query):
    """True if the file belongs to one course and the query names a different one."""
    mentioned = [code for code in COURSE_CODES if code.lower() in query.lower()]
    file_course = source.split("_")[0]
    return bool(mentioned) and file_course in COURSE_CODES and file_course not in mentioned


def retrieve(query, k=K):
    """Return the k chunks closest to the query, closest first."""
    _load()
    searches = [query]
    without_code = COURSE_CODE_PATTERN.sub(" ", query).strip()
    if without_code and without_code != query:
        searches.append(without_code)

    found = {}
    for text in searches:
        for doc, distance in _vectorstore.similarity_search_with_score(text, k=FETCH_K):
            if wrong_course(doc.metadata["source"], query):
                continue
            key = (doc.metadata["source"], doc.metadata["section"])
            if key not in found or distance < found[key]["distance"]:
                found[key] = {
                    "source": doc.metadata["source"],
                    "section": doc.metadata["section"],
                    "text": doc.page_content,
                    "distance": float(distance),
                }
    return sorted(found.values(), key=lambda result: result["distance"])[:k]


def main():
    queries = sys.argv[1:] or [
        "How many marks do I lose for a late submission?",
        "I cannot upload my assignment",
    ]
    for query in queries:
        print(f"\n{query!r}")
        for result in retrieve(query):
            print(f"  {result['distance']:.2f}  {result['source']}  >  {result['section']}")


if __name__ == "__main__":
    main()
