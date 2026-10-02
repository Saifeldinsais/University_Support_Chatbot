"""Build the FAISS index from the knowledge base."""

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from rag.retriever import EMBEDDING_MODEL, INDEX_DIR, ROOT, get_embeddings

KB_DIR = ROOT / "knowledge_base"


def split_into_chunks(text, source):
    """Split one Markdown file into one Document per "## section"."""
    title = ""
    heading = None
    lines = []
    chunks = []

    def finish_section():
        body = "\n".join(lines).strip()
        if heading and body:
            chunks.append(Document(
                page_content=f"{heading}\n\n{body}",
                metadata={"source": source, "title": title, "section": heading},
            ))

    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            finish_section()
            heading = line[3:].strip()
            lines = []
        else:
            lines.append(line)
    finish_section()

    return chunks


def load_chunks(kb_dir=KB_DIR):
    """Read every knowledge base file and return all chunks."""
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        chunks += split_into_chunks(path.read_text(), path.name)
    return chunks


def main():
    chunks = load_chunks()
    print(f"{len(chunks)} chunks from {len(list(KB_DIR.glob('*.md')))} documents")

    print(f"Embedding with {EMBEDDING_MODEL} (downloads the model on the first run) ...")
    vectorstore = FAISS.from_documents(chunks, get_embeddings())
    vectorstore.save_local(str(INDEX_DIR))

    print(f"Saved {vectorstore.index.ntotal} vectors of {vectorstore.index.d} numbers each"
          f" -> {INDEX_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
