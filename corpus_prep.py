import pandas as pd
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from .config import CORPUS_FILE, DB_DIR, EMBEDDING_MODEL_NAME


def load_corpus() -> pd.DataFrame:
    if not CORPUS_FILE.exists():
        raise FileNotFoundError(f"Corpus file not found at {CORPUS_FILE}")

    df = pd.read_csv(CORPUS_FILE)
    required = {"id", "title", "category", "en", "hi", "bn", "faqs"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    return df


def build_documents(df: pd.DataFrame) -> List[Document]:
    docs: List[Document] = []

    for _, row in df.iterrows():
        scheme_id = str(row["id"])
        title = str(row["title"])
        category = str(row["category"])
        faqs = str(row["faqs"])

        base_meta = {
            "id": scheme_id,
            "title": title,
            "category": category,
            "source": "schemes_multilingual_sample",
        }

        # English
        content_en = f"{title}\n\n{row['en']}\n\nFAQs:\n{faqs}"
        docs.append(
            Document(
                page_content=str(content_en),
                metadata={**base_meta, "lang": "en"},
            )
        )

        # Hindi
        content_hi = f"{title}\n\n{row['hi']}\n\nFAQs:\n{faqs}"
        docs.append(
            Document(
                page_content=str(content_hi),
                metadata={**base_meta, "lang": "hi"},
            )
        )

        # Bangla
        content_bn = f"{title}\n\n{row['bn']}\n\nFAQs:\n{faqs}"
        docs.append(
            Document(
                page_content=str(content_bn),
                metadata={**base_meta, "lang": "bn"},
            )
        )

    return docs


def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", "?", "!", " "],
    )
    return splitter.split_documents(docs)


def build_vector_store(chunks: List[Document]) -> Chroma:
    print(f"Loading embeddings: {EMBEDDING_MODEL_NAME}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    print(f"Building Chroma DB at {DB_DIR}")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
    )
    vectordb.persist()
    return vectordb


def prepare_corpus():
    print(f"Loading corpus from: {CORPUS_FILE}")
    df = load_corpus()
    print(f"Rows: {len(df)}")

    print("Building documents...")
    docs = build_documents(df)
    print(f"Docs: {len(docs)}")

    print("Chunking documents...")
    chunks = chunk_documents(docs)
    print(f"Chunks: {len(chunks)}")

    print("Building vector store...")
    build_vector_store(chunks)
    print("Done.")


if __name__ == "__main__":
    prepare_corpus()
