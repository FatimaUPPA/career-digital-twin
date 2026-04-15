"""
ingest.py — Load markdown documents from ./docs, chunk them,
embed them, and store them in ChromaDB.

Usage:
    python ingest.py
"""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

load_dotenv()


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_embedding_model(config: dict):
    provider = config["embedding"]["provider"]
    model = config["embedding"]["model"]

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=model)

    elif provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=model)

    else:
        raise ValueError(f"Unsupported embedding provider: {provider}")


def ingest(config_path: str = "config.yaml"):
    config = load_config(config_path)
    docs_path = config["docs_path"]
    chunk_size = config["chunking"]["chunk_size"]
    chunk_overlap = config["chunking"]["chunk_overlap"]
    chroma_path = config["vectorstore"]["path"]
    collection = config["vectorstore"]["collection"]

    print(f"📂 Loading documents from: {docs_path}")
    loader = DirectoryLoader(
        docs_path,
        glob="[!.]*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    docs = loader.load()
    print(f"   Loaded {len(docs)} document(s)")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(docs)
    print(f"   Split into {len(chunks)} chunk(s)")

    # Add source filename as metadata
    for chunk in chunks:
        source = Path(chunk.metadata.get("source", "unknown")).name
        chunk.metadata["source_file"] = source

    print(f"🔗 Loading embedding model: {config['embedding']['model']}")
    embeddings = get_embedding_model(config)

    print(f"💾 Storing in ChromaDB at: {chroma_path}")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection,
        persist_directory=chroma_path,
    )

    print(f"\n✅ Ingestion complete — {len(chunks)} chunks stored in '{collection}'")
    return vectorstore


if __name__ == "__main__":
    ingest()
