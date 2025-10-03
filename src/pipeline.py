import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from sentence_transformers import SentenceTransformer
from vector_store import VectorStore
import os

CHUNK_SIZE = 2048  # characters per chunk for large docs

class IngestionPipeline:
    def __init__(self, store):
        self.model = SentenceTransformer("all-mpnet-base-v2", device="cpu")
        self.store = store

    def ingest_document(self, doc_text, doc_id, metadata=None):
        chunks = [doc_text[i:i+CHUNK_SIZE] for i in range(0, len(doc_text), CHUNK_SIZE)]
        print(f"Ingesting document '{doc_id}' with {len(chunks)} chunks...")
        embeddings = self.model.encode(chunks)
        metas = [{"doc_id": doc_id, "chunk": i, "text": chunk, "metadata": metadata or {}} for i, chunk in enumerate(chunks)]
        self.store.add(embeddings, metas)
        return {"chunks_ingested": len(chunks)}

    def ingest_from_file(self, file_path, doc_id, metadata=None):
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        return self.ingest_document(text, doc_id, metadata)
