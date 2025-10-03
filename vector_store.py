import faiss
import numpy as np
import os
import pickle

VECTOR_DIM = 768
INDEX_PATH = "faiss_index.bin"
META_PATH = "doc_meta.pkl"

class VectorStore:
    def __init__(self):
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            print("Loading existing FAISS index and metadata...")
            self.index = faiss.read_index(INDEX_PATH)
            self.doc_meta = self._load_meta()
        else:
            print("Creating new FAISS index and metadata store...")
            self.index = faiss.IndexFlatL2(VECTOR_DIM)
            self.doc_meta = {}

    def _load_meta(self):
        with open(META_PATH, 'rb') as f:
            return pickle.load(f)

    def add(self, vecs, metas):
        print(f"Adding {len(vecs)} vectors to the index...")
        self.index.add(np.array(vecs).astype(np.float32))
        next_id = len(self.doc_meta)
        for i, meta in enumerate(metas):
            self.doc_meta[next_id + i] = meta
        self.flush()
        print(f"Total indexed vectors after adding: {self.index.ntotal}")

    def search(self, vec, k=5):
        D, I = self.index.search(np.array([vec]).astype(np.float32), k)
        results = []
        for idx in I[0]:
            if idx >= 0 and idx in self.doc_meta:
                results.append(self.doc_meta[idx])
        return results

    def flush(self):
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, 'wb') as f:
            pickle.dump(self.doc_meta, f)

# Shared singleton instance
shared_vector_store = VectorStore()
