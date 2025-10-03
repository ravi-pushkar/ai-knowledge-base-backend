import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from sentence_transformers import SentenceTransformer
from vector_store import VectorStore

class SearchService:
    def __init__(self, store):
        self.model = SentenceTransformer("all-mpnet-base-v2")
        self.store = store

    def semantic_search(self, query, k=5):
        vec = self.model.encode(query)
        results = self.store.search(vec, k)
        print(f"Search found {len(results)} results for query: '{query}'")
        return results

    def answer_question(self, query):
        results = self.semantic_search(query)
        answers = [r["text"] for r in results]
        print(f"Answering question '{query}' with {len(answers)} passages")
        return {"answers": answers}

    def completeness_check(self, doc_id):
        entries = [meta for meta in self.store.doc_meta.values() if meta["doc_id"] == doc_id]
        coverage = len(entries)
        print(f"Completeness for doc_id '{doc_id}': {coverage} chunks found")
        return {"doc_id": doc_id, "chunks_found": coverage}
