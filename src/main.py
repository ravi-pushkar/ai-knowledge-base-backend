from fastapi import FastAPI, UploadFile, Form
from vector_store import shared_vector_store
from pipeline import IngestionPipeline
from search import SearchService
from models import IngestRequest, SearchRequest, QARequest, CompletenessRequest

app = FastAPI()

pipeline = IngestionPipeline(shared_vector_store)
search_service = SearchService(shared_vector_store)

@app.post("/ingest")
async def ingest(req: IngestRequest):
    if req.doc_text:
        res = pipeline.ingest_document(req.doc_text, req.doc_id, req.metadata)
    elif req.file_path:
        res = pipeline.ingest_from_file(req.file_path, req.doc_id, req.metadata)
    else:
        return {"error": "No doc_text or file_path provided"}
    return res

@app.post("/search")
async def search(req: SearchRequest):
    results = search_service.semantic_search(req.query, req.k)
    return {"results": results}

@app.post("/qa")
async def qa(req: QARequest):
    return search_service.answer_question(req.query)

@app.post("/completeness")
async def completeness(req: CompletenessRequest):
    return search_service.completeness_check(req.doc_id)
