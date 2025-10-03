from pydantic import BaseModel
from typing import List, Optional

class IngestRequest(BaseModel):
    doc_text: Optional[str] = None
    file_path: Optional[str] = None
    doc_id: str
    metadata: Optional[dict] = None

class SearchRequest(BaseModel):
    query: str
    k: Optional[int] = 5

class QARequest(BaseModel):
    query: str

class CompletenessRequest(BaseModel):
    doc_id: str
