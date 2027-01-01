
# PROCURA - System Architecture

## Document Collections

### Collection A: Tender
- Main tender documents.
- Tender corrigendums.
- Amendments and supporting documents.

### Collection B: Company
- Annual reports.
- Financial statements.
- Product datasheets.
- Company certifications.

## Processing Pipeline

1. Document ingestion.
2. Layout-aware PDF parsing.
3. Metadata extraction.
4. Parent-child chunking.
5. Embedding generation.
6. Vector and keyword indexing.
7. Hybrid retrieval.
8. Reranking.
9. Compliance verification.
10. Structured report generation.

## Application Layers

- Frontend: Streamlit.
- API: FastAPI.
- Validation: Pydantic.
- Orchestration: LangGraph.
- Retrieval: Qdrant, BM25 and FlashRank.
- Document processing: Docling.
- Language model: Google Gemini.

## Workspace Isolation

Every indexed document and chunk must carry
a workspace identifier and document role.

Retrieval and deletion operations must respect
workspace boundaries.

## Evidence Policy

Compliance findings must preserve source document
references and page-level evidence.

Insufficient evidence must be marked REVIEW.
