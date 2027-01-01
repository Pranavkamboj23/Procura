# PROCURA

### Automated Public Procurement & Tender Compliance Engine

PROCURA is an AI-powered document intelligence and compliance verification platform designed to automate public procurement tender analysis.

## Problem

Evaluating government procurement tenders requires manually reviewing lengthy tender documents, corrigendums, financial records and technical datasheets.

This process is time-consuming and makes it difficult to consistently verify eligibility requirements and technical compliance.

## Solution

PROCURA aims to automate tender evaluation through a structured, evidence-backed compliance workflow.

### Core Features

- Automated Bid / No-Bid qualification analysis.
- Financial and legal eligibility verification.
- Corrigendum and amendment detection.
- Technical specification comparison.
- Exportable compliance matrices in CSV and Excel.
- Citation-grounded document Q&A.
- Isolated workspaces for individual evaluations.

## Technology Stack

- Python 3.13
- FastAPI
- Pydantic
- IBM Docling
- Qdrant
- Sentence Transformers
- BM25
- FlashRank
- LangGraph
- Google Gemini API
- Streamlit
- Pytest
- RAGAS

## Architecture

PROCURA uses a dual-collection document architecture:

1. Tender documents and corrigendums.
2. Company financial records and product datasheets.

Documents are parsed, chunked, indexed and retrieved using hybrid search. Retrieved evidence is used in structured compliance verification workflows.

## Project Status

**Current stage:** Foundation and environment setup.

The project is under active development. Features and evaluation results will be documented as they are implemented and verified.

## Development

The development roadmap and technical requirements are maintained in the `docs/` directory.

## License

To be determined.
