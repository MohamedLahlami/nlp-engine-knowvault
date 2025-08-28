# NLP Summarizer (Sumy Extraction Summarizer)

## Overview

This project is an extractive text summarization API built with FastAPI. It leverages the Sumy library to provide multiple summarization algorithms (LexRank, LSA, TextRank) for English and French documents. The service exposes a REST endpoint for summarization and is designed for easy deployment via Docker or locally on Windows.

## Requirements

- Python 3.10+
- See `requirements.txt` for dependencies

## Run the project

### Run with Docker (recommended)

```bash
docker build -t ai-summarizer:1 .
docker run --rm -p 5001:5001 ai-summarizer:1
```

### Run locally

```bash
python -m venv .venv`
`.\.venv\Scripts\Activate.ps1`
`pip install -r requirements.txt`
`uvicorn app.main:app --reload --port 5001
```

### Test

```bash
curl -X POST http://localhost:5001/summarize -H 'Content-Type: application/json' -d '{"document":"FastAPI is a modern web framework...", "sentences":3, "algorithm":"lexrank", "language":"english"}'
```

## API Endpoints

### `POST /summarize`

Summarizes a document using the specified algorithm and language.

- **Request Body** (`application/json`):
  - `document` (str): Raw text to summarize
  - `sentences` (int): Number of sentences in summary (default: 3, max: 10)
  - `algorithm` (str): One of `lexrank`, `lsa`, `textrank`
  - `language` (str): `english` or `french`
- **Response**:
  - `summary` (str): The summarized text
  - `sentences_returned` (int): Number of sentences in summary
  - `algorithm` (str): Algorithm used
  - `language` (str): Language used

### `GET /health`

Returns `{ "status": "ok" }` if the service is running.

## Summarization Algorithms

- **LexRank**: Graph-based centrality scoring for sentences.
- **LSA**: Latent Semantic Analysis for topic extraction.
- **TextRank**: Similar to LexRank, but uses different graph construction.

## License

This project is licensed under the MIT License
