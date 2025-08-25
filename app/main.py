import logging
import nltk
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal, Optional

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Ensure NLTK 'punkt' tokenizer is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    logger.info("NLTK 'punkt' tokenizer not found. Downloading...")
    nltk.download('punkt')

app = FastAPI(title="Extractive Summarization Service", version="1.0.0")

# CORS (adjust for your frontend origin if needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SUPPORTED_ALGOS = {
    "lexrank": LexRankSummarizer,
    "lsa": LsaSummarizer,
    "textrank": TextRankSummarizer,
}

SUPPORTED_LANGS = {
    "english",
    "french",
}

MAX_CHARS = 100_000  
MAX_SENTENCES = 10
DEFAULT_SENTENCES = 3
CHUNK_SENT_LIMIT = 60  # sentences per chunk before summarizing chunk-by-chunk


class SummarizeRequest(BaseModel):
    document: str = Field(..., description="Raw text to summarize")
    language: str = Field("english", description="Language for tokenization/stopwords")
    sentences: int = Field(DEFAULT_SENTENCES, ge=1, le=MAX_SENTENCES)
    algorithm: Literal["lexrank", "lsa", "textrank"] = Field("lexrank")


class SummarizeResponse(BaseModel):
    summary: str
    sentences_returned: int
    algorithm: str
    language: str


def _build_summarizer(language: str, algorithm: str):
    logger.info(f"Building summarizer: language={language}, algorithm={algorithm}")
    if language not in SUPPORTED_LANGS:
        logger.error(f"Unsupported language: {language}")
        raise HTTPException(status_code=400, detail=f"Unsupported language: {language}")

    SummarizerClass = SUPPORTED_ALGOS[algorithm]
    stemmer = Stemmer(language)
    summarizer = SummarizerClass(stemmer)
    summarizer.stop_words = get_stop_words(language)
    return summarizer


def _summarize_text(text: str, language: str, algorithm: str, n_sentences: int) -> str:
    logger.info(f"Summarizing text: language={language}, algorithm={algorithm}, n_sentences={n_sentences}")
    # 1) Tokenize into sentences to optionally chunk if very long
    parser = PlaintextParser.from_string(text, Tokenizer(language))
    sentences = list(parser.document.sentences)

    logger.info(f"Total sentences in document: {len(sentences)}")

    if len(sentences) <= CHUNK_SENT_LIMIT:
        # Single pass
        summarizer = _build_summarizer(language, algorithm)
        summary_sents = summarizer(parser.document, n_sentences)
        logger.info(f"Summary generated with {len(summary_sents)} sentences.")
        return " ".join(str(s) for s in summary_sents)

    # 2) Chunked pipeline: summarize each chunk, then summarize the concatenation
    chunks = []
    for i in range(0, len(sentences), CHUNK_SENT_LIMIT):
        chunk_sents = sentences[i : i + CHUNK_SENT_LIMIT]
        chunk_text = " ".join(str(s) for s in chunk_sents)
        chunk_parser = PlaintextParser.from_string(chunk_text, Tokenizer(language))
        summarizer = _build_summarizer(language, algorithm)
        # use a small proportion per chunk based on desired total
        per_chunk = max(1, min(n_sentences, len(chunk_sents) // 10 or 1))
        chunk_summary_sents = summarizer(chunk_parser.document, per_chunk)
        logger.info(f"Chunk {i // CHUNK_SENT_LIMIT + 1}: summarized {len(chunk_sents)} sentences into {len(chunk_summary_sents)}.")
        chunks.append(" ".join(str(s) for s in chunk_summary_sents))

    # Final pass over concatenated chunk summaries
    combined = "\n".join(chunks)
    final_parser = PlaintextParser.from_string(combined, Tokenizer(language))
    summarizer = _build_summarizer(language, algorithm)
    final_summary_sents = summarizer(final_parser.document, n_sentences)
    logger.info(f"Final summary generated with {len(final_summary_sents)} sentences.")
    return " ".join(str(s) for s in final_summary_sents)


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest):
    logger.info(f"Received summarize request: language={req.language}, algorithm={req.algorithm}, sentences={req.sentences}")
    text = (req.document or "").strip()
    if not text:
        logger.error("'document' cannot be empty")
        raise HTTPException(status_code=400, detail="'document' cannot be empty")
    if len(text) > MAX_CHARS:
        logger.error(f"Document too large (>{MAX_CHARS} chars)")
        raise HTTPException(status_code=413, detail=f"Document too large (>{MAX_CHARS} chars)")

    try:
        summary = _summarize_text(text, req.language, req.algorithm, req.sentences)
    except Exception as e:
        logger.exception(f"Summarization failed: {e}")
        raise HTTPException(status_code=500, detail=f"Summarization failed: {e}")

    logger.info("Summarization successful.")
    return SummarizeResponse(
        summary=summary,
        sentences_returned=len(summary.split(". ")),  # rough estimate
        algorithm=req.algorithm,
        language=req.language,
    )


@app.get("/health")
def health():
    return {"status": "ok"}