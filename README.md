# Run locally

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 5001

# Test

curl -X POST http://localhost:5001/summarize \
 -H 'Content-Type: application/json' \
 -d '{"document":"FastAPI is a modern web framework...", "sentences":3, "algorithm":"lexrank", "language":"english"}'

# Docker

docker build -t ai-summarizer:1 .
docker run --rm -p 5001:5001 ai-summarizer:1
