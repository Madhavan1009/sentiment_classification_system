# Lifecycle stage 9 - Model Deployment (sentiment API)
"""
FastAPI service exposing the sentiment model over HTTP.

The model + tokenizer are loaded ONCE at startup via the shared Predictor. No
training happens during a request - inference only loads the saved artifacts,
which is what lets it run on a small AWS free-tier instance.

Endpoints:
  GET  /         -> health check
  POST /predict  -> body {"text": "this movie was great"}
                    returns {"sentiment": "...", "confidence": ...}
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.serve.predictor import Predictor

app = FastAPI(title="Sentiment Classification System", version="1.0.0")

predictor = Predictor()


class ReviewRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The review text to classify")


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: ReviewRequest):
    """Classify a piece of text as positive or negative sentiment."""
    result = predictor.predict(request.text)
    return {
        "text": request.text,
        "sentiment": result["sentiment"],
        "confidence": result["confidence"],
    }
