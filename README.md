# Sentiment Classification System

Chapter 3 Project 1 - Deep Learning for NLP (TensorFlow / Keras).

Automatically classify review text as positive or negative sentiment using a
neural network: a learned Embedding layer feeding an LSTM. Unlike Chapter 2's
averaged word embeddings, the LSTM reads the review as a SEQUENCE, so it
understands word order - it can tell "not good" from "good".

Chapter 3 tools only: TensorFlow / Keras (plus FastAPI + Uvicorn for serving).
No Transformers/BERT (Chapter 4) and no Word2Vec/FastText (Chapter 2).

## Architecture: train off-cloud, serve on AWS free tier

```
TRAIN  (Google Colab, free GPU):  IMDB reviews -> tokenize + pad -> Embedding+LSTM
                                  -> train -> save sentiment_model.keras + tokenizer.pkl
SERVE  (AWS EC2 t3.micro, free):  FastAPI loads the 2 artifacts -> POST /predict
                                  (tensorflow-cpu + swap, NO retraining)
```

Training never runs on the free-tier server (1 GB RAM is too small); it runs on
Colab's GPU. The server only loads the saved model and predicts.

## Project structure

```
sentiment_classification_system/
|-- data/{raw,processed,sample}/
|-- models/                 # saved artifacts (generated)
|-- notebooks/              # Colab training notebook
|-- deploy/                 # AWS EC2 systemd unit + setup script
|-- src/
|   |-- api/        # FastAPI service -> POST /predict
|   |-- data/       # load + tokenize/pad
|   |-- model/      # build (LSTM/GRU), train, evaluate
|   |-- serve/      # shared Predictor + interactive CLI
|   |-- utils/      # paths + hyperparameters
|-- requirements.txt
|-- README.md
|-- main.py         # train -> compare GRU -> evaluate -> demo
```

## Quick start (local, on the bundled sample)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt

python data/sample/generate_sample_data.py   # creates the offline sample
python main.py                                # train + evaluate + demo

python -m src.serve.predict_cli               # interactive
uvicorn src.api.app:app --reload              # API, open http://127.0.0.1:8000/docs
```

For the real model, train on Google Colab with full IMDB (see notebooks/), then
copy sentiment_model.keras + tokenizer.pkl into models/ and serve.

## API

`POST /predict`

Request:
```json
{ "text": "this movie was absolutely brilliant" }
```

Response:
```json
{ "text": "this movie was absolutely brilliant", "sentiment": "positive", "confidence": 0.97 }
```

The API loads only the saved artifacts and never retrains during a request.

## Deploy (AWS EC2 free tier)

Train on Colab, push this repo to GitHub, launch a t3.micro, add a 2 GB swapfile,
install with tensorflow-cpu, and run the API as a systemd service (deploy/). Full
step-by-step in the build guide (Phase 13), with cost/teardown notes (Phase 14).
