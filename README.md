# Sentiment Analysis App

A two-part app for positive and negative sentiment: a FastAPI backend that serves a Hugging Face text-classification model, and a Streamlit front end for single texts and batches.

## How it works

- `backend/setup.py` downloads the fine-tuned model from a Weights & Biases artifact into `backend/model/`. If there's no local model, the API falls back to Hugging Face's default sentiment pipeline.
- `backend/app.py` serves the model:
  - `POST /predict` with `{"text": "..."}` returns the label (`positive` or `negative`), the score and a confidence percentage
  - `POST /batch_predict` with a list of texts returns one prediction per text
  - `GET /health` says whether the model is loaded
- `frontend/app.py` is a Streamlit page with single-text analysis, batch analysis (paste lines or upload a `.txt` file) and example texts. It calls the API at `API_BASE_URL`, `http://localhost:8000` by default.

## Run it

Backend:

```bash
cd backend
pip install -r requirements.txt
python setup.py     # optional: pulls the fine-tuned model; needs WANDB_API_KEY, MODEL_NAME and version in .env
python app.py       # API on http://localhost:8000
```

Front end, in a second terminal:

```bash
cd frontend
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Each folder also has a `dockerfile` and a `start.sh` for running it in a container.

## Tech

FastAPI, Hugging Face Transformers, PyTorch, Weights & Biases, Streamlit, Docker.
