from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sentiment Analysis API",
    description="API for Sentiment Analysis using a pre-trained model",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class TextInput(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    text: str
    label: str
    score: float
    confidence_percentage: float

classifier = None
model_info = {}

# ------------------- Model Loading ------------------- #
def load_model():
    global classifier, model_info
    try:
        model_path = "model/"  # local model folder
        if Path(model_path).exists():
            logger.info(f"Loading local model from {model_path}")
            model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)
            tokenizer = AutoTokenizer.from_pretrained(model_path)
        else:
            logger.warning(f"Local model not found at {model_path}. Loading default HuggingFace model.")
            # Default HF sentiment-analysis model
            classifier_pipeline = pipeline("sentiment-analysis")
            classifier = classifier_pipeline
            model_info.update({
                "model_path": "huggingface/default",
                "labels": ["NEGATIVE", "POSITIVE"]
            })
            logger.info("Default Hugging Face model loaded successfully.")
            return True

        # If local model exists, use pipeline
        classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)
        model_info.update({
            "model_path": model_path,
            "num_labels": 2,
            "labels": ["negative", "positive"]
        })
        logger.info(f"Local model loaded successfully from {model_path}")
        return True
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False

# ------------------- Lifespan Event ------------------- #
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    success = load_model()
    if not success:
        logger.error("Failed to load model on startup.")
    else:
        logger.info("Model loaded successfully on startup.")
    yield
    # shutdown logic if needed
    logger.info("Shutting down API...")

app.router.lifespan_context = lifespan

def normalize_label(label: str) -> str:
    """Map model labels (POSITIVE, LABEL_1, positive...) to 'positive' or 'negative'."""
    return "positive" if label.upper() in {"POSITIVE", "LABEL_1", "POS"} else "negative"


def to_response(text: str, result: dict) -> SentimentResponse:
    return SentimentResponse(
        text=text,
        label=normalize_label(result["label"]),
        score=result["score"],
        confidence_percentage=round(result["score"] * 100, 2),
    )


class BatchResponse(BaseModel):
    predictions: list[SentimentResponse]


# ------------------- Routes ------------------- #
@app.get("/")
async def root():
    return {
        "message": "Welcome to the Sentiment Analysis API",
        "model_info": model_info,
        "model_loaded": classifier is not None
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy" if classifier else "unhealthy", "model_loaded": classifier is not None}

@app.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(input_data: TextInput):
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    try:
        result = classifier(input_data.text)[0]
        return to_response(input_data.text, result)
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail="Error during prediction.")

@app.post("/batch_predict", response_model=BatchResponse)
async def batch_predict(texts: list[str]):
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    try:
        results = classifier(texts)
        return BatchResponse(predictions=[to_response(t, r) for t, r in zip(texts, results)])
    except Exception as e:
        logger.error(f"Error during batch prediction: {e}")
        raise HTTPException(status_code=500, detail="Error during batch prediction.")

# ------------------- Run Uvicorn ------------------- #
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
