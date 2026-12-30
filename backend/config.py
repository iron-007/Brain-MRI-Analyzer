import os
from pathlib import Path
from dotenv import load_dotenv

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env file from project root if present
load_dotenv(BASE_DIR / ".env")

# Model Configuration
MODEL_PATH = os.getenv(
    "MODEL_PATH",
    str(BASE_DIR / "saved_models" / "final_densenet121_model.keras")
)
MODEL_NAME = os.getenv("MODEL_NAME", "DenseNet121")
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ["glioma", "notumor", "pituitary"]

# Groq AI Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_ENABLED = bool(GROQ_API_KEY.strip())

# Server Configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "*",
]
