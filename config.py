from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Your CSV file
CORPUS_FILE = DATA_DIR / "schemes_multilingual_sample.csv"

DB_DIR = BASE_DIR / "vectorstore"
DB_DIR.mkdir(exist_ok=True)

OUTPUT_AUDIO_DIR = BASE_DIR / "outputs" / "generated_audio"
OUTPUT_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Multilingual embeddings for RAG
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

SUPPORTED_LANGS = ["en", "hi", "bn"]

# RAG thresholds
RETRIEVAL_CONFIDENCE_THRESHOLD = 0.4
GENERATION_CONFIDENCE_THRESHOLD = 0.5

# Conversation memory
MAX_MEMORY_TURNS = 3
