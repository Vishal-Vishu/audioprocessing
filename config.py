# config.py

# ==============================
# OLLAMA CONFIGURATION
# ==============================

# Base URL for local Ollama server
OLLAMA_BASE_URL = "http://localhost:11434"

# Qwen model (installed via Ollama)
OLLAMA_MODEL_CHAT = "qwen2.5:0.5b"

# Embeddings model (optional but recommended)
# You can use Ollama embeddings or keep sentence-transformers
OLLAMA_MODEL_EMBED = "nomic-embed-text"

# ==============================
# AUDIO CONFIG
# ==============================

# NOTE:
# Ollama currently does NOT support audio transcription directly.
# You will need Whisper (local) for audio → text

WHISPER_MODEL = "base"   # options: tiny, base, small, medium, large

# ==============================
# FILE PATHS
# ==============================

UPLOAD_DIR = "data/uploads"
TEMP_AUDIO_PATH = "temp.wav"

# ==============================
# CHUNKING CONFIG
# ==============================

CHUNK_SIZE = 300
TOP_K = 3