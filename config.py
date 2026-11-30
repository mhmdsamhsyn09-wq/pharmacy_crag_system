import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# تحميل المتغيرات من ملف .env تلقائياً إن وُجد
_env_file = BASE_DIR / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))
# مسارات المشروع والفهرس
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", BASE_DIR / "index"))
INDEX_PATH = INDEX_DIR / "faiss.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"

# إعدادات التقطيع (Chunking) والتضمين والاسترجاع
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

# موديل تضمين متعدد اللغات لدعم الأسئلة العربية والإنجليزية معاً
EMBED_MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", os.getenv("TOP_K", "6")))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.20"))
PRIMARY_BOOK_BOOST = float(os.getenv("PRIMARY_BOOK_BOOST", "0.05"))

# وضع اللغة الافتراضي: "auto" (نفس لغة السؤال) | "ar" | "en"
DEFAULT_LANG = os.getenv("DEFAULT_LANG", "auto").strip().lower()

# مزود النموذج (LLM):
# افتراضياً gemini للاختبار المحلي (أو huggingface عند الرفع على Hugging Face Spaces)
_default_provider = "huggingface" if os.getenv("SPACE_ID") else "gemini"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", _default_provider).strip().lower()

# إعدادات Gemini API (Google AI Studio)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GEMINI_API_BASE = os.getenv(
    "GEMINI_API_BASE",
    "https://generativelanguage.googleapis.com/v1beta",
).rstrip("/")

# إعدادات Hugging Face Inference API
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct").strip()
HF_TIMEOUT = float(os.getenv("HF_TIMEOUT", "60"))
HF_MAX_TOKENS = int(os.getenv("HF_MAX_TOKENS", "700"))

# إعدادات Ollama (اختياري محلياً)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b").strip()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
