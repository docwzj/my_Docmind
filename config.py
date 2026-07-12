from pathlib import Path

from decouple import config as env_config

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

CHROMA_DIR = str(DATA_DIR / "chroma_db")
MILVUS_DB_PATH = str(DATA_DIR / "milvus_lite_v2.db")
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50
TOP_K = 4

VECTOR_DB = "milvus"

LLM_API_KEY = env_config("LLM_API_KEY", default="")
LLM_BASE_URL = env_config("LLM_BASE_URL", default="https://api.deepseek.com/v1")
LLM_MODEL = env_config("LLM_MODEL", default="deepseek-chat")

EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

MILVUS_MODE = "standalone"
MILVUS_URI = "http://localhost:19530"
MILVUS_TOKEN = ""

SELF_RAG_MODE = "scoring"
SELF_RAG_MIN_SCORE = 3
SELF_RAG_ENABLE_BM25 = True
SELF_RAG_BM25_TOP_K = 8
