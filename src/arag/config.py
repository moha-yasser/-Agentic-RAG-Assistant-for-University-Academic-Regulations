"""Central configuration, read once from environment / .env."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    # LLM served by LM Studio (OpenAI-compatible API)
    llm_base_url: str = _env("LLM_BASE_URL", "http://localhost:1234/v1")
    llm_api_key: str = _env("LLM_API_KEY", "lm-studio")
    llm_model: str = _env("LLM_MODEL", "qwen/qwen3.5-9b")
    llm_temperature: float = float(_env("LLM_TEMPERATURE", "0.1"))
    # "none" disables Qwen's thinking mode in LM Studio (≈10x faster per call)
    llm_reasoning_effort: str = _env("LLM_REASONING_EFFORT", "none")

    # Multilingual embeddings (Arabic + English), run locally with sentence-transformers
    embedding_model: str = _env("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    embedding_query_prefix: str = _env("EMBEDDING_QUERY_PREFIX", "query: ")
    embedding_doc_prefix: str = _env("EMBEDDING_DOC_PREFIX", "passage: ")
    embedding_device: str = _env("EMBEDDING_DEVICE", "cpu")

    data_dir: Path = ROOT / _env("DATA_DIR", "data/university")
    chroma_dir: Path = ROOT / _env("CHROMA_DIR", "storage/chroma")
    collection: str = _env("CHROMA_COLLECTION", "regulations")
    checkpoint_db: Path = ROOT / _env("CHECKPOINT_DB", "storage/checkpoints.sqlite")
    outbox_dir: Path = ROOT / _env("OUTBOX_DIR", "storage/outbox")

    # Router: auto = LoRA classifier when confident, else LLM; lora / llm force one.
    router_mode: str = _env("ROUTER_MODE", "auto")
    lora_adapter_dir: Path = ROOT / _env("LORA_ADAPTER_DIR", "models/intent-lora")
    lora_confidence: float = float(_env("LORA_CONFIDENCE", "0.80"))

    # Retrieval and self-correction
    top_k: int = int(_env("TOP_K", "4"))
    top_k_complex: int = int(_env("TOP_K_COMPLEX", "7"))
    max_retries: int = int(_env("MAX_RETRIES", "2"))


settings = Settings()
