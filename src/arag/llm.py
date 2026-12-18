"""Model factories: chat LLM (LM Studio) and multilingual embeddings."""
import re
from functools import lru_cache

from langchain_openai import ChatOpenAI

from arag.config import settings

_THINK = re.compile(r"<think>.*?</think>", re.S)


@lru_cache
def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        reasoning_effort=settings.llm_reasoning_effort or None,
        timeout=180,
        max_retries=1,
    )


def structured(schema):
    """LLM bound to a Pydantic schema via LM Studio's JSON-schema constrained decoding."""
    return get_llm().with_structured_output(schema, method="json_schema")


def text_of(msg) -> str:
    """Message content without any leaked <think> block."""
    return _THINK.sub("", msg.content if hasattr(msg, "content") else str(msg)).strip()


@lru_cache
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True, "prompt": settings.embedding_doc_prefix},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": settings.embedding_query_prefix},
    )
