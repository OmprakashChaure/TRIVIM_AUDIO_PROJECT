import hashlib
import logging
import math
import re
import struct
import threading
from typing import Any

import httpx

from ...core.config import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_PROVIDER,
    HUGGINGFACE_API_KEY,
    HUGGINGFACE_EMBEDDING_MODEL,
    LOCAL_EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_MODEL,
)
from ..llm_providers.base import ProviderFailure, json_response, post_with_retries, provider_error

logger = logging.getLogger(__name__)
_LOCAL_NEURAL_PROVIDERS = frozenset({"local_neural", "sentence_transformers"})
_LOCAL_PROVIDERS = frozenset({"local", *_LOCAL_NEURAL_PROVIDERS})
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, Any] = {}
_FALLBACK_WARNED = False


def is_local_embedding_provider(provider: str | None = None) -> bool:
    """Return True when the active or given embedding provider runs locally without external API calls."""
    resolved = provider if provider is not None else active_embedding_provider()
    return resolved in _LOCAL_PROVIDERS


def active_embedding_provider(openai_key_override: str | None = None) -> str:
    openai_key = OPENAI_API_KEY if openai_key_override is None else openai_key_override
    if EMBEDDING_PROVIDER in {"local", "local_neural", "sentence_transformers", "openai", "huggingface", "qwen3"}:
        if EMBEDDING_PROVIDER == "sentence_transformers":
            return "local_neural"
        return EMBEDDING_PROVIDER
    if openai_key:
        return "openai"
    return "unconfigured"


def active_embedding_model_name(openai_key_override: str | None = None) -> str:
    provider = active_embedding_provider(openai_key_override)
    if provider == "local":
        return f"local-ngram-proj-{EMBEDDING_DIMENSIONS}"
    if provider in _LOCAL_NEURAL_PROVIDERS:
        return f"{LOCAL_EMBEDDING_MODEL}:{EMBEDDING_DIMENSIONS}"
    if provider in {"huggingface", "qwen3"}:
        return HUGGINGFACE_EMBEDDING_MODEL
    return OPENAI_EMBEDDING_MODEL


def build_memory_embedding_text(
    title: str,
    content: str,
    topics: list[str] | None = None,
    entities: list[str] | None = None,
    decisions: list[str] | None = None,
    action_items: list[str] | None = None,
) -> str:
    """Combine a memory's core text and structured metadata for embedding."""
    parts = [title.strip(), content.strip()]
    for label, values in (
        ("Topics", topics),
        ("Entities", entities),
        ("Decisions", decisions),
        ("Action items", action_items),
    ):
        cleaned = [str(item).strip() for item in (values or []) if str(item).strip()]
        if cleaned:
            parts.append(f"{label}: {', '.join(cleaned)}")
    return "\n".join(part for part in parts if part)


def _normalize_l2(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def _fit_dimensions(vector: list[float], dimensions: int) -> list[float]:
    """Normalize and pad or truncate a dense embedding to match the database vector column."""
    if len(vector) == dimensions:
        return _normalize_l2(vector)
    if len(vector) < dimensions:
        normalized = _normalize_l2(vector)
        return normalized + [0.0] * (dimensions - len(normalized))
    return _normalize_l2(vector[:dimensions])


def _get_fastembed_model(model_name: str) -> Any | None:
    cache_key = f"fastembed:{model_name}"
    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]
        try:
            from fastembed import TextEmbedding
        except ImportError:
            return None
        try:
            model = TextEmbedding(model_name=model_name, local_files_only=True)
        except Exception:
            try:
                model = TextEmbedding(model_name=model_name)
            except Exception as error:
                logger.warning("Could not load fastembed model '%s': %s", model_name, type(error).__name__)
                return None
        _MODEL_CACHE[cache_key] = model
        return model


def _get_sentence_transformer(model_name: str) -> Any | None:
    cache_key = f"st:{model_name}"
    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            return None
        try:
            model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            try:
                model = SentenceTransformer(model_name)
            except Exception as error:
                logger.warning("Could not load local neural embedding model '%s': %s", model_name, type(error).__name__)
                return None
        _MODEL_CACHE[cache_key] = model
        return model


def neural_local_embed_text(
    text: str,
    dimensions: int = EMBEDDING_DIMENSIONS,
    model_name: str | None = None,
) -> list[float]:
    """Generate a dense local neural embedding via fastembed or SentenceTransformer, padded to schema dimensions."""
    global _FALLBACK_WARNED
    cleaned = text.strip()
    if not cleaned:
        return [0.0] * dimensions
    resolved_model = model_name or LOCAL_EMBEDDING_MODEL
    fast_model = _get_fastembed_model(resolved_model)
    if fast_model is not None:
        vec = next(iter(fast_model.embed([cleaned])))
        values = [float(v) for v in vec.tolist()]
        return _fit_dimensions(values, dimensions)
    st_model = _get_sentence_transformer(resolved_model)
    if st_model is not None:
        encoded = st_model.encode(cleaned, normalize_embeddings=True, show_progress_bar=False)
        values = [float(v) for v in encoded.tolist()]
        return _fit_dimensions(values, dimensions)
    if not _FALLBACK_WARNED:
        logger.warning("Neither fastembed nor sentence-transformers is installed; falling back to local n-gram embeddings.")
        _FALLBACK_WARNED = True
    return local_embed_text(cleaned, dimensions)


def local_embed_text(text: str, dimensions: int = EMBEDDING_DIMENSIONS) -> list[float]:
    """Generate a deterministic, L2-normalized multi-scale n-gram projection vector."""
    cleaned = text.strip().lower()
    if not cleaned:
        return [0.0] * dimensions

    tokens = re.findall(r"\w+", cleaned)
    features: list[tuple[str, float]] = []
    for token in tokens:
        features.append((f"w:{token}", 2.0))
        if len(token) >= 3:
            for idx in range(len(token) - 2):
                features.append((f"c3:{token[idx : idx + 3]}", 0.75))
        if len(token) >= 4:
            for idx in range(len(token) - 3):
                features.append((f"c4:{token[idx : idx + 4]}", 0.9))
    for idx in range(len(tokens) - 1):
        features.append((f"b:{tokens[idx]}_{tokens[idx + 1]}", 1.6))

    if not features:
        features.append((f"raw:{cleaned[:120]}", 1.0))

    vector = [0.0] * dimensions
    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=16).digest()
        h1, h2, sign_bits = struct.unpack("<IIQ", digest)
        idx1 = h1 % dimensions
        idx2 = h2 % dimensions
        vector[idx1] += weight if (sign_bits & 1) else -weight
        vector[idx2] += (weight * 0.5) if (sign_bits & 2) else -(weight * 0.5)

    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity between two equal-length embedding vectors."""
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return dot / (norm_left * norm_right)


def _huggingface_embed_text(text: str) -> list[float] | None:
    if not HUGGINGFACE_API_KEY:
        return None
    url = f"https://router.huggingface.co/hf-inference/models/{HUGGINGFACE_EMBEDDING_MODEL}/pipeline/feature-extraction"
    with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
        response = post_with_retries(
            client,
            url,
            headers={"Authorization": f"Bearer {HUGGINGFACE_API_KEY}"},
            json={"inputs": text, "options": {"wait_for_model": True}},
        )
        if not response.is_success:
            raise provider_error(response)
        raw = response.json()
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            raw = raw[0]
        if not isinstance(raw, list) or not all(isinstance(v, (int, float)) for v in raw):
            raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The embedding provider returned an invalid vector.")
        if len(raw) != EMBEDDING_DIMENSIONS:
            raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "Embedding dimensions did not match the configured database schema.")
        return [float(v) for v in raw]


def embed_text(text: str) -> list[float] | None:
    provider = active_embedding_provider()
    if provider == "local":
        return local_embed_text(text, EMBEDDING_DIMENSIONS)
    if provider in _LOCAL_NEURAL_PROVIDERS:
        return neural_local_embed_text(text, EMBEDDING_DIMENSIONS)
    if provider in {"huggingface", "qwen3"}:
        return _huggingface_embed_text(text)
    if provider == "openai":
        if not OPENAI_API_KEY:
            return None
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)) as client:
            response = post_with_retries(
                client,
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                json={"model": OPENAI_EMBEDDING_MODEL, "input": text},
            )
            if not response.is_success:
                raise provider_error(response)
            response_data = json_response(response)
            try:
                data = response_data["data"][0]["embedding"]
            except (KeyError, IndexError, TypeError) as error:
                raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The provider response did not contain an embedding.") from error
            if not isinstance(data, list) or not all(isinstance(value, (int, float)) for value in data):
                raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The provider returned an invalid embedding.")
            if len(data) != EMBEDDING_DIMENSIONS:
                raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "Embedding dimensions did not match the configured database schema.")
            return data
    return None
