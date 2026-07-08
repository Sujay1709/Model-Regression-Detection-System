"""Embedding-similarity primitive for summary scoring (Gemini backend).

Uses gemini-embedding-001 (free tier). Passing a list embeds the whole batch
in one request. Everything downstream is plain arithmetic on top of
`summary_similarity`.
"""

from __future__ import annotations

import os

import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

EMBED_MODEL = "gemini-embedding-001"   # free tier, text embeddings


def embed(texts: list[str], client=None) -> np.ndarray:
    """Embed a list of strings in ONE batched request. Order is preserved."""
    if client is None:
        from google import genai
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    result = client.models.embed_content(model=EMBED_MODEL, contents=texts)
    return np.array([e.values for e in result.embeddings])


def cosine_paired(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between two aligned matrices -> (N,) array."""
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.sum(a * b, axis=1)


def summary_similarity(generated: list[str], ideal: list[str], client=None) -> np.ndarray:
    """Cosine similarity between each generated summary and its ideal."""
    assert len(generated) == len(ideal), "must be aligned pairs"
    if client is None:
        from google import genai
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
    return cosine_paired(embed(generated, client), embed(ideal, client))
