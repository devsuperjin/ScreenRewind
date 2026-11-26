"""Reproducible, honest benchmarks for Recall.

Every benchmark writes a JSON document next to its raw samples. Benchmarks that
need an external service (the multimodal embedding server) report ``NOT_RUN``
instead of inventing numbers when that service is unavailable.
"""

__all__ = [
    "embedding_latency",
    "vector_search",
    "retrieval_accuracy",
    "system_resources",
]
