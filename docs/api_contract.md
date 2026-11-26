# API Contract

The client talks to exactly one inference endpoint, implemented by vLLM's
OpenAI-compatible server. No gateway is added.

```text
POST /v1/embeddings      text and (image + OCR) joint embeddings
GET  /v1/models          served model discovery
GET  /health             liveness (outside the /v1 prefix)
```

## Text query

```json
{
  "model": "Qwen/Qwen3-VL-Embedding-2B",
  "input": "Find the Jenkins GPU initialization error",
  "encoding_format": "float"
}
```

## Snapshot (image + OCR, joint)

```json
{
  "model": "Qwen/Qwen3-VL-Embedding-2B",
  "messages": [
    {"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
      {"type": "text", "text": "ERROR: GPU initialization error 0x1F"}
    ]}
  ],
  "encoding_format": "float"
}
```

`messages` is a vLLM extension, not part of the standard OpenAI embeddings API. It
must be verified with `server/smoke_test.py` on the exact installed vLLM version.

## Response and validation

```json
{"object": "list", "data": [{"object": "embedding", "index": 0,
 "embedding": [0.12, -0.24, 0.36]}], "model": "Qwen/Qwen3-VL-Embedding-2B"}
```

The client rejects a response when: the body is not JSON, `data` is empty, the
vector is empty, any element is NaN/Inf, the norm is zero, or the dimension differs
from the index dimension. Vectors are stored as FP32, L2-normalized client-side.

The dimension is never hard-coded: it is discovered from the first successful
embedding (`EmbeddingClient.probe_dimension()`), and text/joint calls must agree.

## Fingerprint

```text
model_id / model_revision / dimension / normalization /
query_template_version / document_template_version / preprocessing_version
```

The SHA-256 of this record names the LanceDB table. Different fingerprints never
share an index even with equal dimensions; changing the model requires a new index
and re-embedding (`recall index rebuild`).

## Errors and retries

| Condition | Client behaviour |
| --- | --- |
| connection error, timeout, 408/409/425/500/502/503/504 | retryable; task returns to `PENDING` with exponential backoff + jitter |
| 429 | retryable, honours `Retry-After` when present |
| 400/401/403/404/422 | fatal; snapshot marked `EMBEDDING_FAILED`, no blind retry |
| non-JSON body / malformed vector | fatal validation error |
| dimension mismatch | fatal; requires `index rebuild` |

Defaults: timeout 60 s, concurrency 2, max retries 5, lease 120 s. Interactive
searches use a separate semaphore so background indexing cannot starve them.

## Client abstraction

```python
class EmbeddingClient:
    async def embed_text(self, text: str) -> list[float]: ...
    async def embed_snapshot(self, image: bytes, ocr_text: str) -> list[float]: ...
    async def health_check(self) -> bool: ...
```

Both public methods hit the same server endpoint; the distinction exists only
inside the client. `httpx.AsyncClient` is used with a configurable timeout and an
optional `RECALL_EMBEDDING_API_KEY` bearer token (never stored in YAML or logs).
