# Embedding Server (vLLM ROCm)

One multimodal embedding model, one endpoint: `POST /v1/embeddings`. The server
is stateless: it never stores screenshots, OCR text, queries or vectors.

## What is verified in this repository

| Item | Status |
| --- | --- |
| ROCm device presence (`/dev/kfd`, `/dev/dri`, gfx arch) | **PASS** — gfx1151, ROCm 7.2.1 |
| vLLM ROCm installed / model loaded | **PASS** — local image `vllm-triton-base:20261019`, 2B model 4.27 GiB |
| Real text / image / joint embedding | **PASS** — 2048-d, normalized, smoke test PASS |
| Official `vllm/vllm-openai-rocm` tags referenced below | verified to exist on Docker Hub, not pulled here (the local image was used instead) |

The client protocol itself is verified against a *mock* OpenAI-compatible server
(`scripts/mock_embedding_server.py`) in unit/integration/e2e tests. A PASS against
the mock only proves the HTTP contract, not model quality or GPU performance.

## Hardware / software verification first

```bash
bash server/check_rocm.sh          # read-only; prints kernel, GPU, ROCm, vLLM
```

Expected minimum:

- AMD GPU with a GFX architecture supported by the installed vLLM ROCm build.
  **Do not assume every AMD GPU works.** gfx1151 (Strix Halo) support in vLLM is
  recent and must be verified for the exact version you install.
- `/dev/kfd` and `/dev/dri/renderD*` accessible by the service user
  (`video`/`render` groups, or a udev rule).
- Enough VRAM (or GTT on APUs) for the model in `float16`.
- Do **not** set `HSA_OVERRIDE_GFX_VERSION` to bypass compatibility checks.

## Verified local deployment (this host)

The validated deployment does **not** pull the official image; it uses the locally
built ROCm vLLM/Triton image and ModelScope weights stored on
`/mnt/ai_toolpartition`:

```text
image     vllm-triton-base:20261019
          vLLM 0.32.1rc1.dev24+ge719b41e2, torch 2.12.0+rocm10.0.0 (HIP 7.15)
          PYTORCH_ROCM_ARCH includes gfx1151
model     Qwen/Qwen3-VL-Embedding-2B (4.26 GB, ModelScope), 2048-d
weights   /mnt/ai_toolpartition/recall-embedding/models/qwen3-vl-embedding-2b
cache     /mnt/ai_toolpartition/recall-embedding/hf
logs      /mnt/ai_toolpartition/recall-embedding/logs
endpoint  http://127.0.0.1:8000/v1  (loopback only)
```

Start / stop:

```bash
/mnt/ai_toolpartition/recall-embedding/run.sh 2b     # or: docker compose -f server/compose.local.yaml up -d
/mnt/ai_toolpartition/recall-embedding/run.sh 8b     # larger alternative (4096-d), weights already on host
/mnt/ai_toolpartition/recall-embedding/run.sh stop
docker logs -f recall-embedding
```

The container uses `--restart unless-stopped`, `--device /dev/kfd
--device /dev/dri`, `--security-opt seccomp=unconfined`, `--ipc host`,
`--runner pooling --dtype bfloat16 --max-model-len 8192
--gpu-memory-utilization 0.35`.

Verified `server/smoke_test.py` result:

```text
[PASS] text-embedding        dimension=2048 norm=1.0000
[PASS] image-embedding       dimension=2048 norm=1.0000
[PASS] image+ocr-embedding   dimension=2048 norm=1.0000
[PASS] dimension-consistency text=2048, joint=2048
[PASS] cross-modal-retrieval match=0.3763 > other=-0.0254
```

Model revision for the fingerprint is recorded as the weights SHA-256 prefix
`modelscope-c73fa9caeddeb3ff` (ModelScope does not expose a git revision here).
On this APU `amd-smi` reports VRAM only; utilization/power are unavailable and are
recorded as null in benchmarks.

## Native launch

```bash
# 1. install a ROCm-compatible vLLM following the official docs for your ROCm
#    version (https://docs.vllm.ai/), then:
bash server/check_rocm.sh
python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"

# 2. launch (single model, pooling runner, localhost only)
RECALL_EMBEDDING_PORT=8000 bash server/launch.sh

# 3. real smoke test (text, image, image+OCR, cross-modal ranking)
uv run python server/smoke_test.py --base-url http://127.0.0.1:8000/v1 \
    --report /tmp/recall-smoke.json
```

`launch.sh` uses:

```bash
vllm serve Qwen/Qwen3-VL-Embedding-2B \
    --runner pooling --dtype float16 \
    --host 127.0.0.1 --port 8000 \
    --gpu-memory-utilization 0.85 --max-model-len 8192
```

Verify the flags against the installed vLLM version (`vllm serve --help`); the
`--runner pooling` flag and multimodal `messages` embeddings extension must both
exist. If the model's official card requires an instruction/query template, apply
it in the client (`recall/models/embedding.py` template versions) while keeping
the same `/v1/embeddings` endpoint.

## Container launch

`server/compose.yaml` defaults to `vllm/vllm-openai-rocm:v0.33.0-rocm72`
(a tag that exists on Docker Hub and matches ROCm 7.2). Verify and pin the tag that
matches your host before production use:

```bash
docker manifest inspect vllm/vllm-openai-rocm:v0.33.0-rocm72 | head
docker compose -f server/compose.yaml up -d
docker compose -f server/compose.yaml logs -f embedding
```

The compose file passes `/dev/kfd` and `/dev/dri`, adds the `video` group, avoids
`privileged`, binds to `127.0.0.1`, sets a GPU memory fraction, caps the model
length and health-checks `/health`. Model weights are cached in a named volume.

> Image entrypoints change between releases. If the container exits immediately,
> check `docker compose logs` and compare `--help` output with the tags above.

## API

```bash
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-VL-Embedding-2B","input":"GPU initialization error","encoding_format":"float"}'
```

Multimodal (image + OCR text, same endpoint):

```bash
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-VL-Embedding-2B",
    "messages": [{"role":"user","content":[
      {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,<...>"}},
      {"type":"text","text":"ERROR: GPU initialization error 0x1F"}
    ]}],
    "encoding_format": "float"
  }'
```

## Security

- Bind to `127.0.0.1` (default). For remote access put it behind TLS + auth; the
  client supports `verify_tls` and `RECALL_EMBEDDING_API_KEY`.
- Never expose the port to the public internet; never commit API keys.
- The server must not log request bodies. Prompt/response logging is off in vLLM
  by default; do not enable it.
- No screenshot or OCR data may be persisted server-side.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `HIP error: no ROCm-capable device` | `server/check_rocm.sh`, group membership, `rocm-smi` |
| model does not fit | lower `--gpu-memory-utilization`, `--max-model-len`, image pixels in the client |
| 400 on `messages` | vLLM version lacks multimodal embeddings; upgrade and verify `/v1/models` |
| slow first request | cold start / model load; warm up before benchmarking |
