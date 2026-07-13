# DeepSeek V4 Flash DSpark on 2x DGX Spark — ~60 tok/s @ up to 900K context

> Self-contained 2-node DGX Spark recipe serving `DeepSeek-V4-Flash-DSpark` with vLLM TP=2 and DSpark speculative decoding — ~62 tok/s single stream at up to a ~900K-token context window.

## TL;DR

- Serves `deepseek-ai/DeepSeek-V4-Flash-DSpark` across 2x DGX Spark (one GPU per node, TP=2) with DSpark speculative decoding.
- ~62.48 tok/s mean single-stream decode (66.78 / 62.36 / 58.30 across three runs), draft acceptance `0.673`, accepted/draft `3.36`.
- Single stream (`max_num_seqs=1`) lets one request claim the entire KV pool — about **962,770 tokens** at fp8 KV — so `--max-model-len` scales to `900000` for a ~900K-token window.
- For anyone reproducing a fast, long-context DeepSeek V4 Flash serve on two GB10 nodes. This repo vendors the exact runtime overlay files used for the validated run, so the image rebuilds without depending on an uncommitted local patch.

It follows Rafael Caricio's DSpark vLLM integration and the worker-first launch pattern published by MiaAI-Lab for two DGX Spark nodes.

## Hardware

- 2x DGX Spark (GB10), one GPU per node.
- vLLM TP=2, `--distributed-executor-backend mp`, `--nnodes 2`.
- fp8 KV cache at `gpu_memory_utilization=0.80` → ~962,770-token KV pool.
- RoCE / InfiniBand fabric between nodes (`NCCL_IB_HCA`, `NCCL_SOCKET_IFNAME`, `NCCL_IB_GID_INDEX`).

## Quick start

Run from the head node.

```bash
cp .env.dspark.example .env.dspark
# edit node-specific values: WORKER_HOST, MASTER_ADDR, NCCL_IB_HCA, NCCL_SOCKET_IFNAME, NCCL_IB_GID_INDEX, HF_CACHE

./build-dspark-vllm-runtime.sh       # build overlay image on head + worker
./prepare-dspark-model-cache.sh      # download/verify model cache
./start-deepseek-v4-flash-dspark.sh  # worker-first launch + sanity check
```

The API serves at `http://127.0.0.1:8888/v1`.

By default the service binds to `127.0.0.1`. Set `VLLM_HOST=0.0.0.0` only when you intentionally want to expose the API beyond the head node.

## Setup (detailed)

### Weights

Model: `deepseek-ai/DeepSeek-V4-Flash-DSpark`, served as `deepseek-v4-flash-dspark`. `prepare-dspark-model-cache.sh` snapshot-downloads it into `HF_CACHE` (default `$HOME/.cache/huggingface`), verifies every safetensor shard against `model.safetensors.index.json`, then repeats the download/verify on the worker node.

### Image / build

`build-dspark-vllm-runtime.sh` builds `vllm-dspark-runtime:clean` from `recipe/Dockerfile.dspark-runtime-overlay` — a thin overlay on `ghcr.io/bjk110/vllm-spark:unholy-fusion-prod-ready` that copies the vendored `recipe/overlay/` files into the image. The build first runs `scripts/verify-overlay-sources.sh` to confirm every `COPY` source referenced by the Dockerfile exists in `recipe/overlay/`, then builds on the head node and rsyncs + builds on the worker.

### Launch

`start-deepseek-v4-flash-dspark.sh` syncs the compose file and `.env.dspark` to the worker, starts the worker service first (`NODE_RANK=1 HEADLESS=1`), then the head (`NODE_RANK=0`) via `docker-compose.dspark.yml`. Worker-first startup avoids a race during multi-node `mp` initialization.

### Verify

The launch script polls `http://127.0.0.1:8888/v1/models`, prints head + worker `docker compose ps`, then sends a minimal OpenAI-compatible chat request to confirm the serve is live.

## Benchmarks

Validated on 2x DGX Spark, one GPU per node, TP=2, single stream:

| run | server tok/s | acceptance | accepted/draft |
| --- | ---: | ---: | ---: |
| 1 | 66.78 | 0.727 | 3.64 |
| 2 | 62.36 | 0.675 | 3.37 |
| 3 | 58.30 | 0.616 | 3.08 |

Mean: `62.48 tok/s`, acceptance `0.673`, accepted/draft `3.36` (cycle time mean `69.839 ms`).

Benchmark settings: `code_completion`, `PROMPT_TOKENS=512`, `MAX_TOKENS=256`, `temperature=0.0`, `thinking=false`, `max_model_len=262144`, `max_num_seqs=1`, `MTP_NUM_TOKENS=5`. Raw benchmark JSON and stdout are in `benchmarks/`.

The decode numbers were measured at a 512-token prompt; the benchmark is single stream, not aggregate throughput, and the `262144` here is the server context window, not the prompt length.

Reproduce with Rafael's single-stream benchmark harness against port `8888`:

```bash
BASE_URL=http://127.0.0.1:8888 \
MODEL_DIR=/path/to/DeepSeek-V4-Flash-DSpark \
SCENARIO=code_completion \
THINKING=false \
PROMPT_TOKENS=512 \
MAX_TOKENS=256 \
WARMUP_REQUESTS=1 \
STABLE_PROMPT=1 \
bash scripts/run_dspark_benchmark_repeats.sh mia_raf_pr1_code_completion 3
```

If `uv` is not installed on the host, run the benchmark script from a Python environment with `transformers`, `sentencepiece`, and `protobuf`, or run it inside the runtime image with host networking.

## Configuration

Tunable knobs live in `.env.dspark`. Core vLLM flags:

- `--tensor-parallel-size 2`
- `--distributed-executor-backend mp`
- `--nnodes 2`
- `--kv-cache-dtype fp8`
- `--block-size 256`
- `--max-model-len 262144`
- `--max-num-seqs 1`
- `--max-num-batched-tokens 8192`
- `--gpu-memory-utilization 0.80`
- `--speculative-config '{"method":"dspark","num_speculative_tokens":5}'`

Key DSpark / B12X env:

- `VLLM_USE_B12X_MOE=1`
- `VLLM_USE_B12X_WO_PROJECTION=1`
- `VLLM_DSPARK_CONFIDENCE_SCHEDULER=off`
- `VLLM_DSPARK_LOCAL_ARGMAX=1`
- `VLLM_DSPARK_REPLICATE_MARKOV_W1=1`
- `VLLM_DSPARK_FUSED_MARKOV_ARGMAX=0`
- `VLLM_DSPARK_REFERENCE_KV_QUANT_DEQUANT=0`
- `VLLM_DSV4_B12X_COMPRESSED_MLA=0`
- `VLLM_DSV4_DSPARK_DEFER_TARGET_CAPTURE=0`
- `B12X_W4A16_TC_DECODE=0`

### Context: up to ~900K, single stream

DSpark speculative decoding runs single stream (`max_num_seqs=1`), so one request can claim the entire KV pool — about **962,770 tokens** at fp8 KV with `gpu_memory_utilization=0.80`. That turns the single-stream constraint into an advantage: raise `--max-model-len` from `262144` to **`900000`** and serve a ~900K-token context window on 2x GB10 — near the dense V4 Flash 1M, with DSpark's speed on top.

Set `MAX_MODEL_LEN=900000` in `.env.dspark` (keep `max_num_seqs=1`); this recipe defaults to 900K context. The decode table above was measured at a 512-token prompt; very long contexts make attention heavier, but the window is fully usable.

## Troubleshooting

- **Concurrency stays single-stream.** DSpark's draft path 500s under `max_num_seqs>1` in this build, so requests serialize — keep `max_num_seqs=1`. The win here is depth (context), not width (concurrency).
- **Multi-node init race.** Start the worker before the head; worker-first startup avoids a race during multi-node `mp` initialization (the launch script does this for you).
- **No `uv` on the host.** Run the benchmark from a Python environment with `transformers`, `sentencepiece`, and `protobuf`, or inside the runtime image with host networking.

## Repo layout

| path | purpose |
| --- | --- |
| `recipe/overlay/` | vLLM overlay files copied into the runtime image |
| `recipe/Dockerfile.dspark-runtime-overlay` | thin overlay image build |
| `docker-compose.dspark.yml` | DSpark vLLM compose service |
| `.env.dspark.example` | sanitized cluster configuration template |
| `build-dspark-vllm-runtime.sh` | build image on head and worker |
| `prepare-dspark-model-cache.sh` | download/verify model cache |
| `start-deepseek-v4-flash-dspark.sh` | worker-first launch and sanity check |
| `stop-deepseek-v4-flash-dspark.sh` | stop head and worker services |

## Credits & links

This recipe stands on prior public work:

- Rafael Caricio's DSpark vLLM integration: [rafaelcaricio/vllm#1](https://github.com/rafaelcaricio/vllm/pull/1)
- Rafael Caricio's DSpark deployment/runbook PR: [rafaelcaricio/spark_vllm_docker#1](https://github.com/rafaelcaricio/spark_vllm_docker/pull/1)
- MiaAI-Lab's two-node DGX Spark packaging and worker-first launch runbook: [MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark)

Our contribution is a self-contained, reproducible 2x DGX Spark recipe with the exact overlay files, sanitized launch config, and benchmark artifacts from our validated run.

License: MIT (see [`LICENSE`](LICENSE)).
