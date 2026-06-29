# DeepSeek V4 Flash DSpark on 2x DGX Spark — ~60 tok/s @ up to 900K context

Self-contained 2-node DGX Spark recipe for serving `DeepSeek-V4-Flash-DSpark` with vLLM TP=2 and DSpark speculative decoding.

This repo vendors the runtime overlay files used for the validated run, so the image can be rebuilt without depending on an uncommitted local patch. It follows Rafael Caricio's DSpark vLLM integration and the worker-first launch pattern published by MiaAI-Lab for two DGX Spark nodes.

## Credits

This recipe stands on prior public work:

- Rafael Caricio's DSpark vLLM integration: [rafaelcaricio/vllm#1](https://github.com/rafaelcaricio/vllm/pull/1)
- Rafael Caricio's DSpark deployment/runbook PR: [rafaelcaricio/spark_vllm_docker#1](https://github.com/rafaelcaricio/spark_vllm_docker/pull/1)
- MiaAI-Lab's two-node DGX Spark packaging and worker-first launch runbook: [MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark](https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark)

Our contribution here is a self-contained, reproducible 2x DGX Spark recipe with the exact overlay files, sanitized launch config, and benchmark artifacts from our validated run.

## Result

Validated on 2x DGX Spark, one GPU per node, TP=2, single stream:

| run | server tok/s | acceptance | accepted/draft |
| --- | ---: | ---: | ---: |
| 1 | 66.78 | 0.727 | 3.64 |
| 2 | 62.36 | 0.675 | 3.37 |
| 3 | 58.30 | 0.616 | 3.08 |

Mean: `62.48 tok/s`, acceptance `0.673`, accepted/draft `3.36`.

Benchmark settings: `code_completion`, `PROMPT_TOKENS=512`, `MAX_TOKENS=256`, `temperature=0.0`, `thinking=false`, `max_model_len=262144`, `max_num_seqs=1`, `MTP_NUM_TOKENS=5`.

Raw benchmark JSON and stdout are in `benchmarks/`.

## Context: up to ~900K, single stream

DSpark speculative decoding runs **single stream** (`max_num_seqs=1`), so one request can claim the entire KV pool — about **962,770 tokens** at `fp8` KV with `gpu_memory_utilization=0.80`. That turns the single-stream constraint into an advantage: raise `--max-model-len` from `262144` to **`900000`** and serve a **~900K-token context window** on 2x GB10 — near the dense V4 Flash 1M, with DSpark's speed on top.

The decode table above was measured at a 512-token prompt; very long contexts make attention heavier, but the window is fully usable.

Set `MAX_MODEL_LEN=900000` in `.env.dspark` (keep `max_num_seqs=1`). This recipe now defaults to 900K context.

> Note: concurrency stays single-stream — DSpark's draft path 500s under `max_num_seqs>1` in this build, so requests serialize. The win here is depth (context), not width (concurrency).

## Files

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

## Quick Start

Run from the head node.

```bash
cp .env.dspark.example .env.dspark
```

Edit:

- `WORKER_HOST`
- `MASTER_ADDR`
- `NCCL_IB_HCA`
- `NCCL_SOCKET_IFNAME`
- `NCCL_IB_GID_INDEX`
- `HF_CACHE`

Build:

```bash
./build-dspark-vllm-runtime.sh
```

The build script first verifies that every `COPY` source referenced by
`recipe/Dockerfile.dspark-runtime-overlay` exists in `recipe/overlay/`.

Prepare model cache:

```bash
./prepare-dspark-model-cache.sh
```

Start:

```bash
./start-deepseek-v4-flash-dspark.sh
```

The API serves at:

```text
http://127.0.0.1:8888/v1
```

By default the service binds to `127.0.0.1`. Set `VLLM_HOST=0.0.0.0` only
when you intentionally want to expose the API beyond the head node.

## Runtime Profile

Core vLLM flags:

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

Key DSpark/B12X env:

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

## Benchmark

The measured run used Rafael's single-stream benchmark harness against port `8888`:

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

## Notes

- The 262k value is the server context window, not the benchmark prompt length.
- The benchmark is single stream, not aggregate throughput.
- Worker-first startup avoids a race during multi-node `mp` initialization.
