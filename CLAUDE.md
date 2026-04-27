# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repo provides ONNX export and inference tooling for **Fun-ASR-MLT-Nano-2512**, an 800M-parameter end-to-end multilingual speech recognition model (31 languages) from Tongyi Lab. The model architecture combines a SenseVoiceEncoderSmall audio encoder + Qwen3-0.6B LLM + audio adaptor.

The working tree has three top-level directories:
- `exporter/` — all Python inference and export scripts
- `hf_models/Fun-ASR-MLT-Nano-2512/` — local copy of the HuggingFace model (config, Qwen3 tokenizer)
- `models/` — output directory for exported ONNX files (populated by `scripts/run.sh`)

## Setup

```bash
pip install -r exporter/requirements.txt
```

Key dependencies: `onnxruntime`, `onnxruntime-gpu`, `torch`, `transformers`, `kaldi_native_fbank`, `soundfile`, `librosa`, `funasr`.

### Download pre-built ONNX models (recommended)

```bash
cd exporter
modelscope download --model zengshuishui/FunASR-nano-onnx --local_dir models
```

### Re-export from model.pt

Edit `exporter/scripts/run.sh` to set `fun_asr_path`, then:

```bash
cd exporter/scripts
bash run.sh
```

This exports encoder_adaptor, embedding, and LLM ONNX files to `exporter/models/`, then runs `fix_all_models.sh` to patch opset compatibility.

## Common Commands

### Single-file inference (CPU INT8 or GPU FP32)

```bash
cd exporter
# INT8 on CPU
python inference.py \
  --encoder-adaptor-model models/encoder_adaptor.int8.onnx \
  --embedding-model models/embedding.int8.onnx \
  --llm-model models/llm_int8/llm.int8.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/zh.wav \
  --prompt "语音转写：" \
  --encoder-device cpu --llm-device cpu --embedding-device cpu

# FP32 on GPU
python inference.py \
  --encoder-adaptor-model models/encoder_adaptor.onnx \
  --embedding-model models/embedding.onnx \
  --llm-model models/llm_fp32/llm.fp32.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/zh.wav \
  --encoder-device cuda --llm-device cuda --embedding-device cuda
```

### Batch inference

```bash
python batch_inference.py \
  --encoder-adaptor-model models/encoder_adaptor.onnx \
  --embedding-model models/embedding.onnx \
  --llm-model models/llm_fp32/llm.fp32.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/zh.wav examples/en.wav examples/ja.wav \
  --temperature 0.0 --llm-device cuda
```

### Decode demo (runs several modes end-to-end)

```bash
cd exporter
bash decode.sh
```

### Streaming WebSocket server

```bash
cd exporter/streaming_fun_asr
python realtime_ws_server.py
# Then open http://localhost:8000 in a browser
```

### VAD-segmented inference (long audio)

```bash
cd exporter
python vad_inference.py \
  --encoder-adaptor-model models/encoder_adaptor.onnx \
  --embedding-model models/embedding.onnx \
  --llm-model models/llm_fp32/llm.fp32.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/song.wav \
  --vad-model models/silero_vad.onnx
```

### Hotword correction

```bash
python hotword_inference_2.py \
  --encoder-adaptor-model models/encoder_adaptor.int8.onnx \
  --embedding-model models/embedding.int8.onnx \
  --llm-model models/llm_int8/llm.int8.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/zh.wav \
  --language 中文 \
  --hotwords "开放时间,早上酒店"
```

### Tests

Hotword corrector unit tests (no models needed):

```bash
cd exporter/hotwords
python test_hotword.py
```

Streaming inference smoke tests (require models):

```bash
cd exporter/streaming_fun_asr
# CPU
python test_streaming_cpu.py --wave ../examples/zh.wav
# GPU
python test_streaming_gpu.py --wave ../examples/zh.wav
```

## Architecture

### Inference pipeline (single/batch)

1. **Audio → Fbank features**: `compute_feat()` in `utils.py` uses `kaldi_native_fbank` to produce 80-dim mel filterbank features, then applies LFR (window_size=7, window_shift=6) to get stacked 560-dim frames.
2. **EncoderAdaptorOnnxModel** (`utils.py`): Wraps `encoder_adaptor.onnx`. Reads `lfr_window_size`/`lfr_window_shift` from ONNX custom metadata. Outputs `[1, audio_len, llm_dim]`.
3. **`build_source_ids()`** (`utils.py`): Tokenizes the prompt template with `<|startofspeech|>...<|endofspeech|>` placeholders replaced by zero tokens of the correct length. Returns token ids, the index where audio embeddings should be spliced in, and the audio token count.
4. **EmbeddingOnnx**: Converts token ids → embeddings. Audio encoder output is then written directly into the text embedding array at `fbank_beg_idx`.
5. **UnifiedKvDeltaLLMOnnx** (`inference.py`) / **UnifiedKvDeltaLLMOnnxIOB** (`utils.py`): The LLM ONNX model uses a "KV-delta" design — on each forward pass it returns both logits and the KV deltas for that sequence position, which are then written back into pre-allocated KV cache tensors. This avoids storing growing KV states inside the ONNX graph.
   - CPU path: `run_cpu()` uses `sess.run()` with numpy arrays.
   - CUDA path: `run_cuda_iobinding()` / `run_iobinding()` binds all inputs/outputs directly from GPU memory via `io_binding`, avoiding CPU↔GPU copies.
6. **Autoregressive decode**: greedy (`temperature=0`) or sampling, stopping on `<|im_end|>` or EOS.

### Key files

| File | Purpose |
|------|---------|
| `exporter/inference.py` | Single-audio inference; contains `EmbeddingOnnx` and `UnifiedKvDeltaLLMOnnx` classes |
| `exporter/batch_inference.py` | Batched inference variant |
| `exporter/utils.py` | Shared utilities: audio loading, fbank, tokenizer setup, `EncoderAdaptorOnnxModel`, `EmbeddingOnnxIOB`, `UnifiedKvDeltaLLMOnnxIOB`, io_binding helpers |
| `exporter/vad_inference.py` | VAD-gated inference for long audio using Silero VAD |
| `exporter/voice_activity_detector.py` | `SileroVAD` wrapper |
| `exporter/hotword_inference.py` | Hotword biasing (v1, post-decode rectification) |
| `exporter/hotword_inference_2.py` | Hotword biasing (v2, prompt-based) |
| `exporter/hotwords/hotword_corrector.py` | Text-based hotword substitution |
| `exporter/streaming_fun_asr/streaming_fun_asr_llm.py` | `StreamingFunASRLLM` + `StreamingConfig`; self-contained streaming engine (does not share classes with `utils.py`) |
| `exporter/streaming_fun_asr/realtime_ws_server.py` | FastAPI WebSocket server wrapping the streaming core |
| `exporter/scripts/export_*.py` | Export scripts for each ONNX component |
| `exporter/scripts/fix_onnx_models.py` | Patches exported ONNX to opset 17 compatibility |

### ONNX model variants

| File pattern | Precision | Device |
|---|---|---|
| `encoder_adaptor.onnx` / `encoder_adaptor.int8.onnx` | FP32 / INT8 | GPU / CPU |
| `embedding.onnx` / `embedding.int8.onnx` | FP32 / INT8 | GPU / CPU |
| `llm_fp32/llm.fp32.onnx` | FP32 | GPU (CUDA iobinding) |
| `llm_int8/llm.int8.onnx` | INT8 dynamic quant | CPU (forced) |
| `llm_int8_compat/` | INT8 U8U8 compat | CPU, AVX2-safe |

INT8 LLM is **always forced to CPU** by `select_device()` when `"int8"` appears in the model path.

### Streaming inference notes

`StreamingFunASRLLM` (in `streaming_fun_asr/`) is a **separate, self-contained implementation** — it does not share model classes with `utils.py`/`inference.py`. Key `StreamingConfig` parameters:

- `audio_window_ms` — sliding audio context window (default 6000 ms)
- `warmup_ms` — silence before emitting results (default 1200 ms)
- `max_new_tokens_per_chunk` — tokens decoded per audio chunk (default 24)
- `stable_drop_last_token` — drops the last unstable token on partial outputs
- `pending_chars` / `min_commit_chars` — controls when partial results are committed

The streaming prompt differs from batch: use `"流式语音转写："` instead of `"语音转写："`.

### Prompt language codes

Pass to `--prompt` or `--language`:
- Chinese: `"语音转写："` (default)
- English, Japanese, Korean, Cantonese, Vietnamese, Indonesian, Thai, Malay, Filipino, Arabic, Hindi, and 20 EU languages (Bulgarian, Croatian, Czech, Danish, Dutch, Estonian, Finnish, Greek, Hungarian, Irish, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Slovak, Slovenian, Swedish)
