"""
High-level FunASRMLT inference wrapper.
Internally imports from exporter/ using sys.path manipulation so the
existing scripts don't need to be restructured.
"""

import os
import sys
from typing import List, Optional

import numpy as np

# Make the exporter directory importable as a flat namespace, exactly the
# same way the original scripts expect it (they do `from utils import ...`).
_EXPORTER_DIR = os.path.join(os.path.dirname(__file__), "..", "exporter")
_EXPORTER_DIR = os.path.normpath(_EXPORTER_DIR)
if _EXPORTER_DIR not in sys.path:
    sys.path.insert(0, _EXPORTER_DIR)

from utils import (  # noqa: E402  (after sys.path patch)
    EncoderAdaptorOnnxModel,
    build_source_ids,
    compute_feat,
    load_and_resample_audio,
    pick_last_logits_np,
    sample_token,
    select_device,
    setup_tokenizer,
)
from inference import EmbeddingOnnx, UnifiedKvDeltaLLMOnnx  # noqa: E402


class FunASRMLT:
    """Single-audio ASR inference using ONNX models.

    Parameters
    ----------
    encoder_adaptor_model:
        Path to ``encoder_adaptor.onnx`` or ``encoder_adaptor.int8.onnx``.
    embedding_model:
        Path to ``embedding.onnx`` or ``embedding.int8.onnx``.
    llm_model:
        Path to ``llm_fp32/llm.fp32.onnx`` or ``llm_int8/llm.int8.onnx``.
    llm_tokenizer:
        Path to the Qwen3 tokenizer directory (``models/Qwen3-0.6B``).
    encoder_device, embedding_device, llm_device:
        ``"cpu"``, ``"cuda"``, or ``"auto"`` (default).
    """

    def __init__(
        self,
        encoder_adaptor_model: str,
        embedding_model: str,
        llm_model: str,
        llm_tokenizer: str,
        encoder_device: str = "auto",
        embedding_device: str = "auto",
        llm_device: str = "auto",
    ):
        enc_dev = select_device(encoder_device)
        emb_dev = select_device(embedding_device)
        llm_dev = select_device(llm_device, model_path=llm_model)

        self.encoder = EncoderAdaptorOnnxModel(encoder_adaptor_model, device=enc_dev)
        self.embedding = EmbeddingOnnx(embedding_model, device=emb_dev)
        self.llm = UnifiedKvDeltaLLMOnnx(llm_model, device=llm_dev)
        self.tokenizer, self.eos_id, self.im_end_id = setup_tokenizer(llm_tokenizer)
        self._llm_dev = llm_dev

    def transcribe(
        self,
        wave: str,
        prompt: str = "语音转写：",
        max_new_tokens: int = 100,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        """Transcribe a single audio file and return the transcript string.

        Parameters
        ----------
        wave:
            Path to a WAV/FLAC/MP3 file (resampled to 16 kHz internally).
        prompt:
            Language/task prompt, e.g. ``"语音转写："`` (Chinese, default),
            ``"Transcribe:"`` for English, etc.
        max_new_tokens:
            Maximum number of tokens to generate.
        temperature:
            Sampling temperature; ``0.0`` = greedy (default).
        top_p:
            Nucleus sampling threshold (ignored when ``temperature==0``).
        """
        samples, sr = load_and_resample_audio(wave)

        feats = compute_feat(samples, sr, self.encoder.window_size, self.encoder.window_shift)
        feats = feats[None, ...]
        encoder_out = self.encoder(feats)
        encoder_out = np.where(np.isfinite(encoder_out), encoder_out, 0.0)

        system_prompt = "You are a helpful assistant."
        user_prompt = f"{prompt}<|startofspeech|>!!<|endofspeech|>"
        audio_token_len = int(encoder_out.shape[1])

        source_ids_1d, fbank_beg_idx, fake_token_len = build_source_ids(
            self.tokenizer, system_prompt, user_prompt, audio_token_len
        )

        text_embeds = self.embedding(source_ids_1d[None, :]).astype(np.float32)
        text_embeds = np.where(np.isfinite(text_embeds), text_embeds, 0.0)

        input_dtype = self.llm.input_dtype
        inputs_embeds = text_embeds.astype(input_dtype, copy=True)

        encoder_out = encoder_out.astype(input_dtype, copy=False)
        fake_token_len = min(fake_token_len, encoder_out.shape[1])
        encoder_out = encoder_out[:, :fake_token_len, :]
        inputs_embeds[0, fbank_beg_idx:fbank_beg_idx + fake_token_len, :] = encoder_out[0]
        inputs_embeds = np.ascontiguousarray(inputs_embeds, dtype=input_dtype)

        prompt_len = int(inputs_embeds.shape[1])
        if self.llm.max_total_len > 0 and prompt_len >= self.llm.max_total_len:
            raise RuntimeError(
                f"prompt_len={prompt_len} >= max_total_len={self.llm.max_total_len}; "
                "shorten the audio or increase max_total_len during export"
            )

        generated: List[int] = []
        caches_k, caches_v = self.llm.alloc_caches(batch=1)
        cache_position = np.arange(0, prompt_len, dtype=np.int64)
        attention_mask = np.ones((1, prompt_len), dtype=np.int64)

        outs = self.llm.run_cpu(inputs_embeds, attention_mask, cache_position, caches_k, caches_v)
        logits = outs[0]
        for i in range(self.llm.num_layers):
            caches_k[i][:, 0:prompt_len] = outs[1 + 2 * i].astype(self.llm.cache_dtype, copy=False)
            caches_v[i][:, 0:prompt_len] = outs[1 + 2 * i + 1].astype(self.llm.cache_dtype, copy=False)

        next_logits = pick_last_logits_np(logits, prompt_len=prompt_len)
        past_len = prompt_len

        for step in range(max_new_tokens):
            if self.llm.max_total_len > 0 and past_len >= self.llm.max_total_len:
                break

            tok = sample_token(
                next_logits,
                temperature=temperature,
                top_p=top_p,
                eos_token_id=self.eos_id,
                im_end_token_id=self.im_end_id,
                step=step,
            )
            generated.append(tok)

            if step > 0:
                if self.eos_id is not None and tok == self.eos_id:
                    break
                if self.im_end_id is not None and tok == self.im_end_id:
                    break

            tok_embed = self.embedding(np.array([[tok]], dtype=np.int64)).astype(input_dtype, copy=False)
            tok_embed = np.ascontiguousarray(tok_embed, dtype=input_dtype)
            cache_position = np.array([past_len], dtype=np.int64)
            attention_mask = np.ones((1, past_len + 1), dtype=np.int64)

            outs = self.llm.run_cpu(tok_embed, attention_mask, cache_position, caches_k, caches_v)
            next_logits = outs[0][0, 0, :]
            if np.any(~np.isfinite(next_logits)):
                next_logits = np.where(np.isfinite(next_logits), next_logits, -1e9).astype(np.float32)

            for i in range(self.llm.num_layers):
                caches_k[i][:, past_len:past_len + 1] = outs[1 + 2 * i].astype(self.llm.cache_dtype, copy=False)
                caches_v[i][:, past_len:past_len + 1] = outs[1 + 2 * i + 1].astype(self.llm.cache_dtype, copy=False)

            past_len += 1

        # Strip stop tokens from output
        stop_ids = {t for t in [self.eos_id, self.im_end_id] if t is not None}
        generated = [t for t in generated if t not in stop_ids]
        return self.tokenizer.decode(generated, skip_special_tokens=True)
