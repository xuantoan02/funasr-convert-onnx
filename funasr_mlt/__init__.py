"""
funasr_mlt — ONNX inference for FunASR-MLT-Nano-2512.

Quick start::

    from funasr_mlt import FunASRMLT

    model = FunASRMLT(
        encoder_adaptor_model="path/to/encoder_adaptor.int8.onnx",
        embedding_model="path/to/embedding.int8.onnx",
        llm_model="path/to/llm_int8/llm.int8.onnx",
        llm_tokenizer="path/to/Qwen3-0.6B",
    )
    text = model.transcribe("audio.wav", prompt="语音转写：")
    print(text)
"""

from funasr_mlt._model import FunASRMLT
from funasr_mlt.download_models import download_models

__all__ = ["FunASRMLT", "download_models"]
