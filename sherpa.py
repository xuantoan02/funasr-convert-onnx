import time

import sherpa_onnx
import soundfile as sf


def transcribe(audio_path: str, recognizer: sherpa_onnx.OfflineRecognizer) -> tuple[str, float]:
    samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sample_rate != 16000:
        import librosa
        samples = librosa.resample(samples, orig_sr=sample_rate, target_sr=16000)

    audio_duration = len(samples) / 16000.0

    stream = recognizer.create_stream()
    stream.accept_waveform(16000, samples)

    t0 = time.perf_counter()
    recognizer.decode_stream(stream)
    elapsed = time.perf_counter() - t0

    rtf = elapsed / audio_duration
    return stream.result.text, rtf


recognizer = sherpa_onnx.OfflineRecognizer.from_funasr_nano(
    encoder_adaptor="exporter/models/encoder_adaptor.onnx",
    embedding="exporter/models/embedding.onnx",
    llm="exporter/models/llm_int8/llm.int8.onnx",
    tokenizer="exporter/models/Qwen3-0.6B",
    provider="cpu",
    num_threads=6,
    user_prompt="",
    language="",
    itn=True,
)

text, rtf = transcribe("exporter/examples/4.wav", recognizer)
print(f"Text : {text}")
print(f"RTF  : {rtf:.4f}")
