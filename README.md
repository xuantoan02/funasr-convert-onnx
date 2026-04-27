# funasr-mlt

Thư viện Python inference ONNX cho mô hình nhận dạng giọng nói đa ngôn ngữ **FunASR-MLT-Nano-2512** (800M tham số, 31 ngôn ngữ) từ Tongyi Lab.

Kiến trúc: phần encoder của [SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice) (bỏ CTC head) + Adaptor Transformer + Qwen3-0.6B LLM, xuất sang ONNX để chạy không cần PyTorch/FunASR lúc inference.

---

## Mục lục

1. [Cài đặt](#1-cài-đặt)
2. [Tải ONNX models](#2-tải-onnx-models)
3. [Sử dụng nhanh](#3-sử-dụng-nhanh)
4. [Tích hợp vào dự án khác](#4-tích-hợp-vào-dự-án-khác)
5. [API chi tiết](#5-api-chi-tiết)
6. [Các ngôn ngữ được hỗ trợ](#6-các-ngôn-ngữ-được-hỗ-trợ)
7. [Chọn thiết bị CPU / GPU](#7-chọn-thiết-bị-cpu--gpu)
8. [Chạy script dòng lệnh](#8-chạy-script-dòng-lệnh)
9. [Cấu trúc thư mục](#9-cấu-trúc-thư-mục)

---

## 1. Cài đặt

**Yêu cầu:** Python ≥ 3.9. CUDA là tuỳ chọn (chỉ cần nếu chạy GPU).

### Cài từ GitHub

```bash
pip install git+https://github.com/<your-username>/funasr-mlt-int8.git
```

### Cài local (khi phát triển / chỉnh sửa source)

```bash
git clone https://github.com/<your-username>/funasr-mlt-int8.git
pip install -e funasr-mlt-int8
```

Cờ `-e` (editable) cho phép chỉnh source mà không cần cài lại.

### Cài kèm tính năng tuỳ chọn

```bash
# GPU (CUDA)
pip install "funasr-mlt[gpu] @ git+https://github.com/<your-username>/funasr-mlt-int8.git"

# VAD — phát hiện giọng nói cho file dài
pip install "funasr-mlt[vad] @ git+https://github.com/<your-username>/funasr-mlt-int8.git"

# Hotword correction
pip install "funasr-mlt[hotwords] @ git+https://github.com/<your-username>/funasr-mlt-int8.git"

# Tất cả
pip install "funasr-mlt[all] @ git+https://github.com/<your-username>/funasr-mlt-int8.git"
```

---

## 2. Tải ONNX models

Models **không** đi kèm trong thư viện — cần tải riêng một lần trước khi dùng.

### Cách A — dùng hàm Python (khuyến nghị khi tích hợp)

```python
from funasr_mlt import download_models

# Tải INT8 cho CPU (mặc định, ~500 MB)
download_models(output_dir="./models")

# Tải FP32 cho GPU
download_models(output_dir="./models", mode="gpu_fp32")

# Tải tất cả variants + VAD
download_models(output_dir="./models", mode="all", include_vad=True)
```

Hàm tự bỏ qua nếu file đã tồn tại. Truyền `force=True` để tải lại.

### Cách B — dùng dòng lệnh

```bash
# Tải INT8 cho CPU
python -m funasr_mlt.download_models --output-dir ./models

# Tải FP32 cho GPU
python -m funasr_mlt.download_models --output-dir ./models --mode gpu_fp32

# Tải tất cả + VAD
python -m funasr_mlt.download_models --output-dir ./models --mode all --vad

# Tải lại (ghi đè)
python -m funasr_mlt.download_models --output-dir ./models --force
```

### Cấu trúc thư mục models sau khi tải

```
models/
├── encoder_adaptor.onnx          # FP32 — GPU
├── encoder_adaptor.int8.onnx     # INT8 — CPU
├── embedding.onnx                # FP32 — GPU
├── embedding.int8.onnx           # INT8 — CPU
├── llm_fp32/
│   ├── llm.fp32.onnx             # FP32 — GPU
│   └── llm.fp32.data
├── llm_int8/
│   └── llm.int8.onnx             # INT8 dynamic quant — CPU
├── Qwen3-0.6B/                   # Tokenizer
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   ├── vocab.json
│   ├── merges.txt
│   └── config.json
└── silero_vad.onnx               # VAD — cho file âm thanh dài
```

---

## 3. Sử dụng nhanh

### CPU INT8 (tiếng Trung)

```python
from funasr_mlt import FunASRMLT, download_models

download_models("./models")  # bỏ qua nếu đã có

model = FunASRMLT(
    encoder_adaptor_model="models/encoder_adaptor.int8.onnx",
    embedding_model="models/embedding.int8.onnx",
    llm_model="models/llm_int8/llm.int8.onnx",
    llm_tokenizer="models/Qwen3-0.6B",
)

text = model.transcribe("audio.wav", prompt="语音转写：")
print(text)
```

### CPU INT8 (tiếng Anh)

```python
text = model.transcribe("audio.wav", prompt="Transcribe:")
print(text)
```

### GPU FP32

```python
model = FunASRMLT(
    encoder_adaptor_model="models/encoder_adaptor.onnx",
    embedding_model="models/embedding.onnx",
    llm_model="models/llm_fp32/llm.fp32.onnx",
    llm_tokenizer="models/Qwen3-0.6B",
    encoder_device="cuda",
    embedding_device="cuda",
    llm_device="cuda",
)

text = model.transcribe("audio.wav", prompt="语音转写：")
```

---

## 4. Tích hợp vào dự án khác

### Dùng biến môi trường cho đường dẫn models

```python
import os
from funasr_mlt import FunASRMLT, download_models

MODELS_DIR = os.environ.get("FUNASR_MODELS_DIR", "./models")

download_models(MODELS_DIR)  # tự bỏ qua nếu đã có

model = FunASRMLT(
    encoder_adaptor_model=f"{MODELS_DIR}/encoder_adaptor.int8.onnx",
    embedding_model=f"{MODELS_DIR}/embedding.int8.onnx",
    llm_model=f"{MODELS_DIR}/llm_int8/llm.int8.onnx",
    llm_tokenizer=f"{MODELS_DIR}/Qwen3-0.6B",
)
```

### Gói vào class service

```python
from funasr_mlt import FunASRMLT, download_models

PROMPTS = {
    "zh": "语音转写：",
    "en": "Transcribe:",
    "ja": "音声認識：",
    "ko": "음성인식：",
    "vi": "Phiên âm tiếng Việt:",
}

class SpeechService:
    def __init__(self, models_dir: str = "./models", device: str = "cpu"):
        download_models(models_dir)  # tải nếu chưa có

        if device == "cuda":
            self.model = FunASRMLT(
                encoder_adaptor_model=f"{models_dir}/encoder_adaptor.onnx",
                embedding_model=f"{models_dir}/embedding.onnx",
                llm_model=f"{models_dir}/llm_fp32/llm.fp32.onnx",
                llm_tokenizer=f"{models_dir}/Qwen3-0.6B",
                encoder_device="cuda",
                embedding_device="cuda",
                llm_device="cuda",
            )
        else:
            self.model = FunASRMLT(
                encoder_adaptor_model=f"{models_dir}/encoder_adaptor.int8.onnx",
                embedding_model=f"{models_dir}/embedding.int8.onnx",
                llm_model=f"{models_dir}/llm_int8/llm.int8.onnx",
                llm_tokenizer=f"{models_dir}/Qwen3-0.6B",
            )

    def recognize(self, audio_path: str, language: str = "zh") -> str:
        prompt = PROMPTS.get(language, "Transcribe:")
        return self.model.transcribe(audio_path, prompt=prompt)


# Khởi tạo một lần, dùng nhiều lần
svc = SpeechService("./models")
print(svc.recognize("audio.wav", language="zh"))
print(svc.recognize("audio.wav", language="en"))
```

> **Lưu ý:** `FunASRMLT(...)` nên khởi tạo **một lần duy nhất** khi app start,
> không khởi tạo lại mỗi request — load model ONNX tốn thời gian đáng kể.

### FastAPI endpoint

```python
import shutil, tempfile
from fastapi import FastAPI, UploadFile, Query
from funasr_mlt import FunASRMLT, download_models

MODELS_DIR = "./models"
download_models(MODELS_DIR)

model = FunASRMLT(
    encoder_adaptor_model=f"{MODELS_DIR}/encoder_adaptor.int8.onnx",
    embedding_model=f"{MODELS_DIR}/embedding.int8.onnx",
    llm_model=f"{MODELS_DIR}/llm_int8/llm.int8.onnx",
    llm_tokenizer=f"{MODELS_DIR}/Qwen3-0.6B",
)

PROMPTS = {"zh": "语音转写：", "en": "Transcribe:", "vi": "Phiên âm tiếng Việt:"}

app = FastAPI()

@app.post("/transcribe")
async def transcribe(
    file: UploadFile,
    language: str = Query(default="zh", description="Mã ngôn ngữ: zh, en, vi, ja, ko..."),
):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    text = model.transcribe(tmp_path, prompt=PROMPTS.get(language, "Transcribe:"))
    return {"text": text, "language": language}
```

Chạy server:

```bash
pip install fastapi uvicorn python-multipart
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## 5. API chi tiết

### `download_models()`

```python
download_models(
    output_dir: str = "./models",   # thư mục lưu models
    mode: str = "cpu_int8",         # "cpu_int8" | "gpu_fp32" | "all"
    include_vad: bool = False,      # tải thêm silero_vad.onnx
    force: bool = False,            # tải lại dù file đã tồn tại
) -> str                            # trả về đường dẫn tuyệt đối output_dir
```

### `FunASRMLT()`

```python
FunASRMLT(
    encoder_adaptor_model: str,      # đường dẫn encoder_adaptor.onnx
    embedding_model: str,            # đường dẫn embedding.onnx
    llm_model: str,                  # đường dẫn llm.onnx
    llm_tokenizer: str,              # đường dẫn thư mục Qwen3-0.6B
    encoder_device: str = "auto",    # "cpu" | "cuda" | "auto"
    embedding_device: str = "auto",
    llm_device: str = "auto",
)
```

**Ghi chú thiết bị:**
- `"auto"` — tự chọn CUDA nếu có, ngược lại dùng CPU.
- Model INT8 (`llm.int8.onnx`) **luôn bị ép về CPU** dù chỉ định `"cuda"` — INT8 dynamic quant không hỗ trợ CUDA.

### `model.transcribe()`

```python
model.transcribe(
    wave: str,                       # đường dẫn file âm thanh (.wav / .flac / .mp3)
    prompt: str = "语音转写：",       # prompt ngôn ngữ (xem bảng mục 6)
    max_new_tokens: int = 100,       # số token tối đa sinh ra
    temperature: float = 0.0,        # 0.0 = greedy (kết quả xác định); >0 = sampling
    top_p: float = 1.0,              # nucleus sampling, chỉ dùng khi temperature > 0
) -> str                             # văn bản đã nhận dạng
```

File âm thanh được tự động resample về 16 kHz bên trong hàm.

---

## 6. Các ngôn ngữ được hỗ trợ

Truyền vào tham số `prompt` của `transcribe()`:

| Ngôn ngữ | Prompt |
|---|---|
| Tiếng Trung | `"语音转写："` (mặc định) |
| Tiếng Anh | `"Transcribe:"` |
| Tiếng Nhật | `"音声認識："` |
| Tiếng Hàn | `"음성인식："` |
| Tiếng Quảng Đông | `"粤语转写："` |
| Tiếng Việt | `"Phiên âm tiếng Việt:"` |
| Tiếng Indonesia | `"Transkripsi:"` |
| Tiếng Thái | `"ถอดความ:"` |
| Tiếng Mã Lai | `"Transkripsi:"` |
| Tiếng Ả Rập | `"نسخ الصوت:"` |
| Tiếng Hindi | `"ट्रांसक्रिप्शन:"` |
| Tiếng Bồ Đào Nha | `"Transcrever:"` |
| Tiếng Pháp | `"Transcrire:"` |
| Tiếng Đức | `"Transkribieren:"` |
| Tiếng Tây Ban Nha | `"Transcribir:"` |
| Tiếng Ý | `"Trascrivere:"` |
| Tiếng Bulgaria, Croatia, Czech, Đan Mạch, Hà Lan, Estonia, Phần Lan, Hy Lạp, Hungary, Ireland, Latvia, Lithuania, Malta, Ba Lan, Romania, Slovakia, Slovenia, Thụy Điển | `"Transcribe:"` |

**Streaming** dùng prompt riêng:

```python
prompt = "流式语音转写："
```

---

## 7. Chọn thiết bị CPU / GPU

| Trường hợp | encoder / embedding | LLM | device |
|---|---|---|---|
| CPU thông thường | `*.int8.onnx` | `llm_int8/llm.int8.onnx` | `"cpu"` |
| CPU AVX2-safe (máy cũ) | `*.int8.onnx` | `llm_int8_compat/` | `"cpu"` |
| GPU NVIDIA | `*.onnx` (FP32) | `llm_fp32/llm.fp32.onnx` | `"cuda"` |

---

## 8. Chạy script dòng lệnh

Ngoài thư viện Python, repo cung cấp các script chạy trực tiếp:

```bash
cd exporter

# Inference đơn file — CPU INT8
python inference.py \
  --encoder-adaptor-model models/encoder_adaptor.int8.onnx \
  --embedding-model models/embedding.int8.onnx \
  --llm-model models/llm_int8/llm.int8.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/zh.wav \
  --prompt "语音转写："

# Inference batch nhiều file — GPU FP32
python batch_inference.py \
  --encoder-adaptor-model models/encoder_adaptor.onnx \
  --embedding-model models/embedding.onnx \
  --llm-model models/llm_fp32/llm.fp32.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/zh.wav examples/en.wav examples/ja.wav \
  --llm-device cuda

# VAD — file âm thanh dài
python vad_inference.py \
  --encoder-adaptor-model models/encoder_adaptor.onnx \
  --embedding-model models/embedding.onnx \
  --llm-model models/llm_fp32/llm.fp32.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/song.wav \
  --vad-model models/silero_vad.onnx

# Hotword correction
python hotword_inference_2.py \
  --encoder-adaptor-model models/encoder_adaptor.int8.onnx \
  --embedding-model models/embedding.int8.onnx \
  --llm-model models/llm_int8/llm.int8.onnx \
  --llm-tokenizer models/Qwen3-0.6B \
  --wave examples/zh.wav \
  --language 中文 \
  --hotwords "开放时间,早上酒店"

# Streaming WebSocket server
cd streaming_fun_asr
python realtime_ws_server.py
# Mở http://localhost:8000 trên trình duyệt
```

---

## 9. Cấu trúc thư mục

```
funasr-mlt-int8/
├── funasr_mlt/                      # Package Python (import sau pip install)
│   ├── __init__.py                  # Export: FunASRMLT, download_models
│   ├── _model.py                    # Wrapper inference cao cấp
│   └── download_models.py           # Tải models từ ModelScope
├── exporter/                        # Scripts gốc và utilities
│   ├── inference.py                 # Inference đơn file (script + ONNX classes)
│   ├── batch_inference.py           # Inference batch
│   ├── utils.py                     # EncoderAdaptorOnnxModel, EmbeddingOnnxIOB, LLM
│   ├── vad_inference.py             # VAD + inference file dài
│   ├── voice_activity_detector.py   # SileroVAD wrapper
│   ├── hotword_inference_2.py       # Hotword correction (prompt-based)
│   ├── hotwords/
│   │   └── hotword_corrector.py     # Text-based hotword substitution
│   ├── streaming_fun_asr/
│   │   ├── streaming_fun_asr_llm.py # StreamingFunASRLLM engine
│   │   └── realtime_ws_server.py    # FastAPI WebSocket server
│   └── scripts/                     # Export ONNX từ model.pt gốc
├── hf_models/                       # Config HuggingFace (tokenizer)
├── models/                          # ONNX models (tải bằng download_models)
└── pyproject.toml                   # Package metadata & dependencies
```
