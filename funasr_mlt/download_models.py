"""
Tải ONNX models cho FunASR-MLT-Nano-2512 từ ModelScope.

Cách dùng
---------
Từ dòng lệnh:
    python -m funasr_mlt.download_models --output-dir ./models

Từ code Python:
    from funasr_mlt.download_models import download_models
    download_models(output_dir="./models")
"""

import argparse
import os
import sys


MODELSCOPE_MODEL_ID = "zengshuishui/FunASR-nano-onnx"

# Các file cần thiết cho từng chế độ
_REQUIRED_FILES = {
    "cpu_int8": [
        "encoder_adaptor.int8.onnx",
        "embedding.int8.onnx",
        "llm_int8/llm.int8.onnx",
        "Qwen3-0.6B/config.json",
        "Qwen3-0.6B/tokenizer.json",
        "Qwen3-0.6B/tokenizer_config.json",
        "Qwen3-0.6B/vocab.json",
        "Qwen3-0.6B/merges.txt",
    ],
    "gpu_fp32": [
        "encoder_adaptor.onnx",
        "embedding.onnx",
        "llm_fp32/llm.fp32.onnx",
        "llm_fp32/llm.fp32.data",
        "Qwen3-0.6B/config.json",
        "Qwen3-0.6B/tokenizer.json",
        "Qwen3-0.6B/tokenizer_config.json",
        "Qwen3-0.6B/vocab.json",
        "Qwen3-0.6B/merges.txt",
    ],
    "vad": [
        "silero_vad.onnx",
    ],
}


def _check_already_downloaded(output_dir: str, mode: str) -> list[str]:
    """Trả về danh sách file còn thiếu."""
    missing = []
    for f in _REQUIRED_FILES.get(mode, []):
        if not os.path.exists(os.path.join(output_dir, f)):
            missing.append(f)
    return missing


def download_models(
    output_dir: str = "./models",
    mode: str = "cpu_int8",
    include_vad: bool = False,
    force: bool = False,
) -> str:
    """Tải ONNX models về ``output_dir``.

    Parameters
    ----------
    output_dir:
        Thư mục lưu models. Sẽ được tạo nếu chưa tồn tại.
    mode:
        ``"cpu_int8"`` — INT8, chạy CPU (mặc định, nhẹ hơn).
        ``"gpu_fp32"`` — FP32, chạy GPU CUDA.
        ``"all"``     — tải tất cả variants.
    include_vad:
        Tải thêm ``silero_vad.onnx`` cho inference file âm thanh dài.
    force:
        Tải lại dù file đã tồn tại.

    Returns
    -------
    str
        Đường dẫn tuyệt đối đến ``output_dir``.
    """
    try:
        from modelscope import snapshot_download
    except ImportError:
        print(
            "[funasr_mlt] Thiếu package 'modelscope'.\n"
            "Cài bằng lệnh:  pip install modelscope",
            file=sys.stderr,
        )
        sys.exit(1)

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    modes_to_check = ["cpu_int8", "gpu_fp32"] if mode == "all" else [mode]
    if include_vad:
        modes_to_check.append("vad")

    if not force:
        all_missing = []
        for m in modes_to_check:
            all_missing.extend(_check_already_downloaded(output_dir, m))

        if not all_missing:
            print(f"[funasr_mlt] Models đã tồn tại tại: {output_dir}")
            print("             Dùng force=True hoặc --force để tải lại.")
            return output_dir

    # Xây dựng danh sách file cần tải
    files_to_download: list[str] = []
    for m in modes_to_check:
        for f in _REQUIRED_FILES.get(m, []):
            if f not in files_to_download:
                files_to_download.append(f)

    print(f"[funasr_mlt] Đang tải models từ ModelScope: {MODELSCOPE_MODEL_ID}")
    print(f"             Chế độ: {mode}{' + vad' if include_vad else ''}")
    print(f"             Lưu vào: {output_dir}")
    print(f"             Số file: {len(files_to_download)}")

    snapshot_download(
        model_id=MODELSCOPE_MODEL_ID,
        local_dir=output_dir,
        allow_file_pattern=files_to_download,
    )

    # Kiểm tra sau khi tải
    still_missing = []
    for m in modes_to_check:
        still_missing.extend(_check_already_downloaded(output_dir, m))

    if still_missing:
        print(f"\n[funasr_mlt] CẢNH BÁO: Một số file chưa tải được:", file=sys.stderr)
        for f in still_missing:
            print(f"  - {f}", file=sys.stderr)
    else:
        print(f"\n[funasr_mlt] Tải xong. Dùng output_dir='{output_dir}' khi khởi tạo FunASRMLT.")

    return output_dir


def _get_args():
    p = argparse.ArgumentParser(
        description="Tải ONNX models FunASR-MLT-Nano-2512 từ ModelScope.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--output-dir", "-o",
        default="./models",
        help="Thư mục lưu models.",
    )
    p.add_argument(
        "--mode",
        choices=["cpu_int8", "gpu_fp32", "all"],
        default="cpu_int8",
        help=(
            "cpu_int8: tải INT8 models chạy CPU (nhẹ hơn). "
            "gpu_fp32: tải FP32 models chạy GPU CUDA. "
            "all: tải tất cả."
        ),
    )
    p.add_argument(
        "--vad",
        action="store_true",
        help="Tải thêm silero_vad.onnx (dùng cho file âm thanh dài).",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Tải lại dù file đã tồn tại.",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _get_args()
    download_models(
        output_dir=args.output_dir,
        mode=args.mode,
        include_vad=args.vad,
        force=args.force,
    )
