"""识别要用的模型的「身份证」：本地目录名、上游仓库、必需文件、协议、大小。doctor 和文档都从这里取。

koelrc 不下载模型：用户（或替用户干活的 agent）把上游仓库里的文件放进 `<models_dir>/<目录名>/`，
`koelrc doctor` 按这里的清单核对。models_dir 的位置见 config.resolve_path("models_dir")。
本模块不 import numpy / faster-whisper：没装识别依赖时 doctor 也要能跑。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from . import config as C


@dataclass(frozen=True)
class ModelSpec:
    key: str                 # 稳定的标识，doctor --json 的检查 id 用它
    purpose: str             # 给人看的用途
    dirname: str             # <models_dir> 下的目录名
    repo: str                # Hugging Face 仓库；空 = 不写死（见 source）
    source: str              # 去哪拿（给人和 agent 看）
    files: tuple[str, ...]   # 必须有的文件
    weights: str             # 权重文件（检查大小）
    min_bytes: int           # 权重文件大小的宽松下限：低于它多半是占位文件、Git LFS 指针或下载中断
    license: str             # 协议状态（照上游如实写）
    size: str                # 大约多大；"" = 不确定
    required: bool           # 默认流程是否需要
    exact_bytes: int = 0     # 核对过的权重文件字节数；0 = 没核对过。对不上只提醒，不判失败（上游可能更新）


# 前两项的仓库名、文件清单、协议状态于 2026-12-05 在 Hugging Face API 上核对过。
WHISPER_JA = ModelSpec(
    key="whisper-ja", purpose="默认识别模型（--engine whisper-ja-b / whisper-ja）", dirname="whisper-ja-1.5B-ct2",
    repo="TransWithAI/whisper-ja-1.5B-ct2", source="Hugging Face 仓库 TransWithAI/whisper-ja-1.5B-ct2",
    files=("model.bin", "config.json", "tokenizer.json", "vocabulary.json", "preprocessor_config.json"),
    weights="model.bin", min_bytes=1 << 30,
    license="上游没有声明协议（它转换自 efwkjn/whisper-ja-1.5B，那边也没有声明），是否使用由用户决定",
    size="约 3.1 GB", required=True, exact_bytes=3087284237)
ASMR_VAD = ModelSpec(
    key="asmr-vad", purpose="ASMR 人声检测（默认 --vad asmr）", dirname="asmr-vad-onnx",
    repo="TransWithAI/Whisper-Vad-EncDec-ASMR-onnx", source="Hugging Face 仓库 TransWithAI/Whisper-Vad-EncDec-ASMR-onnx",
    files=("model.onnx",), weights="model.onnx", min_bytes=50 << 20,
    license="MIT（模型卡标注）", size="约 0.12 GB", required=True, exact_bytes=119137398)
# 第三项于 2026-12-06 核对：仓库名取自 faster-whisper 自己的模型表（"medium" → Systran/faster-whisper-medium），
# 文件清单、大小和协议取自 Hugging Face API。必需文件就是 faster-whisper 下载这个仓库时会取的那几个
# （它的 allow_patterns 是 config.json、preprocessor_config.json、model.bin、tokenizer.json、vocabulary.*，
# 这个仓库里没有 preprocessor_config.json，缺了也照常用默认值）。tokenizer.json 不在目录里时，faster-whisper
# 会联网去取 openai/whisper-tiny 的分词器，所以把它列为必需。
MEDIUM = ModelSpec(
    key="medium", purpose="可选识别模型（--engine medium）", dirname="faster-whisper-medium",
    repo="Systran/faster-whisper-medium",
    source="Hugging Face 仓库 Systran/faster-whisper-medium（openai/whisper-medium 转换成的 CTranslate2 格式）",
    files=("model.bin", "config.json", "tokenizer.json", "vocabulary.txt"), weights="model.bin", min_bytes=1 << 30,
    license="MIT（模型卡标注）", size="约 1.5 GB", required=False, exact_bytes=1527906378)

SPECS = {s.key: s for s in (WHISPER_JA, ASMR_VAD, MEDIUM)}
# --engine → 用哪个模型。whisper-ja-b 和 whisper-ja 是同一个模型，前者把 VAD 块成批解码。
ENGINE_MODEL = {"whisper-ja-b": WHISPER_JA, "whisper-ja": WHISPER_JA, "medium": MEDIUM}


def model_dir(spec: ModelSpec) -> str:
    return os.path.join(C.path("models_dir"), spec.dirname)


def inspect(spec: ModelSpec) -> dict:
    """核对一个模型目录。state：ok / missing_dir（目录不存在）/ incomplete（缺文件）/ too_small（权重文件明显不对）。"""
    d = model_dir(spec)
    r = {"path": d, "missing": [], "weights_bytes": None}
    if not os.path.isdir(d):
        return {**r, "state": "missing_dir", "missing": list(spec.files)}
    r["missing"] = [f for f in spec.files if not os.path.isfile(os.path.join(d, f))]
    w = os.path.join(d, spec.weights)
    if os.path.isfile(w):
        r["weights_bytes"] = os.path.getsize(w)
    if r["missing"]:
        return {**r, "state": "incomplete"}
    if r["weights_bytes"] < spec.min_bytes:
        return {**r, "state": "too_small"}
    return {**r, "state": "ok", "size_mismatch": bool(spec.exact_bytes) and r["weights_bytes"] != spec.exact_bytes}


def facts(spec: ModelSpec) -> dict:
    """给 doctor --json 的结构化字段（agent 照着放文件用）。"""
    return {"model": spec.key, "dirname": spec.dirname, "path": model_dir(spec), "repo": spec.repo or None,
            "source": spec.source, "required_files": list(spec.files), "weights_file": spec.weights,
            "weights_min_bytes": spec.min_bytes, "weights_bytes_expected": spec.exact_bytes or None, "license": spec.license, "size": spec.size or None,
            "required": spec.required}
