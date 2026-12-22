"""v1.2 模型库目录 + Ollama 端点对接（学 Ollama 模型库/pull/ps、
LM Studio 按大小/量化/许可证筛选、Jan 硬件适配提示；数据自写整理）。

诚实说明：目录里的大小/量化是约数（默认约 Q4 量化），以 Ollama 模型库
页面为准；许可证只是提示，下载前请查模型页。端点不可达时明确报错，
绝不假装已拉取/已运行。
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from .core import detect_backends

OLLAMA_DEFAULT = "http://127.0.0.1:11434"

# 用途分类：通用聊天 / 中文 / 编程 / 推理 / 视觉 / 向量嵌入 / 轻量
# size_gb 为默认量化（约 Q4_K_M）的约数；license 为提示，下前查模型页。
_C = [
    # name, family, params_b, size_gb, uses, license
    ("qwen2.5:0.5b", "Qwen2.5", 0.5, 0.4, ["通用聊天", "中文", "轻量"],
     "Apache-2.0（个别规格另有许可）"),
    ("qwen2.5:1.5b", "Qwen2.5", 1.5, 1.0, ["通用聊天", "中文", "轻量"],
     "Apache-2.0（个别规格另有许可）"),
    ("qwen2.5:3b", "Qwen2.5", 3.0, 1.9, ["通用聊天", "中文", "轻量"],
     "Qwen 许可（非 Apache，下前查模型页）"),
    ("qwen2.5:7b", "Qwen2.5", 7.0, 4.7, ["通用聊天", "中文"],
     "Apache-2.0（个别规格另有许可）"),
    ("qwen2.5:14b", "Qwen2.5", 14.0, 9.0, ["通用聊天", "中文"],
     "Apache-2.0（个别规格另有许可）"),
    ("qwen2.5:32b", "Qwen2.5", 32.0, 20.0, ["通用聊天", "中文", "推理"],
     "Apache-2.0（个别规格另有许可）"),
    ("qwen2.5-coder:1.5b", "Qwen2.5-Coder", 1.5, 1.0, ["编程", "轻量"],
     "Apache-2.0"),
    ("qwen2.5-coder:7b", "Qwen2.5-Coder", 7.0, 4.7, ["编程"], "Apache-2.0"),
    ("qwen2.5-coder:14b", "Qwen2.5-Coder", 14.0, 9.0, ["编程"], "Apache-2.0"),
    ("qwen2.5-coder:32b", "Qwen2.5-Coder", 32.0, 20.0, ["编程", "推理"],
     "Apache-2.0"),
    ("qwen3:0.6b", "Qwen3", 0.6, 0.5, ["通用聊天", "中文", "轻量"],
     "Apache-2.0"),
    ("qwen3:4b", "Qwen3", 4.0, 2.5, ["通用聊天", "中文", "推理"],
     "Apache-2.0"),
    ("qwen3:8b", "Qwen3", 8.0, 5.2, ["通用聊天", "中文", "推理"],
     "Apache-2.0"),
    ("qwen3:14b", "Qwen3", 14.0, 9.3, ["通用聊天", "中文", "推理"],
     "Apache-2.0"),
    ("llama3.2:1b", "Llama 3.2", 1.0, 1.3, ["通用聊天", "轻量"],
     "Llama 社区许可证"),
    ("llama3.2:3b", "Llama 3.2", 3.0, 2.0, ["通用聊天", "轻量"],
     "Llama 社区许可证"),
    ("llama3.1:8b", "Llama 3.1", 8.0, 4.9, ["通用聊天"], "Llama 社区许可证"),
    ("llama3.1:70b", "Llama 3.1", 70.0, 43.0, ["通用聊天", "推理"],
     "Llama 社区许可证"),
    ("deepseek-r1:1.5b", "DeepSeek-R1 蒸馏", 1.5, 1.1, ["推理", "轻量"],
     "MIT（蒸馏底座许可另查）"),
    ("deepseek-r1:7b", "DeepSeek-R1 蒸馏", 7.0, 4.7, ["推理"],
     "MIT（蒸馏底座许可另查）"),
    ("deepseek-r1:8b", "DeepSeek-R1 蒸馏", 8.0, 5.2, ["推理"],
     "MIT（蒸馏底座许可另查）"),
    ("deepseek-r1:14b", "DeepSeek-R1 蒸馏", 14.0, 9.0, ["推理"],
     "MIT（蒸馏底座许可另查）"),
    ("deepseek-r1:32b", "DeepSeek-R1 蒸馏", 32.0, 20.0, ["推理"],
     "MIT（蒸馏底座许可另查）"),
    ("gemma3:1b", "Gemma 3", 1.0, 0.8, ["通用聊天", "轻量"],
     "Gemma 使用条款"),
    ("gemma3:4b", "Gemma 3", 4.0, 3.4, ["通用聊天", "视觉"],
     "Gemma 使用条款"),
    ("gemma3:12b", "Gemma 3", 12.0, 8.2, ["通用聊天", "视觉"],
     "Gemma 使用条款"),
    ("gemma3:27b", "Gemma 3", 27.0, 17.0, ["通用聊天", "视觉", "推理"],
     "Gemma 使用条款"),
    ("mistral:7b", "Mistral", 7.0, 4.4, ["通用聊天"], "Apache-2.0"),
    ("phi4:14b", "Phi-4", 14.0, 9.1, ["通用聊天", "推理"], "MIT"),
    ("llava:7b", "LLaVA", 7.0, 4.7, ["视觉"], "以模型页为准"),
    ("qwen2.5vl:7b", "Qwen2.5-VL", 7.0, 6.0, ["视觉", "中文"],
     "Apache-2.0（个别规格另有许可）"),
    ("nomic-embed-text", "Nomic Embed", 0.14, 0.27, ["向量嵌入"],
     "Apache-2.0"),
]

MODEL_CATALOG = [
    {"name": name, "family": family, "params_b": params,
     "params": f"{params:g}B", "quant": "约 Q4_K_M（默认量化）",
     "size_gb": size, "uses": uses, "license": lic,
     # Jan 式适配提示：模型大小之外还要留上下文/系统开销
     "ram_hint_gb": round(size * 1.5 + 2, 1)}
    for name, family, params, size, uses, lic in _C
]


def catalog_uses() -> list[str]:
    seen: list[str] = []
    for m in MODEL_CATALOG:
        for u in m["uses"]:
            if u not in seen:
                seen.append(u)
    return seen


def catalog_filter(query: str = "", use: str = "",
                   max_size_gb: float | None = None,
                   max_params_b: float | None = None,
                   license_contains: str = "") -> list[dict]:
    """按关键词/用途/大小/参数量/许可证筛选，按大小升序。"""
    q = query.strip().lower()
    out = []
    for m in MODEL_CATALOG:
        if q and q not in m["name"].lower() and q not in m["family"].lower() \
                and not any(q in u for u in m["uses"]):
            continue
        if use and use not in m["uses"]:
            continue
        if max_size_gb is not None and m["size_gb"] > max_size_gb:
            continue
        if max_params_b is not None and m["params_b"] > max_params_b:
            continue
        if license_contains and license_contains.lower() \
                not in m["license"].lower():
            continue
        out.append(dict(m))
    return sorted(out, key=lambda m: (m["size_gb"], m["name"]))


def find_catalog(name: str) -> dict | None:
    name = name.strip().lower()
    return next((dict(m) for m in MODEL_CATALOG
                 if m["name"].lower() == name), None)


_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*(:[a-z0-9][a-z0-9._-]*)?$")


def validate_model_name(name: str) -> str:
    name = name.strip().lower()
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"模型名不合法：{name!r}（应形如 qwen2.5:7b）")
    return name


def pull_command(name: str) -> str:
    """生成可复制的 ollama pull 命令。"""
    return f"ollama pull {validate_model_name(name)}"


class OllamaError(RuntimeError):
    """Ollama 端点不可达/返回错误时抛出，信息诚实说明原因。"""


class OllamaClient:
    """对接本地 Ollama 端点：/api/tags 已装、/api/ps 运行中、/api/pull 拉取。"""

    def __init__(self, base_url: str = OLLAMA_DEFAULT, timeout: float = 5.0):
        self.base_url = (base_url or OLLAMA_DEFAULT).rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, data: bytes | None = None,
                 timeout: float | None = None):
        req = urllib.request.Request(
            self.base_url + path, data=data,
            headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(
                req, timeout=timeout or self.timeout)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:200]
            raise OllamaError(
                f"Ollama 端点 {self.base_url}{path} 返回 HTTP {e.code}："
                f"{body}") from e
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(
                f"连不上 Ollama 端点 {self.base_url}（{type(e).__name__}: "
                f"{getattr(e, 'reason', e)}）。请确认已安装 Ollama 并启动服务"
                "（ollama serve），或用 --base-url 指定正确地址。"
                "本次没有拉取/运行任何模型。") from e

    def _get_json(self, path: str) -> dict:
        with self._request(path) as r:
            return json.loads(r.read().decode("utf-8", "replace"))

    def tags(self) -> list[dict]:
        """已装模型（/api/tags）。"""
        data = self._get_json("/api/tags")
        return [{"name": m.get("name", ""),
                 "size_gb": round((m.get("size") or 0) / 1e9, 2),
                 "modified_at": m.get("modified_at", ""),
                 "digest": (m.get("digest") or "")[:12]}
                for m in data.get("models", [])]

    def ps(self) -> list[dict]:
        """运行中（已加载进内存）模型（/api/ps）。"""
        data = self._get_json("/api/ps")
        return [{"name": m.get("name", ""),
                 "size_gb": round((m.get("size") or 0) / 1e9, 2),
                 "size_vram_gb": round((m.get("size_vram") or 0) / 1e9, 2),
                 "expires_at": m.get("expires_at", "")}
                for m in data.get("models", [])]

    def pull(self, name: str, progress=None,
             timeout: float = 3600) -> dict:
        """真请求 /api/pull 流式拉取，progress(dict) 回报每行状态。"""
        name = validate_model_name(name)
        body = json.dumps({"model": name, "stream": True}).encode()
        events, last_status = 0, ""
        with self._request("/api/pull", data=body, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if obj.get("error"):
                    raise OllamaError(
                        f"Ollama 拉取 {name} 失败：{obj['error']}")
                events += 1
                last_status = obj.get("status", last_status)
                if progress:
                    progress(obj)
        if last_status != "success":
            raise OllamaError(
                f"Ollama 拉取 {name} 未确认成功（最后状态："
                f"{last_status or '无'}），请用 ollama-status 核对已装清单")
        return {"model": name, "status": last_status, "events": events}

    def status(self) -> dict:
        """运行状态：端点是否可达 + 已装 + 运行中。不可达诚实标注。"""
        try:
            installed, running = self.tags(), self.ps()
        except OllamaError as e:
            return {"base_url": self.base_url, "reachable": False,
                    "installed": [], "running": [], "error": str(e)}
        return {"base_url": self.base_url, "reachable": True,
                "installed": installed, "running": running, "error": ""}


def runtime_status(ollama_url: str = OLLAMA_DEFAULT,
                   timeout: float = 1.5) -> dict:
    """运行状态面板数据：全部后端检测 + Ollama 已装/运行中。"""
    backends = [{"name": b.name, "base_url": b.base_url,
                 "available": b.available, "detail": b.detail,
                 "models": b.models}
                for b in detect_backends(timeout)]
    return {"backends": backends,
            "ollama": OllamaClient(ollama_url, timeout=max(timeout, 2.0))
            .status()}
