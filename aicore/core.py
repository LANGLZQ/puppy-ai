"""小狗 AI 核心：模型扫描、后端对接、知识库、OpenAI 兼容 API。

诚实说明：本软件不自研大模型权重，只运行用户自己下载的开源模型，
通过已安装的 Ollama / llama.cpp (llama-server) / LM Studio 等后端推理。
无后端时只有明确标注的演示模式，绝不假装 AI。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "1.5.0"
DATA_DIR = Path.home() / ".puppy-ai"
MODEL_EXTS = {".gguf", ".bin", ".safetensors", ".onnx", ".ggml"}
TEXT_EXTS = {".txt", ".md", ".py", ".js", ".ts", ".json", ".csv", ".log",
             ".html", ".xml", ".yaml", ".yml", ".toml", ".ini", ".rst"}


# ---------------------------------------------------------------- 模型扫描
@dataclass
class ModelInfo:
    name: str
    path: str
    size_bytes: int
    fmt: str
    quant: str = ""
    params: str = ""
    arch: str = ""
    context: int = 0

    @property
    def size_gb(self) -> float:
        return round(self.size_bytes / 1e9, 2)

    def to_dict(self):
        d = asdict(self)
        d["size_gb"] = self.size_gb
        return d


_QUANT_RE = re.compile(r"(Q\d+_K_[SML]|Q\d+_\d|Q\d+|IQ\d+_\w+|F16|F32|BF16)",
                       re.I)
_PARAMS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[Bb](?![a-zA-Z])")


def guess_quant(filename: str) -> str:
    m = _QUANT_RE.search(filename)
    return m.group(1).upper() if m else ""


def guess_params(filename: str) -> str:
    m = _PARAMS_RE.search(filename)
    return f"{m.group(1)}B" if m else ""


def parse_gguf_header(path: Path) -> dict:
    """解析 GGUF 头与部分元数据（general.name / architecture / context）。"""
    info: dict = {}
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return info
            version, = struct.unpack("<I", f.read(4))
            tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
            info.update(version=version, tensors=tensor_count)
            # 元数据 KV：key(string) + type(u32) + value；只取字符串/整数型
            for _ in range(min(kv_count, 200)):
                klen, = struct.unpack("<Q", f.read(8))
                if klen > 4096:
                    break
                key = f.read(klen).decode("utf-8", "replace")
                vtype, = struct.unpack("<I", f.read(4))
                value = _read_gguf_value(f, vtype)
                if value is None:
                    break
                if key in ("general.name", "general.architecture",
                           "general.quantization_version") or \
                        key.endswith(".context_length"):
                    info[key] = value
    except (OSError, struct.error):
        return info
    return info


def _read_gguf_value(f, vtype: int):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8,
             11: 8, 12: 8}
    if vtype == 8:  # string
        n, = struct.unpack("<Q", f.read(8))
        if n > 1_000_000:
            return None
        return f.read(n).decode("utf-8", "replace")
    if vtype == 9:  # array
        etype, = struct.unpack("<I", f.read(4))
        n, = struct.unpack("<Q", f.read(8))
        for _ in range(min(n, 100000)):
            if _read_gguf_value(f, etype) is None:
                return None
        return f"<array {n}>"
    if vtype in sizes:
        raw = f.read(sizes[vtype])
        if len(raw) < sizes[vtype]:
            return None
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}[vtype]
        return struct.unpack(fmt, raw)[0]
    return None


def scan_models(directories) -> list[ModelInfo]:
    models: list[ModelInfo] = []
    for d in directories:
        root = Path(d).expanduser()
        if not root.exists():
            continue
        candidates = [root] if root.is_file() else \
            [p for p in root.rglob("*") if p.is_file()]
        for p in candidates:
            if p.suffix.lower() not in MODEL_EXTS:
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            info = ModelInfo(name=p.stem, path=str(p), size_bytes=size,
                             fmt=p.suffix.lower().lstrip("."),
                             quant=guess_quant(p.name),
                             params=guess_params(p.name))
            if info.fmt == "gguf":
                meta = parse_gguf_header(p)
                if meta.get("general.name"):
                    info.name = str(meta["general.name"])
                info.arch = str(meta.get("general.architecture", ""))
                for k, v in meta.items():
                    if k.endswith(".context_length") and isinstance(v, int):
                        info.context = v
            models.append(info)
    return sorted(models, key=lambda m: -m.size_bytes)


def default_model_dirs() -> list[str]:
    home = Path.home()
    return [str(home / ".ollama" / "models"), str(home / ".cache" / "lm-studio"),
            str(home / "models"), str(Path.cwd() / "models")]


# ---------------------------------------------------------------- 后端
@dataclass
class Backend:
    kind: str            # ollama / openai / demo
    base_url: str
    name: str
    models: list = field(default_factory=list)
    available: bool = False
    detail: str = ""


def _http_json(url: str, timeout: float = 1.5, data: bytes | None = None,
               headers: dict | None = None):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def probe_backend(kind: str, base_url: str, name: str,
                  timeout: float = 1.5) -> Backend:
    b = Backend(kind=kind, base_url=base_url.rstrip("/"), name=name)
    try:
        if kind == "ollama":
            data = _http_json(b.base_url + "/api/tags", timeout)
            b.models = [m.get("name", "") for m in data.get("models", [])]
        else:
            data = _http_json(b.base_url + "/v1/models", timeout)
            b.models = [m.get("id", "") for m in data.get("data", [])]
        b.available = True
        b.detail = f"{len(b.models)} 个模型"
    except Exception as e:  # noqa: BLE001 - 探测失败即不可用
        b.detail = f"未连接（{type(e).__name__}）"
    return b


def detect_backends(timeout: float = 1.5) -> list[Backend]:
    """检测已装后端：Ollama(11434) / LM Studio(1234) / llama-server(8080)。"""
    backends = [
        probe_backend("ollama", "http://127.0.0.1:11434", "Ollama", timeout),
        probe_backend("openai", "http://127.0.0.1:1234", "LM Studio", timeout),
        probe_backend("openai", "http://127.0.0.1:8080",
                      "llama.cpp/LocalAI", timeout),
        probe_backend("openai", "http://127.0.0.1:1337", "Jan", timeout),
        probe_backend("openai", "http://127.0.0.1:4891", "GPT4All", timeout),
    ]
    for b, exe in zip(backends, ("ollama", "lms", "llama-server",
                                 "jan", "gpt4all")):
        path = shutil.which(exe)
        if path and not b.available:
            b.detail = f"已安装 {exe}（{path}）但服务未启动"
    return backends


@dataclass
class ChatParams:
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 1024
    context: int = 4096
    system_prompt: str = "你是一个有帮助的本地 AI 助手。"
    # llama.cpp 精细参数
    top_k: int = 40
    repeat_penalty: float = 1.1
    seed: int = -1

    def validated(self) -> "ChatParams":
        """钳制到合理范围，防手滑填出后端报错的值。"""
        self.temperature = min(2.0, max(0.0, float(self.temperature)))
        self.top_p = min(1.0, max(0.0, float(self.top_p)))
        self.max_tokens = min(131072, max(1, int(self.max_tokens)))
        self.context = min(1048576, max(256, int(self.context)))
        self.top_k = min(1000, max(0, int(self.top_k)))
        self.repeat_penalty = min(2.0, max(0.5, float(self.repeat_penalty)))
        self.seed = int(self.seed)
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ChatParams":
        known = {k: v for k, v in (d or {}).items()
                 if k in cls.__dataclass_fields__}
        return cls(**known).validated()


def parse_sse_line(line: str) -> str | None:
    """解析 OpenAI 兼容 SSE 行，返回增量文本。"""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return None
    try:
        obj = json.loads(payload)
        return obj["choices"][0]["delta"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError):
        return None


def chat_stream(backend: Backend, model: str, messages: list[dict],
                params: ChatParams | None = None, timeout: float = 300):
    """流式聊天生成器，逐段 yield 文本。backend.kind: ollama/openai/demo。"""
    params = params or ChatParams()
    msgs = ([{"role": "system", "content": params.system_prompt}]
            if params.system_prompt else []) + list(messages)
    if backend.kind == "demo":
        yield from _demo_reply(msgs)
        return
    if backend.kind == "ollama":
        body = json.dumps({
            "model": model, "messages": msgs, "stream": True,
            "options": {"temperature": params.temperature,
                        "top_p": params.top_p, "top_k": params.top_k,
                        "repeat_penalty": params.repeat_penalty,
                        "seed": params.seed,
                        "num_predict": params.max_tokens,
                        "num_ctx": params.context}}).encode()
        req = urllib.request.Request(
            backend.base_url + "/api/chat", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                piece = obj.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if obj.get("done"):
                    break
    else:  # openai 兼容（LM Studio / llama-server / vLLM）
        body = json.dumps({
            "model": model, "messages": msgs, "stream": True,
            "temperature": params.temperature, "top_p": params.top_p,
            "top_k": params.top_k,
            "repeat_penalty": params.repeat_penalty,
            "seed": params.seed if params.seed >= 0 else None,
            "max_tokens": params.max_tokens}).encode()
        req = urllib.request.Request(
            backend.base_url + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                piece = parse_sse_line(raw.decode("utf-8", "replace"))
                if piece:
                    yield piece


def _demo_reply(messages: list[dict]):
    """演示模式：明确标注，不假装 AI。"""
    last = next((m["content"] for m in reversed(messages)
                 if m.get("role") == "user"), "")
    if len(last) > 80:
        last = last[:80] + "…"
    text = (f"【演示模式】当前没有连接任何本地大模型后端，这不是 AI 回答。\n"
            f"你刚才说的是：「{last}」\n"
            "安装 Ollama 或 llama.cpp 并下载开源模型后，在「后端」里检测连接，"
            "即可真正本地推理。")
    for i in range(0, len(text), 8):
        yield text[i:i + 8]


def chat_once(backend: Backend, model: str, messages: list[dict],
              params: ChatParams | None = None) -> str:
    return "".join(chat_stream(backend, model, messages, params))


# ---------------------------------------------------------------- 知识库
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    toks = [t.lower() for t in _TOKEN_RE.findall(text)]
    # 中文双字组提升召回
    chars = [t for t in toks if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
    toks += [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return toks


@dataclass
class Chunk:
    source: str
    index: int
    text: str
    start: int = 0
    end: int = 0
    file_hash: str = ""


def split_text(text: str, chunk_chars: int = 1000,
               overlap: int = 100) -> list[tuple[int, int, str]]:
    """段落/句界优先切块 + 重叠（学 Open WebUI/AnythingLLM 的 chunk+overlap，
    自写实现）。返回 (start, end, piece)。"""
    chunk_chars = max(100, int(chunk_chars))
    overlap = max(0, min(int(overlap), chunk_chars // 2))
    out, pos, n = [], 0, len(text)
    while pos < n:
        end = min(n, pos + chunk_chars)
        if end < n:
            # 在后半窗口找段落/句界，避免把一句话切两半
            cut = max(text.rfind("\n\n", pos + chunk_chars // 2, end),
                      text.rfind("。", pos + chunk_chars // 2, end),
                      text.rfind("\n", pos + chunk_chars // 2, end))
            if cut > pos:
                end = cut + 1
        piece = text[pos:end].strip()
        if piece:
            out.append((pos, end, piece))
        if end >= n:
            break
        pos = max(pos + 1, end - overlap)
    return out


class KnowledgeBase:
    """本地文件索引 + BM25/TF-IDF 混合检索，带引用。无 embedding 模型时的
    诚实实现：TF-IDF 余弦是词面相似，不是语义向量，不冒充。"""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self._tf: list[Counter] = []
        self._df: Counter = Counter()
        self._avg_len = 0.0
        self.last_index_stats = {}

    def index_paths(self, paths, chunk_chars: int = 1000,
                    overlap: int = 100) -> int:
        """增量索引：文件哈希未变跳过，变了只替换该文件旧片段。"""
        files: list[Path] = []
        for p in paths:
            root = Path(p).expanduser()
            if root.is_file():
                files.append(root)
            elif root.is_dir():
                files += [f for f in root.rglob("*")
                          if f.is_file() and f.suffix.lower() in TEXT_EXTS]
        added = skipped = replaced = 0
        for f in sorted(set(files)):
            try:
                raw = f.read_bytes()
            except OSError:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            src = str(f)
            old = [c for c in self.chunks if c.source == src]
            if old and all(c.file_hash == digest for c in old):
                skipped += 1
                continue
            if old:
                replaced += 1
                self.chunks = [c for c in self.chunks if c.source != src]
            text = raw.decode("utf-8", errors="replace")
            for start, end, piece in split_text(text, chunk_chars, overlap):
                self.chunks.append(Chunk(src, len(self.chunks), piece,
                                         start, end, digest))
                added += 1
        for i, c in enumerate(self.chunks):
            c.index = i
        self._rebuild()
        self.last_index_stats = {"files": len(set(files)), "added_chunks": added,
                                 "skipped_unchanged": skipped,
                                 "replaced_files": replaced,
                                 "total_chunks": len(self.chunks)}
        return added

    def stats(self) -> dict:
        sources = {}
        for c in self.chunks:
            sources[c.source] = sources.get(c.source, 0) + 1
        return {"chunks": len(self.chunks), "sources": len(sources),
                "chars": sum(len(c.text) for c in self.chunks),
                "missing_sources": [s for s in sources
                                    if not Path(s).exists()],
                "per_source": dict(sorted(sources.items()))}

    def remove_source(self, source: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.source != source]
        for i, c in enumerate(self.chunks):
            c.index = i
        self._rebuild()
        return before - len(self.chunks)

    def prune_missing(self) -> list[str]:
        """只清掉源文件已不存在的索引片段（不删任何源文件）。"""
        gone = [s for s in {c.source for c in self.chunks}
                if not Path(s).exists()]
        for src in gone:
            self.remove_source(src)
        return sorted(gone)

    def _rebuild(self):
        self._tf = [Counter(tokenize(c.text)) for c in self.chunks]
        self._df = Counter()
        for tf in self._tf:
            for tok in tf:
                self._df[tok] += 1
        lens = [sum(tf.values()) for tf in self._tf]
        self._avg_len = sum(lens) / len(lens) if lens else 0.0

    def search(self, query: str, top_k: int = 5,
               mode: str = "hybrid") -> list[dict]:
        """mode: bm25 | tfidf | hybrid（BM25 归一 + TF-IDF 余弦融合）。
        学 Open WebUI hybrid search 的融合思路；无 embedding 模型，
        tfidf 是词面余弦不是语义向量，诚实标注。"""
        if mode not in ("bm25", "tfidf", "hybrid"):
            raise ValueError(f"未知检索模式 {mode}（bm25/tfidf/hybrid）")
        if not self.chunks:
            return []
        q = Counter(tokenize(query))
        if not q:
            return []
        n = len(self.chunks)
        def idf(tok):
            return math.log(1 + (n - self._df.get(tok, 0) + 0.5)
                            / (self._df.get(tok, 0) + 0.5))
        qvec = {t: (1 + math.log(c)) * idf(t) for t, c in q.items()}
        qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
        rows = []
        for chunk, tf in zip(self.chunks, self._tf):
            dl = sum(tf.values()) or 1
            bm25 = 0.0
            for tok, qn in q.items():
                if tok not in tf:
                    continue
                f = tf[tok]
                bm25 += qn * idf(tok) * f * 2.2 / (
                    f + 1.2 * (0.25 + 0.75 * dl / (self._avg_len or 1)))
            dot = norm_sq = 0.0
            for tok, f in tf.items():
                w = (1 + math.log(f)) * idf(tok)
                norm_sq += w * w
                if tok in qvec:
                    dot += w * qvec[tok]
            cosine = dot / ((math.sqrt(norm_sq) or 1.0) * qnorm)
            if bm25 > 0 or cosine > 0:
                rows.append([bm25, cosine, chunk])
        if not rows:
            return []
        max_bm25 = max(r[0] for r in rows) or 1.0
        scored = []
        for bm25, cosine, chunk in rows:
            if mode == "bm25":
                score = bm25
            elif mode == "tfidf":
                score = cosine
            else:
                score = 0.6 * (bm25 / max_bm25) + 0.4 * cosine
            scored.append((score, bm25, cosine, chunk))
        scored.sort(key=lambda x: (-x[0], x[3].source, x[3].index))
        return [{"source": c.source, "index": c.index, "text": c.text,
                 "score": round(s_, 4), "bm25": round(b, 3),
                 "tfidf": round(cos, 4), "mode": mode,
                 "start": c.start, "end": c.end}
                for s_, b, cos, c in scored[:max(1, top_k)]]

    def ask_messages(self, question: str, top_k: int = 4) -> tuple[list, list]:
        hits = self.search(question, top_k)
        if not hits:
            return [{"role": "user", "content": question}], hits
        ctx = "\n\n".join(
            f"[{i + 1}] 来源 {h['source']}：\n{h['text']}"
            for i, h in enumerate(hits))
        prompt = (f"根据下面本地资料回答问题，引用时标注 [编号]；"
                  f"资料不足就明说。\n\n{ctx}\n\n问题：{question}")
        return [{"role": "user", "content": prompt}], hits

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(
            [asdict(c) for c in self.chunks], ensure_ascii=False),
            encoding="utf-8")

    @classmethod
    def load(cls, path) -> "KnowledgeBase":
        kb = cls()
        kb.chunks = [Chunk(**{k: d[k] for k in
                              ("source", "index", "text", "start", "end",
                               "file_hash") if k in d})
                     for d in json.loads(Path(path).read_text(encoding="utf-8"))]
        kb._rebuild()
        return kb


# ---------------------------------------------------------------- 历史
class History:
    def __init__(self, path=None):
        self.path = Path(path) if path else \
            Path.home() / ".puppy-ai" / "history.json"
        self.sessions: list[dict] = []
        if self.path.exists():
            try:
                self.sessions = json.loads(
                    self.path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                self.sessions = []

    def add(self, title: str, messages: list[dict]) -> None:
        self.sessions.append({"title": title, "time": time.time(),
                              "messages": messages})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.sessions, ensure_ascii=False),
                             encoding="utf-8")


# ------------------------------------------------- v1.1 抽优点加强
# Ollama 模型库/API、LM Studio 图形化浏览、llama.cpp 精细参数、
# GPT4All 文档问答、vLLM 高吞吐、Jan 隐私、LocalAI 全家桶网关。

ROLE_PRESETS = [
    {"name": "通用助手", "system_prompt": "你是一个有帮助的本地 AI 助手，回答简洁准确。",
     "temperature": 0.7},
    {"name": "编程助手", "system_prompt": "你是资深程序员。先给可运行代码，再简短解释；"
     "指出边界情况，不编造不存在的 API。", "temperature": 0.2},
    {"name": "写作润色", "system_prompt": "你是中文编辑。保留原意，改得通顺有力，"
     "并列出主要改动。", "temperature": 0.8},
    {"name": "翻译", "system_prompt": "你是翻译。只输出译文，中英互译，术语准确。",
     "temperature": 0.3},
    {"name": "严谨分析", "system_prompt": "你是分析师。区分事实、推断与未知，"
     "给出依据和风险，不确定就明说。", "temperature": 0.4},
    {"name": "头脑风暴", "system_prompt": "你是创意伙伴。先发散给多个不同方向，"
     "再挑最可行的展开。", "temperature": 1.0},
]


class PresetStore:
    """角色预设 + 参数预设，存本地 JSON（Jan 式隐私：不出本机）。"""

    def __init__(self, path=None):
        self.path = Path(path) if path else DATA_DIR / "presets.json"
        self.roles: list[dict] = []
        self.params: list[dict] = []
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.roles = data.get("roles", [])
                self.params = data.get("params", [])
            except (ValueError, OSError):
                pass

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(
            {"roles": self.roles, "params": self.params},
            ensure_ascii=False, indent=1), encoding="utf-8")

    def all_roles(self) -> list[dict]:
        custom = {r["name"] for r in self.roles}
        return [r for r in ROLE_PRESETS if r["name"] not in custom] + self.roles

    def get_role(self, name: str) -> dict | None:
        return next((r for r in self.all_roles() if r["name"] == name), None)

    def save_role(self, name: str, system_prompt: str,
                  temperature: float = 0.7) -> dict:
        name = name.strip()
        if not name or not system_prompt.strip():
            raise ValueError("角色名和系统提示词不能为空")
        role = {"name": name, "system_prompt": system_prompt.strip(),
                "temperature": min(2.0, max(0.0, float(temperature)))}
        self.roles = [r for r in self.roles if r["name"] != name] + [role]
        self._save()
        return role

    def save_params(self, name: str, params: ChatParams) -> dict:
        name = name.strip()
        if not name:
            raise ValueError("预设名不能为空")
        entry = {"name": name, "params": params.validated().to_dict()}
        self.params = [p for p in self.params if p["name"] != name] + [entry]
        self._save()
        return entry

    def get_params(self, name: str) -> ChatParams | None:
        hit = next((p for p in self.params if p["name"] == name), None)
        return ChatParams.from_dict(hit["params"]) if hit else None

    def delete(self, kind: str, name: str) -> bool:
        lst = self.roles if kind == "role" else self.params
        before = len(lst)
        lst[:] = [x for x in lst if x["name"] != name]
        if len(lst) != before:
            self._save()
            return True
        return False


def apply_role(params: ChatParams, role: dict) -> ChatParams:
    params.system_prompt = role.get("system_prompt", params.system_prompt)
    if "temperature" in role:
        params.temperature = float(role["temperature"])
    return params.validated()


# ---- 模型下载管理（Ollama pull / LM Studio 浏览的落地版）
def hf_resolve_url(repo: str, filename: str) -> str:
    """Hugging Face 公开模型文件直链。repo 形如 Qwen/Qwen2.5-7B-Instruct-GGUF。"""
    repo = repo.strip().strip("/")
    filename = filename.strip().lstrip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in filename:
        raise ValueError("repo 应为 作者/仓库，filename 不能含 ..")
    return (f"https://huggingface.co/{repo}/resolve/main/"
            f"{urllib.parse.quote(filename)}?download=true")


def search_hf_gguf(query: str, limit: int = 10, timeout: float = 10) -> list[dict]:
    """查 Hugging Face 公开 GGUF 仓库（LM Studio 式浏览；需联网，失败抛错不假装）。"""
    url = ("https://huggingface.co/api/models?search="
           + urllib.parse.quote(query)
           + f"&filter=gguf&limit={int(limit)}&sort=downloads&direction=-1")
    data = _http_json(url, timeout)
    return [{"repo": m.get("id", ""), "downloads": m.get("downloads", 0),
             "likes": m.get("likes", 0)} for m in data]


def list_hf_files(repo: str, timeout: float = 10) -> list[dict]:
    """列 HF 仓库里的 GGUF 文件与大小（有则给）。"""
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo.strip()):
        raise ValueError("repo 应为 作者/仓库")
    data = _http_json(f"https://huggingface.co/api/models/{repo.strip()}",
                      timeout)
    out = []
    for s in data.get("siblings", []):
        name = s.get("rfilename", "")
        if name.lower().endswith(".gguf"):
            out.append({"filename": name, "size": s.get("size", 0)})
    return out


def _safe_filename(url: str, filename: str = "") -> str:
    name = filename or Path(urllib.parse.urlparse(url).path).name
    name = Path(name).name.strip()
    if not name or name in (".", ".."):
        raise ValueError("无法确定下载文件名，请显式指定")
    return name


def download_model(url: str, dest_dir, filename: str = "",
                   sha256: str = "", expected_size: int = 0,
                   progress=None, timeout: float = 60,
                   force: bool = False) -> dict:
    """下载 GGUF：断点续传(.part+Range)、进度回调、SHA256/大小/GGUF 头校验、
    原子改名、不覆盖已有文件。仅 https（本机 http 供测试/局域网）。"""
    parsed = urllib.parse.urlparse(url)
    local = parsed.hostname in ("127.0.0.1", "localhost", "::1")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
        raise ValueError("只允许 https 下载（本机 http 除外），防中间人换模型")
    dest = Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    name = _safe_filename(url, filename)
    target = dest / name
    if target.exists() and not force:
        raise FileExistsError(f"已存在 {target}，不覆盖（force 才覆盖）")
    part = dest / (name + ".part")
    done = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "puppy-ai/1.3"}
    if done:
        headers["Range"] = f"bytes={done}-"
    req = urllib.request.Request(url, headers=headers)
    resumed = False
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if done and getattr(r, "status", 200) == 206:
            resumed = True
            mode = "ab"
            total = done + int(r.headers.get("Content-Length") or 0)
        else:  # 服务器不支持续传则从头来，诚实标注
            done, mode = 0, "wb"
            total = int(r.headers.get("Content-Length") or 0)
        with open(part, mode) as f:
            while True:
                chunk = r.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    size = part.stat().st_size
    if expected_size and size != expected_size:
        raise IOError(f"大小校验失败：期望 {expected_size}，实际 {size}"
                      "（.part 保留，可续传重试）")
    if total and size != total:
        raise IOError(f"下载不完整：{size}/{total}（.part 保留，可续传）")
    digest = hashlib.sha256()
    with open(part, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    got = digest.hexdigest()
    if sha256 and got.lower() != sha256.strip().lower():
        raise IOError(f"SHA256 校验失败：期望 {sha256}，实际 {got}"
                      "（.part 保留，未改名）")
    if name.lower().endswith(".gguf"):
        with open(part, "rb") as f:
            if f.read(4) != b"GGUF":
                raise IOError("文件头不是 GGUF，拒绝当模型安装（.part 保留）")
    os.replace(part, target)
    return {"path": str(target), "size": size, "sha256": got,
            "resumed": resumed}



# ---- 下载队列（学 LM Studio/Ollama 的排队下载；顺序执行、失败不拖垮队列）
class DownloadQueue:
    """持久化下载队列：add/list/remove/run。只删队列记录，不删已下文件。
    run 顺序执行 pending 项，单项失败标 failed 并继续下一项。"""

    def __init__(self, path=None):
        self.path = Path(path) if path else DATA_DIR / "download-queue.json"
        self.items: list[dict] = []
        if self.path.exists():
            try:
                self.items = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.items = []

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.items, ensure_ascii=False,
                                        indent=1), encoding="utf-8")

    def add(self, url: str, dest_dir, filename: str = "",
            sha256: str = "") -> dict:
        if not str(url).startswith(("https://", "http://127.0.0.1",
                                    "http://localhost")):
            raise ValueError("队列只接受 https 直链（本机 http 除外）")
        for it in self.items:
            if (it["url"] == url and it["dest_dir"] == str(dest_dir)
                    and it["status"] == "pending"):
                return {**it, "deduped": True}
        item = {"id": hashlib.sha1(
                    f"{url}{time.time()}".encode()).hexdigest()[:8],
                "url": url, "dest_dir": str(dest_dir), "filename": filename,
                "sha256": sha256, "status": "pending", "attempts": 0,
                "error": "", "result": None,
                "added_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.items.append(item)
        self._save()
        return item

    def list(self, status: str = "") -> list[dict]:
        return [dict(i) for i in self.items
                if not status or i["status"] == status]

    def remove(self, item_id: str) -> dict:
        """只移除队列记录，绝不删除已下载文件。"""
        for i, it in enumerate(self.items):
            if it["id"] == item_id:
                gone = self.items.pop(i)
                self._save()
                return gone
        raise KeyError(f"队列里没有 {item_id}")

    def run(self, downloader=None, progress=None, limit: int = 0) -> list[dict]:
        downloader = downloader or download_model
        done = []
        for it in self.items:
            if it["status"] != "pending":
                continue
            if limit and len(done) >= limit:
                break
            it["attempts"] += 1
            it["status"] = "running"
            self._save()
            try:
                it["result"] = downloader(
                    it["url"], it["dest_dir"], filename=it["filename"],
                    sha256=it["sha256"], progress=progress)
                it["status"], it["error"] = "done", ""
            except Exception as e:  # 单项失败隔离，继续下一项
                it["status"], it["error"] = "failed", str(e)
            self._save()
            done.append(dict(it))
        return done

    def retry_failed(self) -> int:
        n = 0
        for it in self.items:
            if it["status"] == "failed":
                it["status"] = "pending"
                n += 1
        if n:
            self._save()
        return n


# ---- 多模型对比（LM Studio 并排对比 + vLLM 式并发）
def compare_models(backend: Backend, models: list[str], prompt: str,
                   params: ChatParams | None = None,
                   concurrent: bool = True) -> list[dict]:
    """同一问题问多个模型，逐个计时/字数，单模型失败不拖垮整组。"""
    params = params or ChatParams()

    def one(model):
        start = time.time()
        try:
            text = chat_once(backend, model,
                             [{"role": "user", "content": prompt}], params)
            secs = max(time.time() - start, 1e-6)
            return {"model": model, "ok": True, "text": text,
                    "seconds": round(secs, 3), "chars": len(text),
                    # 太快（如演示模式）算字/秒没意义，诚实给 0
                    "chars_per_sec": round(len(text) / secs, 1)
                    if secs >= 0.1 else 0.0}
        except Exception as e:  # noqa: BLE001 - 对比时隔离失败
            return {"model": model, "ok": False, "error": str(e),
                    "seconds": round(time.time() - start, 3),
                    "chars": 0, "chars_per_sec": 0.0}

    models = [m for m in models if m]
    if concurrent and len(models) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(models))) as pool:
            return list(pool.map(one, models))
    return [one(m) for m in models]


# ---- 对话导出
def export_conversation(messages: list[dict], path, fmt: str = "",
                        title: str = "小狗 AI 对话") -> str:
    """导出 md/txt/json。fmt 缺省按扩展名。"""
    path = Path(path).expanduser()
    fmt = (fmt or path.suffix.lstrip(".") or "md").lower()
    if fmt not in ("md", "txt", "json"):
        raise ValueError("只支持 md/txt/json 导出")
    path.parent.mkdir(parents=True, exist_ok=True)
    names = {"user": "你", "assistant": "小狗 AI", "system": "系统"}
    if fmt == "json":
        text = json.dumps({"title": title, "version": VERSION,
                           "messages": messages},
                          ensure_ascii=False, indent=1)
    elif fmt == "md":
        lines = [f"# {title}", ""]
        for m in messages:
            lines += [f"## {names.get(m.get('role'), m.get('role'))}", "",
                      str(m.get("content", "")), ""]
        text = "\n".join(lines)
    else:
        text = "\n\n".join(
            f"{names.get(m.get('role'), m.get('role'))}："
            f"{m.get('content', '')}" for m in messages) + "\n"
    path.write_text(text, encoding="utf-8")
    return str(path)


def privacy_report() -> dict:
    """Jan 式隐私自检：数据位置与联网行为明说。"""
    return {
        "data_dir": str(DATA_DIR),
        "telemetry": "无",
        "account": "无",
        "network": "仅：你主动下载模型/搜索 HF、连接本机后端；"
                   "推理在本机后端完成，对话不出本机",
        "history": str(DATA_DIR / "history.json"),
        "presets": str(DATA_DIR / "presets.json"),
    }


# ---------------------------------------------------------------- API 服务
def make_api_server(backend: Backend, model: str = "puppy-ai",
                    host: str = "127.0.0.1", port: int = 8766,
                    params: ChatParams | None = None) -> ThreadingHTTPServer:
    """OpenAI 兼容接口：/v1/models、/v1/chat/completions（流式+非流式）。"""
    params = params or ChatParams()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 静默
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/health", "/"):
                self._json({"status": "ok", "backend": backend.kind,
                            "demo": backend.kind == "demo"})
            elif self.path == "/v1/models":
                ids = backend.models or [model]
                self._json({"object": "list", "data": [
                    {"id": i, "object": "model", "owned_by": "puppy-ai"}
                    for i in ids]})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._json({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._json({"error": "bad json"}, 400)
                return
            messages = req.get("messages", [])
            use_model = req.get("model") or model
            p = ChatParams(
                temperature=float(req.get("temperature", params.temperature)),
                top_p=float(req.get("top_p", params.top_p)),
                max_tokens=int(req.get("max_tokens", params.max_tokens)),
                context=params.context,
                system_prompt="" if any(m.get("role") == "system"
                                       for m in messages)
                else params.system_prompt)
            try:
                if req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for piece in chat_stream(backend, use_model, messages, p):
                        chunk = {"id": "chatcmpl-puppy", "object":
                                 "chat.completion.chunk", "model": use_model,
                                 "choices": [{"index": 0, "delta":
                                              {"content": piece},
                                              "finish_reason": None}]}
                        self.wfile.write(
                            f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                            .encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    text = chat_once(backend, use_model, messages, p)
                    self._json({
                        "id": "chatcmpl-puppy", "object": "chat.completion",
                        "model": use_model,
                        "choices": [{"index": 0, "message": {
                            "role": "assistant", "content": text},
                            "finish_reason": "stop"}]})
            except Exception as e:  # noqa: BLE001
                try:
                    self._json({"error": f"后端错误：{e}"}, 502)
                except Exception:  # noqa: BLE001
                    pass

    return ThreadingHTTPServer((host, port), Handler)


def serve_api(backend: Backend, model: str = "puppy-ai",
              host: str = "127.0.0.1", port: int = 8766) -> None:
    server = make_api_server(backend, model, host, port)
    print(f"小狗 AI API: http://{host}:{port}/v1 （后端 {backend.kind}"
          f"{'，演示模式' if backend.kind == 'demo' else ''}）Ctrl+C 停止")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
