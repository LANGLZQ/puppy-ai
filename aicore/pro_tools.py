"""小狗 AI 专业工具箱（2026-12-23 助手四轮，独立模块）。

四件真功能，只学竞品公开机制、自写实现，无广告/无遥测/纯标准库：
1. 硬件适配估算（学 LM Studio/Jan 的 Fits 徽章与 VRAM 计算器思路）：
   权重+KV cache+开销分账、可用内存比例、量化推荐、带宽速度上限估算。
   诚实：估算不是实测，KV 在未给层数时为启发式。
2. Ollama embedding 语义检索（学 Open WebUI/AnythingLLM/Ollama /api/embed）：
   批量嵌入、nomic 前缀、模型一致性守卫、余弦检索、RRF 融合、
   增量索引（哈希去重）。后端不可达诚实报错，不冒充语义。
3. 结构化输出校验（学 OpenAI/Ollama structured outputs 思路）：
   从模型文本提取 JSON、JSON Schema 子集校验（带路径报错）、
   生成 Ollama format / OpenAI response_format 载荷。
   诚实：本模块做事后校验，不做约束解码，不保证模型一定输出合法。
4. 安全只读工具调用（学 LangGraph/CrewAI 的 tool node 思路）：
   计算器(AST 白名单)/文本统计/受限目录读文件/列目录/文本搜索，
   参数按 schema 校验、路径穿越与符号链接逃逸拒绝、无 shell/无写操作。
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------- 硬件适配
# bits-per-weight 近似值（GGUF 常见量化，含少量高精度层的影响，约数）
QUANT_BPW = {
    "F16": 16.0, "Q8_0": 8.5, "Q6_K": 6.6, "Q5_K_M": 5.7, "Q5_K_S": 5.5,
    "Q4_K_M": 4.9, "Q4_K_S": 4.6, "Q4_0": 4.5, "Q3_K_M": 3.9,
    "Q3_K_S": 3.5, "Q2_K": 3.0,
}
_QUANT_QUALITY = list(QUANT_BPW)  # 由高到低


def _norm_quant(q: str) -> str:
    q = (q or "Q4_K_M").strip().upper().replace("-", "_")
    if q not in QUANT_BPW:
        raise ValueError(f"未知量化 {q}，可选：{'/'.join(QUANT_BPW)}")
    return q


def estimate_fit(params_b: float, quant: str = "Q4_K_M", context: int = 8192,
                 memory_gb: float | None = None, unified: bool = False,
                 bandwidth_gbs: float | None = None,
                 layers: int | None = None, kv_heads: int | None = None,
                 head_dim: int | None = None, kv_bytes: int = 2) -> dict:
    """估算模型占用与适配结论。memory_gb 为显存或统一内存总量。"""
    if params_b <= 0:
        raise ValueError("参数量须为正数（单位 B）")
    if context <= 0:
        raise ValueError("上下文须为正数")
    quant = _norm_quant(quant)
    weights = params_b * QUANT_BPW[quant] / 8.0
    if layers and kv_heads and head_dim:
        kv = 2 * layers * kv_heads * head_dim * context * kv_bytes / 1e9
        kv_how = "精确公式 2×层数×KV头×头维×上下文×字节"
    else:
        kv = max(0.05, params_b * 0.12) * context / 8192.0
        kv_how = "启发式估算（给 --layers/--kv-heads/--head-dim 可精确算）"
    overhead = 0.6 + 0.05 * (weights + kv)
    total = weights + kv + overhead
    out = {
        "params_b": params_b, "quant": quant, "context": context,
        "weights_gb": round(weights, 2), "kv_cache_gb": round(kv, 2),
        "kv_how": kv_how, "overhead_gb": round(overhead, 2),
        "total_gb": round(total, 2),
        "honesty": "估算值：实际占用随架构/运行时/批大小变化，下模型前留余量。",
    }
    if memory_gb:
        if memory_gb <= 0:
            raise ValueError("内存/显存须为正数（GB）")
        usable_ratio = 0.75 if unified else 0.90
        usable = memory_gb * usable_ratio
        ratio = total / usable
        if ratio <= 0.70:
            verdict, label = "perfect", "宽裕（Fits）"
        elif ratio <= 1.0:
            verdict, label = "fits", "能跑（Fits）"
        elif ratio <= 1.30:
            verdict, label = "spill", "勉强/溢出到系统内存，会明显变慢（May be slow）"
        else:
            verdict, label = "wont_fit", "跑不动（Won't fit），换更小模型或更低量化"
        out.update({"memory_gb": memory_gb, "unified": unified,
                    "usable_gb": round(usable, 2),
                    "usage_ratio": round(ratio, 3),
                    "verdict": verdict, "verdict_label": label})
        # 推荐：在该内存下质量最高的能跑量化
        rec = None
        for q in _QUANT_QUALITY:
            w = params_b * QUANT_BPW[q] / 8.0
            if w + kv + 0.6 + 0.05 * (w + kv) <= usable:
                rec = q
                break
        out["recommended_quant"] = rec
    if bandwidth_gbs:
        if bandwidth_gbs <= 0:
            raise ValueError("带宽须为正数（GB/s）")
        ceiling = bandwidth_gbs / max(weights + kv, 0.01)
        out["speed_est_tokens_s"] = [round(ceiling * 0.5, 1),
                                     round(ceiling * 0.75, 1)]
        out["speed_honesty"] = "带宽上限的 50%~75% 估算，非实测；提示处理速度未建模。"
    return out


def catalog_fit(memory_gb: float, context: int = 8192, use: str = "",
                unified: bool = False, top: int = 10) -> list[dict]:
    """用内置模型目录，按你的内存筛能跑的模型（参数大者优先）。"""
    from .catalog import catalog_filter
    rows = []
    for m in catalog_filter(use=use):
        if "向量嵌入" in m.get("uses", []):
            continue
        fit = estimate_fit(m["params_b"], "Q4_K_M", context, memory_gb,
                           unified=unified)
        rows.append({"name": m["name"], "params_b": m["params_b"],
                     "uses": m["uses"], "license": m["license"],
                     "total_gb": fit["total_gb"], "verdict": fit["verdict"],
                     "verdict_label": fit["verdict_label"]})
    ok = [r for r in rows if r["verdict"] in ("perfect", "fits")]
    ok.sort(key=lambda r: -r["params_b"])
    return ok[:top]


# ---------------------------------------------------------------- embedding
class EmbedError(RuntimeError):
    pass


class OllamaEmbedder:
    """Ollama /api/embed 批量嵌入；旧版 /api/embeddings 自动回退。"""

    def __init__(self, base_url: str = "http://127.0.0.1:11434",
                 model: str = "nomic-embed-text", timeout: float = 60):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise EmbedError(f"Ollama {path} 返回 HTTP {e.code}："
                             f"{e.read().decode('utf-8', 'replace')[:200]}") from e
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            raise EmbedError(
                f"连不上 Ollama（{self.base_url}）：{e}。"
                f"先启动 Ollama 并 ollama pull {self.model}；"
                "没有后端时本功能不可用，不假装语义检索。") from e

    def _prefix(self, texts: list[str], kind: str) -> list[str]:
        # nomic-embed-text 训练时带任务前缀，漏了会悄悄掉召回质量
        if "nomic-embed" in self.model:
            p = "search_query: " if kind == "query" else "search_document: "
            return [p + t for t in texts]
        return texts

    def embed(self, texts: list[str], kind: str = "document") -> list[list[float]]:
        if not texts:
            return []
        inputs = self._prefix([str(t) for t in texts], kind)
        try:
            data = self._post("/api/embed",
                              {"model": self.model, "input": inputs})
            vecs = data.get("embeddings")
            if not isinstance(vecs, list) or len(vecs) != len(inputs):
                raise EmbedError(f"/api/embed 返回异常：{str(data)[:200]}")
            return [[float(x) for x in v] for v in vecs]
        except EmbedError as e:
            if "HTTP 404" not in str(e):
                raise
        # 旧版 Ollama：/api/embeddings 单条
        vecs = []
        for t in inputs:
            data = self._post("/api/embeddings",
                              {"model": self.model, "prompt": t})
            v = data.get("embedding")
            if not isinstance(v, list) or not v:
                raise EmbedError(f"/api/embeddings 返回异常：{str(data)[:200]}")
            vecs.append([float(x) for x in v])
        return vecs


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion：把多路排名（如 BM25+向量）融合成一路。"""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return [{"id": d, "rrf": round(s, 6)}
            for d, s in sorted(scores.items(), key=lambda x: -x[1])]


_TEXT_EXTS = {".txt", ".md", ".py", ".js", ".ts", ".json", ".csv", ".log",
              ".rst", ".html", ".xml", ".yaml", ".yml", ".toml", ".ini"}


def chunk_text(text: str, chunk_chars: int = 800, overlap: int = 80) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 1 <= chunk_chars:
            buf = f"{buf}\n{p}" if buf else p
        else:
            if buf:
                chunks.append(buf)
            while len(p) > chunk_chars:  # 超长段落硬切，带重叠
                chunks.append(p[:chunk_chars])
                p = p[max(1, chunk_chars - overlap):]
            buf = p
    if buf:
        chunks.append(buf)
    return chunks


class VectorStore:
    """JSON 向量库：模型一致性守卫（混模型向量不可比，拒绝混存）。"""

    def __init__(self, path, model: str = ""):
        self.path = Path(path)
        self.model = model
        self.dim = 0
        self.items: list[dict] = []
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.model = data.get("model", model)
            self.dim = data.get("dim", 0)
            self.items = data.get("items", [])
            if model and self.model and model != self.model:
                raise EmbedError(
                    f"向量库是用 {self.model} 建的，不能混用 {model} 的向量"
                    "（坐标系不同）；换 --store 文件或删库重建。")

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(
            {"model": self.model, "dim": self.dim, "items": self.items},
            ensure_ascii=False), encoding="utf-8")

    def add(self, texts: list[str], sources: list[str],
            vectors: list[list[float]], model: str) -> dict:
        if self.model and model != self.model:
            raise EmbedError(f"模型不一致：库={self.model}，新={model}")
        self.model = model
        seen = {it["hash"] for it in self.items}
        added = skipped = 0
        for text, src, vec in zip(texts, sources, vectors):
            h = hashlib.sha256(f"{src}\0{text}".encode("utf-8")).hexdigest()
            if h in seen:
                skipped += 1
                continue
            if self.dim and len(vec) != self.dim:
                raise EmbedError(f"向量维度不一致：库={self.dim}，新={len(vec)}")
            self.dim = len(vec)
            seen.add(h)
            self.items.append({"id": h[:12], "hash": h, "source": src,
                               "text": text, "vector": vec})
            added += 1
        return {"added": added, "skipped_unchanged": skipped,
                "total": len(self.items)}

    def search_vector(self, qvec: list[float], top: int = 5,
                      min_score: float = 0.0) -> list[dict]:
        hits = [{"id": it["id"], "source": it["source"], "text": it["text"],
                 "score": round(cosine(qvec, it["vector"]), 4)}
                for it in self.items]
        hits = [h for h in hits if h["score"] >= min_score]
        hits.sort(key=lambda h: -h["score"])
        return hits[:top]

    def stats(self) -> dict:
        per: dict[str, int] = {}
        for it in self.items:
            per[it["source"]] = per.get(it["source"], 0) + 1
        return {"model": self.model, "dim": self.dim,
                "chunks": len(self.items), "sources": len(per),
                "per_source": per}


def embed_index(paths, store_path, embedder: OllamaEmbedder,
                chunk_chars: int = 800) -> dict:
    store = VectorStore(store_path, model=embedder.model)
    texts, sources = [], []
    files = 0
    for raw in paths:
        p = Path(raw).expanduser()
        targets = ([p] if p.is_file() else
                   sorted(x for x in p.rglob("*")
                          if x.is_file() and x.suffix.lower() in _TEXT_EXTS)
                   if p.is_dir() else [])
        if not targets:
            raise EmbedError(f"找不到可索引的文本文件：{raw}")
        for f in targets:
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            files += 1
            for c in chunk_text(text, chunk_chars):
                texts.append(c)
                sources.append(str(f))
    # 先按哈希过滤已存片段，省得重复调 embedding
    seen = {it["hash"] for it in store.items}
    fresh = [(t, s) for t, s in zip(texts, sources)
             if hashlib.sha256(f"{s}\0{t}".encode("utf-8")).hexdigest()
             not in seen]
    vecs = embedder.embed([t for t, _ in fresh]) if fresh else []
    result = store.add([t for t, _ in fresh], [s for _, s in fresh],
                       vecs, embedder.model)
    result["skipped_unchanged"] += len(texts) - len(fresh)
    result["files"] = files
    store.save()
    return result


# ---------------------------------------------------------------- 结构化输出
def extract_json(text: str):
    """从模型输出里提取 JSON：整段→代码围栏→首个平衡括号块。"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("文本为空，提取不到 JSON")
    candidates = [text.strip()]
    candidates += [m.group(1).strip() for m in
                   re.finditer(r"```(?:json)?\s*(.*?)```", text, re.S)]
    for cand in candidates:
        try:
            return json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            pass
    # 扫描首个平衡的 {...} 或 [...]（尊重字符串与转义）
    for start, ch in enumerate(text):
        if ch not in "{[":
            continue
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c in "{[":
                depth += 1
            elif c in "}]":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except (json.JSONDecodeError, ValueError):
                        break
    raise ValueError("文本里找不到合法 JSON（模型可能没按要求输出）")


_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool,
          "null": type(None)}


def validate_schema(data, schema: dict, path: str = "$") -> list[str]:
    """JSON Schema 子集校验，返回带路径的错误列表（空=合法）。"""
    errors: list[str] = []
    if not isinstance(schema, dict):
        return [f"{path}: schema 不是对象"]
    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: 值 {data!r} 不在枚举 {schema['enum']} 内")
    t = schema.get("type")
    if t:
        if t == "number":
            ok = isinstance(data, (int, float)) and not isinstance(data, bool)
        elif t == "integer":
            ok = isinstance(data, int) and not isinstance(data, bool)
        elif t in _TYPES:
            ok = isinstance(data, _TYPES[t])
            if t == "object" and isinstance(data, bool):
                ok = False
        else:
            return errors + [f"{path}: 不支持的 schema type {t}"]
        if not ok:
            return errors + [f"{path}: 期望 {t}，实际 {type(data).__name__}"]
    if isinstance(data, dict):
        for req in schema.get("required", []):
            if req not in data:
                errors.append(f"{path}.{req}: 缺少必填字段")
        props = schema.get("properties", {})
        for key, val in data.items():
            if key in props:
                errors += validate_schema(val, props[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}.{key}: 不允许的额外字段")
    if isinstance(data, list):
        if "minItems" in schema and len(data) < schema["minItems"]:
            errors.append(f"{path}: 至少 {schema['minItems']} 项，实际 {len(data)}")
        if "maxItems" in schema and len(data) > schema["maxItems"]:
            errors.append(f"{path}: 至多 {schema['maxItems']} 项，实际 {len(data)}")
        if isinstance(schema.get("items"), dict):
            for i, val in enumerate(data):
                errors += validate_schema(val, schema["items"], f"{path}[{i}]")
    if isinstance(data, str):
        if "minLength" in schema and len(data) < schema["minLength"]:
            errors.append(f"{path}: 长度至少 {schema['minLength']}")
        if "maxLength" in schema and len(data) > schema["maxLength"]:
            errors.append(f"{path}: 长度至多 {schema['maxLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], data):
            errors.append(f"{path}: 不匹配 pattern {schema['pattern']}")
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            errors.append(f"{path}: 小于 minimum {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            errors.append(f"{path}: 大于 maximum {schema['maximum']}")
    return errors


def structured_payload(schema: dict, style: str = "ollama",
                       name: str = "result") -> dict:
    """生成请求载荷片段：ollama 用 format，OpenAI 兼容用 response_format。"""
    if style == "ollama":
        return {"format": schema}
    if style == "openai":
        return {"response_format": {"type": "json_schema", "json_schema": {
            "name": name, "strict": True, "schema": schema}}}
    raise ValueError("style 只能是 ollama 或 openai")


# ---------------------------------------------------------------- 安全工具
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "calc", "description": "安全算术计算（+ - * / // % ** 与括号）",
        "parameters": {"type": "object", "required": ["expression"],
                       "additionalProperties": False, "properties": {
                           "expression": {"type": "string",
                                          "maxLength": 200}}}}},
    {"type": "function", "function": {
        "name": "text_stats", "description": "统计文本字数/行数/词数",
        "parameters": {"type": "object", "required": ["text"],
                       "additionalProperties": False, "properties": {
                           "text": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "read_text", "description": "读受限目录内的文本文件（只读，限大小）",
        "parameters": {"type": "object", "required": ["path"],
                       "additionalProperties": False, "properties": {
                           "path": {"type": "string"},
                           "max_chars": {"type": "integer",
                                         "minimum": 1, "maximum": 200000}}}}},
    {"type": "function", "function": {
        "name": "list_dir", "description": "列受限目录内条目（只读）",
        "parameters": {"type": "object", "additionalProperties": False,
                       "properties": {"path": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "search_text", "description": "在受限目录文本文件里搜关键词",
        "parameters": {"type": "object", "required": ["query"],
                       "additionalProperties": False, "properties": {
                           "query": {"type": "string", "minLength": 1},
                           "max_hits": {"type": "integer",
                                        "minimum": 1, "maximum": 100}}}}},
]
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _safe_calc(expr: str):
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("指数过大，拒绝计算")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"不允许的表达式成分：{type(node).__name__}"
                         "（只支持数字与 + - * / // % ** 括号）")
    return ev(ast.parse(expr, mode="eval"))


def _within_root(root: Path, rel: str) -> Path:
    root = root.expanduser().resolve()
    target = (root / rel).resolve()  # resolve 后查包含关系，防 ../ 与符号链接逃逸
    if target != root and root not in target.parents:
        raise ValueError(f"路径逃出受限目录，拒绝：{rel}")
    return target


def execute_tool(name: str, args: dict, root=".") -> dict:
    """执行只读工具；未知工具/参数不合法/越界一律拒绝并说明。"""
    schema = next((t["function"] for t in TOOL_SCHEMAS
                   if t["function"]["name"] == name), None)
    if schema is None:
        return {"ok": False, "tool": name,
                "error": f"未知工具 {name}，可用："
                         + "/".join(t["function"]["name"] for t in TOOL_SCHEMAS)}
    if not isinstance(args, dict):
        return {"ok": False, "tool": name, "error": "参数必须是 JSON 对象"}
    errs = validate_schema(args, schema["parameters"])
    if errs:
        return {"ok": False, "tool": name, "error": "参数不合法：" + "；".join(errs)}
    root_p = Path(root)
    try:
        if name == "calc":
            result = {"expression": args["expression"],
                      "value": _safe_calc(args["expression"])}
        elif name == "text_stats":
            text = args["text"]
            result = {"chars": len(text), "lines": text.count("\n") + 1
                      if text else 0, "words": len(text.split()),
                      "cjk_chars": len(re.findall(r"[一-鿿]", text))}
        elif name == "read_text":
            f = _within_root(root_p, args["path"])
            if not f.is_file():
                raise ValueError(f"不是文件：{args['path']}")
            if f.stat().st_size > 5_000_000:
                raise ValueError("文件超过 5MB，拒绝整读（先切分或搜索）")
            raw = f.read_bytes()
            if b"\x00" in raw[:4096]:
                raise ValueError("疑似二进制文件，拒绝按文本读")
            text = raw.decode("utf-8", errors="replace")
            limit = args.get("max_chars", 20000)
            result = {"path": args["path"], "chars": len(text),
                      "truncated": len(text) > limit, "text": text[:limit]}
        elif name == "list_dir":
            d = _within_root(root_p, args.get("path", "."))
            if not d.is_dir():
                raise ValueError(f"不是目录：{args.get('path', '.')}")
            entries = [{"name": e.name, "dir": e.is_dir(),
                        "size": e.stat().st_size if e.is_file() else None}
                       for e in sorted(d.iterdir(), key=lambda x: x.name)[:500]]
            result = {"path": args.get("path", "."), "entries": entries}
        elif name == "search_text":
            base = _within_root(root_p, ".")
            hits, cap = [], args.get("max_hits", 20)
            for f in sorted(base.rglob("*")):
                if len(hits) >= cap:
                    break
                if not f.is_file() or f.suffix.lower() not in _TEXT_EXTS \
                        or f.stat().st_size > 2_000_000:
                    continue
                # 跳过符号链接逃逸文件
                try:
                    _within_root(root_p, str(f.relative_to(base.resolve())))
                except ValueError:
                    continue
                for i, line in enumerate(
                        f.read_text(encoding="utf-8", errors="ignore")
                        .splitlines(), 1):
                    if args["query"] in line:
                        hits.append({"file": str(f.relative_to(base)),
                                     "line": i, "text": line.strip()[:200]})
                        if len(hits) >= cap:
                            break
            result = {"query": args["query"], "hits": hits}
        else:  # pragma: no cover
            return {"ok": False, "tool": name, "error": "未实现"}
    except (ValueError, ZeroDivisionError, SyntaxError, OSError) as e:
        return {"ok": False, "tool": name, "error": str(e)}
    return {"ok": True, "tool": name, "result": result}


def parse_tool_call(obj) -> tuple[str, dict]:
    """解析 {name,arguments} 或 OpenAI {function:{name,arguments}} 格式。"""
    if isinstance(obj, str):
        obj = extract_json(obj)
    if not isinstance(obj, dict):
        raise ValueError("工具调用必须是 JSON 对象")
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
    name = fn.get("name")
    args = fn.get("arguments", fn.get("args", {}))
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    if not name or not isinstance(args, dict):
        raise ValueError("工具调用缺少 name 或 arguments 不是对象")
    return str(name), args


# ---------------------------------------------------------------- CLI / GUI
def _print_json(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def run_gui() -> int:  # pragma: no cover - 需桌面环境
    import tkinter as tk
    from tkinter import messagebox, ttk
    win = tk.Tk()
    win.title("小狗 AI · 硬件适配估算")
    fields = {}
    for i, (key, label, default) in enumerate([
            ("params", "参数量 (B)", "7"), ("quant", "量化", "Q4_K_M"),
            ("context", "上下文", "8192"), ("memory", "显存/内存 (GB)", "16"),
            ("bandwidth", "带宽 GB/s（可空）", "")]):
        ttk.Label(win, text=label).grid(row=i, column=0, sticky="e", padx=6, pady=3)
        e = ttk.Entry(win)
        e.insert(0, default)
        e.grid(row=i, column=1, padx=6, pady=3)
        fields[key] = e
    out = tk.Text(win, width=64, height=14)
    out.grid(row=6, column=0, columnspan=2, padx=6, pady=6)

    def go():
        try:
            bw = fields["bandwidth"].get().strip()
            r = estimate_fit(float(fields["params"].get()),
                             fields["quant"].get(),
                             int(fields["context"].get()),
                             float(fields["memory"].get()),
                             bandwidth_gbs=float(bw) if bw else None)
        except ValueError as e:
            messagebox.showerror("输入有误", str(e))
            return
        out.delete("1.0", "end")
        out.insert("1.0", json.dumps(r, ensure_ascii=False, indent=1))

    ttk.Button(win, text="估算", command=go).grid(row=5, column=0,
                                                 columnspan=2, pady=4)
    win.mainloop()
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="puppy-ai pro",
                                 description="小狗 AI 专业工具箱")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("fit", help="硬件适配估算（权重+KV+开销）")
    p.add_argument("--params", type=float, required=True, help="参数量 B")
    p.add_argument("--quant", default="Q4_K_M")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--memory", type=float, default=None, help="显存/内存 GB")
    p.add_argument("--unified", action="store_true", help="统一内存（Mac 等）")
    p.add_argument("--bandwidth", type=float, default=None, help="内存带宽 GB/s")
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--kv-heads", type=int, default=None)
    p.add_argument("--head-dim", type=int, default=None)

    p = sub.add_parser("fit-catalog", help="按内存从模型目录筛能跑的")
    p.add_argument("--memory", type=float, required=True)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--use", default="")
    p.add_argument("--unified", action="store_true")
    p.add_argument("--top", type=int, default=10)

    for name, help_ in [("embed-index", "embedding 语义索引（Ollama）"),
                        ("embed-search", "embedding 语义检索"),
                        ("embed-stats", "向量库统计")]:
        p = sub.add_parser(name, help=help_)
        if name == "embed-index":
            p.add_argument("paths", nargs="+")
        if name == "embed-search":
            p.add_argument("query")
            p.add_argument("--top", type=int, default=5)
        p.add_argument("--store", default=str(
            Path.home() / ".puppy-ai" / "vectors.json"))
        p.add_argument("--model", default="nomic-embed-text")
        p.add_argument("--base-url", default="http://127.0.0.1:11434")

    p = sub.add_parser("json-check", help="提取模型输出 JSON 并按 schema 校验")
    p.add_argument("source", help="文本，或 @文件路径")
    p.add_argument("--schema", default="", help="JSON Schema 文件路径")
    p = sub.add_parser("json-payload", help="生成结构化输出请求载荷")
    p.add_argument("schema", help="JSON Schema 文件路径")
    p.add_argument("--style", choices=["ollama", "openai"], default="ollama")

    sub.add_parser("tools", help="列安全只读工具及其 schema")
    p = sub.add_parser("tool-call", help="执行一次工具调用 JSON")
    p.add_argument("call", help='如 {"name":"calc","arguments":{"expression":"1+2"}}')
    p.add_argument("--root", default=".", help="文件类工具的受限目录")
    p.add_argument("--audit", default="", help="审计日志 JSONL 路径（可选）")
    sub.add_parser("gui", help="硬件适配估算小窗口")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "fit":
            _print_json(estimate_fit(
                args.params, args.quant, args.context, args.memory,
                unified=args.unified, bandwidth_gbs=args.bandwidth,
                layers=args.layers, kv_heads=args.kv_heads,
                head_dim=args.head_dim))
        elif args.cmd == "fit-catalog":
            rows = catalog_fit(args.memory, args.context, args.use,
                               args.unified, args.top)
            if not rows:
                print("目录里没有这个内存能跑的模型，试试更小参数/量化。")
                return 1
            for r in rows:
                print(f"{r['name']:24} {r['params_b']}B 约{r['total_gb']}GB "
                      f"{r['verdict_label']} {'/'.join(r['uses'])} "
                      f"许可证:{r['license']}")
        elif args.cmd == "embed-index":
            emb = OllamaEmbedder(args.base_url, args.model)
            r = embed_index(args.paths, args.store, emb)
            print(f"新增 {r['added']} 片段，跳过未变 {r['skipped_unchanged']}，"
                  f"共 {r['total']} 片段（{r['files']} 个文件，模型 {args.model}）")
        elif args.cmd == "embed-search":
            store = VectorStore(args.store, model=args.model)
            if not store.items:
                print("向量库为空，先 embed-index 索引文件。")
                return 1
            emb = OllamaEmbedder(args.base_url, args.model)
            qvec = emb.embed([args.query], kind="query")[0]
            for h in store.search_vector(qvec, args.top):
                print(f"[{h['score']}] {h['source']}\n{h['text'][:200]}\n")
        elif args.cmd == "embed-stats":
            _print_json(VectorStore(args.store).stats())
        elif args.cmd == "json-check":
            text = (Path(args.source[1:]).read_text(encoding="utf-8")
                    if args.source.startswith("@") else args.source)
            data = extract_json(text)
            if args.schema:
                schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
                errs = validate_schema(data, schema)
                if errs:
                    print("JSON 合法但不符合 schema：")
                    for e in errs:
                        print(" -", e)
                    return 1
                print("JSON 合法且符合 schema：")
            _print_json(data)
        elif args.cmd == "json-payload":
            schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
            _print_json(structured_payload(schema, args.style))
        elif args.cmd == "tools":
            _print_json(TOOL_SCHEMAS)
        elif args.cmd == "tool-call":
            name, targs = parse_tool_call(args.call)
            result = execute_tool(name, targs, root=args.root)
            if args.audit:
                with open(args.audit, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"tool": name, "args": targs,
                                        "ok": result["ok"]},
                                       ensure_ascii=False) + "\n")
            _print_json(result)
            return 0 if result["ok"] else 1
        elif args.cmd == "gui":
            return run_gui()
        else:
            ap.print_help()
            return 2
    except (ValueError, EmbedError, OSError) as e:
        print(f"失败：{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
