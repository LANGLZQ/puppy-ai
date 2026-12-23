"""跨会话持久记忆库（v1.4 新增，助手五C组独立模块）。

对标 claude-mem / Mem0 / Zep / Letta 的机制（只学思路，自写实现，
未复制任何代码）：分类记忆（事实/偏好/决策/事件）、重要性评分、
遗忘曲线衰减、关键词+同义扩展召回、记忆注入提示词拼装（带 token
预算与出处 id）、导入导出、隐私删除（<private> 内容拒绝入库、
按类/按词/全部删除需确认）。

诚实标注：召回是词面（中文 bigram + 英文词 + 内置同义词扩展），
不是语义向量；没有 embedding 模型时不冒充语义理解。
纯标准库，数据本地 JSON 原子写。
用法: python -m aicore.memory --help
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, sys, time
from pathlib import Path

CATEGORIES = {"fact": "事实", "preference": "偏好", "decision": "决策", "event": "事件"}
# 内置同义扩展（自写小表）：召回时双向扩展，缓解词面不匹配
SYNONYMS = [("喜欢", "偏好", "爱"), ("讨厌", "不喜欢", "厌恶"), ("决定", "决策", "选定"),
            ("工作", "职业", "上班"), ("住在", "居住", "家在"), ("名字", "叫", "姓名"),
            ("电脑", "计算机", "pc"), ("手机", "电话"), ("学习", "学", "课程"),
            ("项目", "工程", "软件"), ("每天", "每日", "天天"), ("重要", "关键", "优先")]
_SYN = {}
for grp in SYNONYMS:
    for w in grp:
        _SYN.setdefault(w, set()).update(x for x in grp if x != w)
STOP = set("的了是在和与或也都就而及把被让给对从到这那一个有没不很会要想说请帮我你他她它我们你们他们什么怎么为什么吗呢吧啊".split()) | {"the", "a", "an", "is", "are", "to", "of", "and", "or", "in", "on", "for", "i", "you", "my", "me"}
PRIVATE_RE = re.compile(r"<private>.*?</private>", re.S | re.I)
SECRET_HINTS = ("password", "密码", "api_key", "apikey", "secret", "token=", "sk-")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    toks = re.findall(r"[a-z0-9_][a-z0-9_\-\.]*", text)
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        toks += [run[i:i + 2] for i in range(len(run) - 1)] or [run]
        toks += [c for c in run if c not in STOP]
    return [t for t in toks if t not in STOP and len(t) > 0]


def expand(tokens):
    out = dict.fromkeys(tokens)
    for t in tokens:
        for s in _SYN.get(t, ()):  # 同义词以 0.6 权重计入（见 recall）
            out.setdefault(s, None)
    return list(out)


def score_importance(text: str, category: str, explicit=None) -> float:
    """重要性 0~1：显式值优先；否则按类别基线+强调词+长度启发式。"""
    if explicit is not None:
        return max(0.0, min(1.0, float(explicit)))
    base = {"decision": .8, "preference": .7, "fact": .6, "event": .45}[category]
    if any(w in text for w in ("记住", "重要", "千万", "永远", "不要", "必须", "always", "never", "important")):
        base += .15
    if any(w in text for w in ("可能", "也许", "暂时", "maybe")):
        base -= .15
    return round(max(.05, min(1.0, base + min(.05, len(text) / 4000))), 3)


def decay(importance: float, age_days: float, half_life_days: float = 90.0, access_count: int = 0) -> float:
    """遗忘曲线：指数衰减，半衰期随被召回次数拉长（复习强化）。"""
    hl = half_life_days * (1 + 0.5 * min(access_count, 10))
    return importance * math.pow(0.5, max(0.0, age_days) / hl)


class MemoryStore:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("PUPPY_AI_MEMORY", Path.home() / ".puppy-ai" / "memory.json"))
        self.items: list[dict] = []
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.items = data.get("items", []) if isinstance(data, dict) else []
            except (ValueError, OSError):
                self.items = []

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "items": self.items}, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def add(self, text, category="fact", importance=None, tags=None, source="manual", now=None):
        text = (text or "").strip()
        if not text:
            raise ValueError("记忆内容不能为空")
        if category not in CATEGORIES:
            raise ValueError(f"类别须为 {list(CATEGORIES)} 之一")
        cleaned = PRIVATE_RE.sub("", text).strip()
        if not cleaned:
            return {"stored": False, "reason": "内容全在 <private> 内，按隐私规则不入库"}
        if any(h in cleaned.lower() for h in SECRET_HINTS):
            return {"stored": False, "reason": "疑似含密钥/密码，拒绝入库（隐私保护）"}
        now = time.time() if now is None else now
        mid = hashlib.sha1((category + cleaned).encode()).hexdigest()[:12]
        for it in self.items:  # 去重：同内容强化而非重复堆
            if it["id"] == mid:
                it["access_count"] += 1; it["updated_at"] = now; self.save()
                return {"stored": True, "id": mid, "dedup": True}
        item = {"id": mid, "text": cleaned, "category": category,
                "importance": score_importance(cleaned, category, importance),
                "tags": list(tags or []), "source": source,
                "created_at": now, "updated_at": now, "access_count": 0}
        self.items.append(item); self.save()
        return {"stored": True, "id": mid, "dedup": False, "importance": item["importance"]}

    def recall(self, query, limit=5, category=None, now=None, min_score=0.0, touch=True):
        """词面+同义扩展召回，融合重要性与遗忘衰减。返回带分项分的结果。"""
        now = time.time() if now is None else now
        qtoks = tokenize(query)
        if not qtoks:
            return []
        expanded = set(expand(qtoks))
        results = []
        for it in self.items:
            if category and it["category"] != category:
                continue
            itoks = set(tokenize(it["text"] + " " + " ".join(it.get("tags", []))))
            exact = len(set(qtoks) & itoks)
            syn = len((expanded - set(qtoks)) & itoks)
            if exact == 0 and syn == 0:
                continue
            relevance = (exact + 0.6 * syn) / max(1, len(set(qtoks)))
            age_days = (now - it["updated_at"]) / 86400
            eff = decay(it["importance"], age_days, access_count=it.get("access_count", 0))
            score = relevance * (0.5 + 0.5 * eff)
            if score < min_score:
                continue
            results.append({**it, "score": round(score, 4), "relevance": round(relevance, 4),
                            "effective_importance": round(eff, 4), "age_days": round(age_days, 2)})
        results.sort(key=lambda r: -r["score"])
        results = results[:limit]
        if touch and results:  # 召回即复习：强化记忆
            ids = {r["id"] for r in results}
            for it in self.items:
                if it["id"] in ids:
                    it["access_count"] += 1
            self.save()
        return results

    def build_prompt(self, query, max_chars=1200, limit=8, now=None):
        """拼装记忆注入提示词：渐进披露——先给紧凑条目+出处 id，超预算截断并明示。"""
        hits = self.recall(query, limit=limit, now=now)
        lines, used, dropped = [], 0, 0
        for h in hits:
            line = f"- [{CATEGORIES[h['category']]}#{h['id']}] {h['text']}"
            if used + len(line) > max_chars:
                dropped += 1; continue
            lines.append(line); used += len(line)
        if not lines:
            return {"prompt": "", "used": 0, "dropped": dropped, "note": "无相关记忆，不注入（不编造）"}
        head = "以下是与当前问题相关的长期记忆（来自本地记忆库，可按 #id 溯源）：\n"
        note = f"共注入 {len(lines)} 条" + (f"，因字数预算省略 {dropped} 条" if dropped else "")
        return {"prompt": head + "\n".join(lines), "used": len(lines), "dropped": dropped, "note": note}

    def prune(self, threshold=0.05, now=None, dry_run=False):
        """清理衰减到阈值以下的记忆（遗忘）。dry_run 只报告。"""
        now = time.time() if now is None else now
        keep, gone = [], []
        for it in self.items:
            eff = decay(it["importance"], (now - it["updated_at"]) / 86400, access_count=it.get("access_count", 0))
            (gone if eff < threshold else keep).append(it)
        if not dry_run:
            self.items = keep; self.save()
        return {"removed": len(gone), "ids": [g["id"] for g in gone], "dry_run": dry_run}

    def delete(self, mid=None, category=None, contains=None, all_=False, confirm=False):
        if not confirm:
            raise ValueError("隐私删除需 confirm=True / --yes 二次确认")
        before = len(self.items)
        if all_:
            self.items = []
        elif mid:
            self.items = [i for i in self.items if i["id"] != mid]
        elif category:
            self.items = [i for i in self.items if i["category"] != category]
        elif contains:
            self.items = [i for i in self.items if contains not in i["text"]]
        else:
            raise ValueError("须指定 id/类别/关键词/全部")
        self.save()
        return {"deleted": before - len(self.items)}

    def export(self, path):
        Path(path).write_text(json.dumps({"version": 1, "items": self.items}, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"exported": len(self.items), "path": str(path)}

    def import_(self, path, merge=True):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        incoming = data.get("items", []) if isinstance(data, dict) else data
        if not merge:
            self.items = []
        have = {i["id"] for i in self.items}; added = skipped = 0
        for it in incoming:
            if not isinstance(it, dict) or not it.get("text") or it.get("category") not in CATEGORIES:
                skipped += 1; continue
            it.setdefault("id", hashlib.sha1((it["category"] + it["text"]).encode()).hexdigest()[:12])
            if it["id"] in have:
                skipped += 1; continue
            it.setdefault("importance", .6); it.setdefault("tags", []); it.setdefault("source", "import")
            it.setdefault("created_at", time.time()); it.setdefault("updated_at", it["created_at"])
            it.setdefault("access_count", 0)
            self.items.append(it); have.add(it["id"]); added += 1
        self.save()
        return {"added": added, "skipped": skipped}

    def stats(self, now=None):
        now = time.time() if now is None else now
        by = {}
        for it in self.items:
            by[it["category"]] = by.get(it["category"], 0) + 1
        fading = sum(1 for it in self.items
                     if decay(it["importance"], (now - it["updated_at"]) / 86400, access_count=it.get("access_count", 0)) < 0.1)
        return {"total": len(self.items), "by_category": by, "fading": fading, "path": str(self.path)}


def launch_gui(store=None):  # 中文小窗：添加/召回/统计（tkinter 懒加载）
    import tkinter as tk
    from tkinter import messagebox, ttk
    store = store or MemoryStore()
    root = tk.Tk(); root.title("小狗 AI · 记忆库"); root.geometry("640x460")
    top = ttk.Frame(root, padding=8); top.pack(fill="x")
    ttk.Label(top, text="记住：").pack(side="left")
    entry = ttk.Entry(top); entry.pack(side="left", fill="x", expand=True)
    cat = ttk.Combobox(top, values=list(CATEGORIES), width=10); cat.set("fact"); cat.pack(side="left", padx=4)
    out = tk.Text(root, wrap="word"); out.pack(fill="both", expand=True, padx=8, pady=8)
    def show(s): out.delete("1.0", "end"); out.insert("end", s)
    def do_add():
        r = store.add(entry.get(), cat.get()); show(str(r)); entry.delete(0, "end")
    def do_recall():
        hits = store.recall(entry.get() or "记忆", limit=10)
        show("\n".join(f"[{CATEGORIES[h['category']]}#{h['id']}] {h['text']}（分{h['score']}）" for h in hits) or "无相关记忆")
    ttk.Button(top, text="存入", command=do_add).pack(side="left")
    ttk.Button(top, text="召回", command=do_recall).pack(side="left", padx=4)
    ttk.Button(top, text="统计", command=lambda: show(str(store.stats()))).pack(side="left")
    show("词面+同义扩展召回（非语义向量）。<private>…</private> 内容不会入库。")
    root.mainloop()


def main(argv=None):
    p = argparse.ArgumentParser(prog="aicore.memory", description="小狗AI记忆库（跨会话持久记忆）")
    p.add_argument("--db", help="记忆库 JSON 路径")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="存一条记忆"); a.add_argument("text"); a.add_argument("--category", default="fact", choices=list(CATEGORIES)); a.add_argument("--importance", type=float); a.add_argument("--tags", default="")
    r = sub.add_parser("recall", help="召回相关记忆"); r.add_argument("query"); r.add_argument("--limit", type=int, default=5); r.add_argument("--category", choices=list(CATEGORIES))
    pr = sub.add_parser("prompt", help="拼装记忆注入提示词"); pr.add_argument("query"); pr.add_argument("--max-chars", type=int, default=1200)
    sub.add_parser("stats", help="统计")
    pu = sub.add_parser("prune", help="清理已遗忘记忆"); pu.add_argument("--threshold", type=float, default=0.05); pu.add_argument("--dry-run", action="store_true")
    d = sub.add_parser("delete", help="隐私删除（需 --yes）"); d.add_argument("--id"); d.add_argument("--category", choices=list(CATEGORIES)); d.add_argument("--contains"); d.add_argument("--all", action="store_true"); d.add_argument("--yes", action="store_true")
    e = sub.add_parser("export", help="导出"); e.add_argument("path")
    i = sub.add_parser("import", help="导入（合并去重）"); i.add_argument("path")
    sub.add_parser("gui", help="图形界面")
    args = p.parse_args(argv)
    store = MemoryStore(args.db)
    try:
        if args.cmd == "add":
            print(json.dumps(store.add(args.text, args.category, args.importance, [t for t in args.tags.split(",") if t]), ensure_ascii=False))
        elif args.cmd == "recall":
            for h in store.recall(args.query, args.limit, args.category):
                print(f"[{CATEGORIES[h['category']]}#{h['id']}] {h['text']}  分={h['score']} 相关={h['relevance']} 有效重要性={h['effective_importance']}")
        elif args.cmd == "prompt":
            res = store.build_prompt(args.query, args.max_chars); print(res["prompt"] or "（无相关记忆）"); print("#", res["note"], file=sys.stderr)
        elif args.cmd == "stats": print(json.dumps(store.stats(), ensure_ascii=False))
        elif args.cmd == "prune": print(json.dumps(store.prune(args.threshold, dry_run=args.dry_run), ensure_ascii=False))
        elif args.cmd == "delete": print(json.dumps(store.delete(args.id, args.category, args.contains, args.all, args.yes), ensure_ascii=False))
        elif args.cmd == "export": print(json.dumps(store.export(args.path), ensure_ascii=False))
        elif args.cmd == "import": print(json.dumps(store.import_(args.path), ensure_ascii=False))
        elif args.cmd == "gui": launch_gui(store)
    except (ValueError, OSError) as e:
        print(f"错误：{e}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
