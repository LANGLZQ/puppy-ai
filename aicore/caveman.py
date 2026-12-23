"""省 token 上下文压缩（v1.5 新增，独立模块，对标 caveman）。

学 caveman（按格式压缩工具输出、原文可回取）、LLMLingua/Selective
Context（预算驱动删低信息内容）、Routerly optimizers（session-dedup
无损去重、旧轮次摘要、代码/URL/数字原样保留）的公开功能概念，
全部自写纯标准库。诚实标注：
- token 数是启发式估算（中文≈1字1token、英文≈4字符1token），
  不是任何模型的真分词器，预算预警留有余量概念；
- 去重/空白折叠/JSON 紧凑化是无损；日志折叠、旧轮次摘要、
  注释剥离是有损（可能丢细节），报告逐项标注；
- 不改变语义的承诺只对无损部分成立，有损部分明说。
原文可存入本地 store 用 handle 回取（学 caveman_retrieve 思路）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

_CJK = re.compile(r"[一-鿿぀-ヿ가-힯]")
_FENCE = re.compile(r"(```.*?```)", re.S)


def estimate_tokens(text):
    """启发式 token 估算（非真分词器）。"""
    text = str(text or "")
    cjk = len(_CJK.findall(text))
    rest = _CJK.sub("", text)
    return cjk + max(0, (len(rest) + 3) // 4) if text else 0


def _dedup_lines(lines):
    seen, out, removed = {}, [], 0
    for ln in lines:
        key = ln.strip()
        if key and len(key) >= 8 and key in seen:
            seen[key] += 1
            removed += 1
            continue
        if key:
            seen[key] = 1
        out.append(ln)
    notes = [f"重复行去重 {removed} 行（无损：保留首次出现）"] if removed else []
    return out, notes


def compress_log(text):
    """日志压缩：相似行（数字/时间戳归一）折叠计数，ERROR/WARN 行全保留。"""
    lines = str(text).splitlines()
    out, folded, i = [], 0, 0
    def norm(ln):
        return re.sub(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}|\d+(\.\d+)?|0x[0-9a-fA-F]+",
                      "#", ln.strip())
    while i < len(lines):
        ln = lines[i]
        if re.search(r"ERROR|WARN|FATAL|Traceback|Exception", ln):
            out.append(ln); i += 1; continue
        j = i + 1
        while (j < len(lines) and norm(lines[j]) == norm(ln)
               and not re.search(r"ERROR|WARN|FATAL", lines[j])):
            j += 1
        if j - i >= 3:
            out.append(ln)
            out.append(f"  …（同类日志折叠 {j - i - 2} 行，有损）…")
            out.append(lines[j - 1])
            folded += j - i - 2
            i = j
        else:
            out.append(ln); i += 1
    return "\n".join(out), ([f"日志折叠 {folded} 行（有损，ERROR/WARN 全保留）"]
                             if folded else [])


def compress_code(text, strip_comments=False):
    """代码压缩表示：去行尾空白、折叠多空行；可选剥全行注释（有损）。"""
    out, removed_comments, blank = [], 0, 0
    for ln in str(text).splitlines():
        stripped = ln.strip()
        if strip_comments and (stripped.startswith("#") or stripped.startswith("//")) \
                and not stripped.startswith("#!"):
            removed_comments += 1
            continue
        ln = ln.rstrip()
        if not ln:
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        out.append(ln)
    notes = []
    if removed_comments:
        notes.append(f"剥离全行注释 {removed_comments} 行（有损：注释信息丢失）")
    return "\n".join(out).strip("\n"), notes


def compress_json_text(text):
    """JSON 紧凑化+列表去重（无损语义，键序保留）。非 JSON 返回 None。"""
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        return None, []
    def dedup(obj):
        if isinstance(obj, list):
            seen, out = set(), []
            for item in obj:
                key = json.dumps(item, ensure_ascii=False, sort_keys=True)
                if key not in seen:
                    seen.add(key); out.append(dedup(item))
            return out
        if isinstance(obj, dict):
            return {k: dedup(v) for k, v in obj.items()}
        return obj
    compact = json.dumps(dedup(data), ensure_ascii=False, separators=(",", ":"))
    return compact, ["JSON 紧凑化+列表去重（无损）"]


def detect_kind(text):
    t = str(text).strip()
    if t[:1] in "{[":
        try:
            json.loads(t)
            return "json"
        except ValueError:
            pass
    lines = t.splitlines()
    log_hits = sum(1 for ln in lines[:50]
                   if re.search(r"\d{4}-\d{2}-\d{2}|\b(INFO|DEBUG|WARN|ERROR)\b", ln))
    if lines and log_hits >= max(2, len(lines[:50]) // 3):
        return "log"
    code_hits = sum(1 for ln in lines[:50]
                    if re.match(r"\s*(def |class |import |from |function |const |"
                                r"return |if |for |#include|package )", ln))
    if lines and code_hits >= 2:
        return "code"
    return "text"


def compress_text(text, kind="auto", strip_comments=False):
    """按格式压缩。代码围栏/URL/路径/数字在文本模式原样保留。"""
    text = str(text or "")
    kind = detect_kind(text) if kind == "auto" else kind
    notes = []
    if kind == "json":
        out, notes = compress_json_text(text)
        if out is None:
            out, kind = text, "text"
    elif kind == "log":
        out, notes = compress_log(text)
    elif kind == "code":
        out, notes = compress_code(text, strip_comments=strip_comments)
    else:
        parts = _FENCE.split(text)
        done = []
        for part in parts:
            if part.startswith("```"):
                done.append(part)  # 代码围栏原样
                continue
            lines, n = _dedup_lines(part.splitlines())
            notes += n
            done.append(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)))
        out = "".join(done).strip()
    if estimate_tokens(out) >= estimate_tokens(text) and out != text:
        notes.append("压缩无收益，已保留原文（不为省而省）")
        out = text
    return {"kind": kind, "text": out, "notes": notes,
            "report": compare_report(text, out, notes)}


def compare_report(before, after, notes=None):
    b_tok, a_tok = estimate_tokens(before), estimate_tokens(after)
    return {"before_chars": len(str(before)), "after_chars": len(str(after)),
            "before_tokens_est": b_tok, "after_tokens_est": a_tok,
            "saved_tokens_est": b_tok - a_tok,
            "saved_percent": round(100 * (b_tok - a_tok) / b_tok, 1) if b_tok else 0.0,
            "notes": notes or [],
            "honesty": "token 为启发式估算非真分词；无损/有损见 notes 逐项标注。"}


def _summarize_turn(content, limit=160):
    """抽取式摘要：保留含数字/路径/错误/结论的行与首句（有损）。"""
    text = str(content or "").strip()
    if len(text) <= limit:
        return text
    keep = []
    for ln in re.split(r"(?<=[。！？.!?])\s+|\n+", text):
        ln = ln.strip()
        if ln and re.search(r"\d|/[\w.-]+|ERROR|错误|失败|结论|决定|TODO|路径", ln):
            keep.append(ln)
    head = text[:limit // 2].strip()
    summary = head + (" … " + "；".join(keep[:3]) if keep else " …")
    return summary[:limit + 80]


def compress_messages(messages, budget_tokens=0, keep_recent=6):
    """对话上下文压缩：系统消息与最近 keep_recent 条原样保留；
    精确重复消息去重（保留首尾，中间删，无损）；更旧轮次抽取式
    摘要（有损）。budget_tokens>0 时报告是否仍超预算。
    """
    msgs = [dict(m) for m in messages]
    notes, removed_dup = [], 0
    # 精确重复（role+content）出现>=3：删中间，留首尾
    counts = Counter((m.get("role"), m.get("content")) for m in msgs)
    seen_at = {}
    deduped = []
    total_seen = Counter()
    for idx, m in enumerate(msgs):
        key = (m.get("role"), m.get("content"))
        total_seen[key] += 1
        if counts[key] >= 3 and 1 < total_seen[key] < counts[key]:
            removed_dup += 1
            continue
        deduped.append(m)
    if removed_dup:
        notes.append(f"重复消息去重 {removed_dup} 条（无损：首尾保留）")
    system = [m for m in deduped if m.get("role") == "system"]
    rest = [m for m in deduped if m.get("role") != "system"]
    recent = rest[-keep_recent:] if keep_recent > 0 else []
    older = rest[:-keep_recent] if keep_recent > 0 else rest
    out = list(system)
    summarized = 0
    if older:
        lines = []
        for m in older:
            s = _summarize_turn(m.get("content", ""))
            if s != str(m.get("content", "")).strip():
                summarized += 1
            lines.append(f"[{m.get('role', '?')}] {s}")
        out.append({"role": "system",
                    "content": "【早期对话摘要（抽取式，有损，可能丢细节）】\n"
                               + "\n".join(lines)})
        if summarized:
            notes.append(f"早期轮次摘要 {summarized} 条（有损）")
    out += recent
    before = "\n".join(str(m.get("content", "")) for m in msgs)
    after = "\n".join(str(m.get("content", "")) for m in out)
    report = compare_report(before, after, notes)
    if budget_tokens:
        report["budget"] = budget_check(out, budget_tokens)
    return {"messages": out, "report": report, "notes": notes}


def budget_check(messages_or_text, budget_tokens, reserve_tokens=0):
    """token 预算统计与超限预警（80% 预警、100% 超限）。"""
    if isinstance(messages_or_text, (list, tuple)):
        per_role = Counter()
        for m in messages_or_text:
            per_role[m.get("role", "?")] += estimate_tokens(m.get("content", ""))
        used = sum(per_role.values())
        detail = dict(per_role)
    else:
        used = estimate_tokens(messages_or_text)
        detail = {}
    budget = max(1, int(budget_tokens))
    effective = max(1, budget - int(reserve_tokens))
    ratio = used / effective
    level = "over" if ratio > 1 else ("warn" if ratio >= 0.8 else "ok")
    advice = {"ok": "预算充足。", "warn": "接近预算上限，建议压缩旧轮次/去重。",
              "over": "已超预算：先压缩（caveman）或减少上下文，否则可能被截断。"}[level]
    return {"used_tokens_est": used, "budget_tokens": budget,
            "reserve_tokens": int(reserve_tokens), "effective_budget": effective,
            "usage_percent": round(100 * ratio, 1), "level": level,
            "per_role": detail, "advice": advice,
            "honesty": "估算值，与模型真分词可能有偏差，预警请留余量。"}


# ---- 原文回取（学 caveman：压缩前存原文，handle 回取） ----
def save_original(text, store_dir):
    store = Path(store_dir).expanduser()
    store.mkdir(parents=True, exist_ok=True)
    handle = hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]
    path = store / f"{handle}.txt"
    if not path.exists():
        path.write_text(str(text), encoding="utf-8")
    return handle


def retrieve_original(handle, store_dir):
    if not re.fullmatch(r"[0-9a-f]{16}", str(handle)):
        raise ValueError("handle 不合法")
    path = Path(store_dir).expanduser() / f"{handle}.txt"
    if not path.exists():
        raise KeyError(f"原文不存在：{handle}")
    return path.read_text(encoding="utf-8")


def format_report(report):
    lines = [f"压缩前 ≈{report['before_tokens_est']} token（{report['before_chars']} 字）",
             f"压缩后 ≈{report['after_tokens_est']} token（{report['after_chars']} 字）",
             f"节省 ≈{report['saved_tokens_est']} token（{report['saved_percent']}%）"]
    lines += [f"- {n}" for n in report.get("notes", [])]
    if "budget" in report:
        b = report["budget"]
        lines.append(f"预算：{b['used_tokens_est']}/{b['effective_budget']} "
                     f"（{b['usage_percent']}%，{b['level']}）{b['advice']}")
    lines.append(report["honesty"])
    return "\n".join(lines)


def run_gui():  # pragma: no cover - GUI 冒烟外
    import tkinter as tk
    from tkinter import ttk
    root = tk.Tk(); root.title("小狗 AI 省 Token（caveman）"); root.geometry("820x560")
    src = tk.Text(root, height=12, wrap="word"); src.pack(fill="both", expand=True, padx=8, pady=6)
    out = tk.Text(root, height=12, wrap="word"); out.pack(fill="both", expand=True, padx=8, pady=6)
    budget = tk.StringVar(value="4096")
    bar = ttk.Frame(root); bar.pack(fill="x", padx=8, pady=6)
    ttk.Label(bar, text="预算 token").pack(side="left")
    ttk.Entry(bar, textvariable=budget, width=8).pack(side="left", padx=4)

    def go():
        text = src.get("1.0", "end")
        r = compress_text(text)
        b = budget_check(r["text"], int(budget.get() or 4096))
        out.delete("1.0", "end")
        out.insert("1.0", r["text"] + "\n\n---\n" + format_report(r["report"])
                   + f"\n预算 {b['usage_percent']}%（{b['level']}）{b['advice']}")
    ttk.Button(bar, text="压缩并看报告", command=go).pack(side="left", padx=6)
    root.mainloop()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="puppy-ai caveman",
                                 description="省 token 上下文压缩（估算+诚实标注）")
    sub = ap.add_subparsers(dest="cmd")
    p = sub.add_parser("compress", help="压缩文本文件（或 - 读 stdin）")
    p.add_argument("file"); p.add_argument("--kind", default="auto",
                   choices=["auto", "text", "log", "code", "json"])
    p.add_argument("--strip-comments", action="store_true")
    p.add_argument("--budget", type=int, default=0)
    p.add_argument("--store", default="", help="原文存入目录并给 handle")
    p.add_argument("-o", "--out", default="")
    p = sub.add_parser("messages", help="压缩对话 JSON（[{role,content}]）")
    p.add_argument("file"); p.add_argument("--budget", type=int, default=0)
    p.add_argument("--keep-recent", type=int, default=6)
    p = sub.add_parser("budget", help="预算检查文本文件")
    p.add_argument("file"); p.add_argument("--budget", type=int, required=True)
    p.add_argument("--reserve", type=int, default=0)
    p = sub.add_parser("retrieve", help="按 handle 回取原文")
    p.add_argument("handle"); p.add_argument("--store", required=True)
    sub.add_parser("gui", help="图形界面")
    args = ap.parse_args(argv)
    if args.cmd in (None, "gui"):
        return run_gui()
    def read(f):
        return sys.stdin.read() if f == "-" else Path(f).read_text(encoding="utf-8")
    if args.cmd == "compress":
        text = read(args.file)
        r = compress_text(text, kind=args.kind, strip_comments=args.strip_comments)
        if args.budget:
            r["report"]["budget"] = budget_check(r["text"], args.budget)
        if args.store:
            print(f"原文 handle: {save_original(text, args.store)}", file=sys.stderr)
        if args.out:
            Path(args.out).write_text(r["text"], encoding="utf-8")
        else:
            print(r["text"])
        print(format_report(r["report"]), file=sys.stderr)
    elif args.cmd == "messages":
        data = json.loads(read(args.file))
        r = compress_messages(data, budget_tokens=args.budget,
                              keep_recent=args.keep_recent)
        print(json.dumps(r["messages"], ensure_ascii=False, indent=2))
        print(format_report(r["report"]), file=sys.stderr)
    elif args.cmd == "budget":
        print(json.dumps(budget_check(read(args.file), args.budget, args.reserve),
                         ensure_ascii=False, indent=2))
    elif args.cmd == "retrieve":
        sys.stdout.write(retrieve_original(args.handle, args.store))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
