"""小狗 AI 命令行。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import (VERSION, Backend, ChatParams, KnowledgeBase, PresetStore,
                   apply_role, chat_stream, compare_models,
                   default_model_dirs, detect_backends, download_model,
                   export_conversation, hf_resolve_url, list_hf_files,
                   privacy_report, scan_models, search_hf_gguf, serve_api)

KB_PATH = Path.home() / ".puppy-ai" / "kb.json"


def _pick_backend(args) -> Backend:
    if getattr(args, "demo", False):
        return Backend("demo", "", "演示模式")
    if getattr(args, "base_url", None):
        kind = "ollama" if "11434" in args.base_url else "openai"
        return Backend(kind, args.base_url, "自定义后端", available=True)
    for b in detect_backends():
        if b.available:
            return b
    print("未检测到 Ollama/LM Studio/llama.cpp 后端，进入演示模式"
          "（明确标注，不假装 AI）。", file=sys.stderr)
    return Backend("demo", "", "演示模式")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="puppy-ai", description="小狗 AI 本地大模型运行器")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("scan", help="扫描本地模型文件")
    p.add_argument("dirs", nargs="*", help="目录（默认常见模型目录）")

    sub.add_parser("backends", help="检测已装后端")

    p = sub.add_parser("chat", help="聊天（流式）")
    p.add_argument("prompt")
    p.add_argument("--model", default="")
    p.add_argument("--base-url")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--system", default="你是一个有帮助的本地 AI 助手。")
    p.add_argument("--role", default="", help="角色预设名")
    p.add_argument("--preset", default="", help="参数预设名")
    p.add_argument("--export", default="", help="对话导出到文件 md/txt/json")

    p = sub.add_parser("search-hf", help="搜索 Hugging Face 公开 GGUF 仓库")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=10)

    p = sub.add_parser("hf-files", help="列 HF 仓库的 GGUF 文件")
    p.add_argument("repo")

    p = sub.add_parser("download", help="下载模型（断点续传+校验）")
    p.add_argument("source", help="https 直链，或 HF 仓库 作者/仓库")
    p.add_argument("--file", default="", help="HF 仓库内文件名")
    p.add_argument("--dir", default=str(Path.home() / "models"))
    p.add_argument("--sha256", default="")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("roles", help="角色预设列表/保存")
    p.add_argument("--save", default="", help="保存角色名")
    p.add_argument("--system", default="")
    p.add_argument("--temperature", type=float, default=0.7)

    p = sub.add_parser("presets", help="参数预设列表/保存")
    p.add_argument("--save", default="")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=1024)

    p = sub.add_parser("compare", help="多模型对比同一问题")
    p.add_argument("prompt")
    p.add_argument("--models", required=True, help="逗号分隔模型名")
    p.add_argument("--base-url")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--role", default="")

    sub.add_parser("privacy", help="隐私自检")

    p = sub.add_parser("kb-index", help="索引本地文件到知识库")
    p.add_argument("paths", nargs="+")

    p = sub.add_parser("kb-search", help="知识库检索")
    p.add_argument("query")
    p.add_argument("--top", type=int, default=5)

    p = sub.add_parser("kb-ask", help="知识库问答（带引用）")
    p.add_argument("question")
    p.add_argument("--model", default="")
    p.add_argument("--base-url")
    p.add_argument("--demo", action="store_true")

    p = sub.add_parser("serve", help="启动 OpenAI 兼容 API")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--model", default="puppy-ai")
    p.add_argument("--base-url")
    p.add_argument("--demo", action="store_true")

    sub.add_parser("gui", help="图形界面")
    sub.add_parser("version", help="版本")
    args = ap.parse_args(argv)

    if args.cmd in (None, "gui"):
        from .gui import run_gui
        run_gui()
        return 0
    if args.cmd == "version":
        print(f"小狗 AI v{VERSION}")
        return 0
    if args.cmd == "scan":
        models = scan_models(args.dirs or default_model_dirs())
        if not models:
            print("没找到模型文件。把下载的 GGUF 放进 ~/models 再扫，"
                  "或用 Ollama 拉模型。")
            return 0
        for m in models:
            print(f"{m.name}  {m.size_gb}GB  {m.fmt} {m.quant} {m.params} "
                  f"{m.arch} ctx={m.context or '?'}  {m.path}")
        return 0
    if args.cmd == "backends":
        for b in detect_backends():
            print(f"{b.name} {b.base_url} "
                  f"{'可用' if b.available else '不可用'} {b.detail} "
                  f"{b.models}")
        return 0
    if args.cmd == "search-hf":
        for r in search_hf_gguf(args.query, args.limit):
            print(f"{r['repo']}  下载{r['downloads']}  赞{r['likes']}")
        return 0
    if args.cmd == "hf-files":
        for f in list_hf_files(args.repo):
            print(f"{f['filename']}  {f['size'] / 1e9:.2f}GB")
        return 0
    if args.cmd == "download":
        url = args.source
        if not url.startswith("http"):
            if not args.file:
                print("HF 仓库下载需 --file 指定 GGUF 文件名"
                      "（先 hf-files 看清单）")
                return 1
            url = hf_resolve_url(url, args.file)

        def prog(done, total):
            pct = f"{done * 100 // total}%" if total else f"{done}B"
            print(f"\r下载中 {pct} {done / 1e9:.2f}GB", end="", flush=True)

        result = download_model(url, args.dir, sha256=args.sha256,
                                progress=prog, force=args.force)
        print(f"\n完成 {result['path']} {result['size'] / 1e9:.2f}GB "
              f"sha256={result['sha256']}"
              f"{'（断点续传）' if result['resumed'] else ''}")
        return 0
    if args.cmd == "roles":
        store = PresetStore()
        if args.save:
            store.save_role(args.save, args.system, args.temperature)
            print(f"已保存角色 {args.save}")
        else:
            for r in store.all_roles():
                print(f"{r['name']}  温度{r['temperature']}  "
                      f"{r['system_prompt'][:50]}")
        return 0
    if args.cmd == "presets":
        store = PresetStore()
        if args.save:
            store.save_params(args.save, ChatParams(
                temperature=args.temperature, top_p=args.top_p,
                top_k=args.top_k, context=args.context,
                max_tokens=args.max_tokens))
            print(f"已保存参数预设 {args.save}")
        else:
            for p in store.params:
                print(p["name"], p["params"])
            if not store.params:
                print("暂无参数预设，用 presets --save 名字 保存")
        return 0
    if args.cmd == "compare":
        backend = _pick_backend(args)
        params = ChatParams()
        if args.role:
            role = PresetStore().get_role(args.role)
            if role:
                apply_role(params, role)
        for r in compare_models(backend,
                                [m.strip() for m in args.models.split(",")],
                                args.prompt, params):
            print(f"\n=== {r['model']} "
                  f"{r['seconds']}s {r['chars']}字 "
                  f"{r['chars_per_sec']}字/秒 ===")
            print(r.get("text") or f"[失败] {r.get('error')}")
        return 0
    if args.cmd == "privacy":
        for k, v in privacy_report().items():
            print(f"{k}: {v}")
        return 0
    if args.cmd == "chat":
        backend = _pick_backend(args)
        model = args.model or (backend.models[0] if backend.models else "demo")
        store = PresetStore()
        params = (store.get_params(args.preset) if args.preset else None) \
            or ChatParams(temperature=args.temperature,
                          system_prompt=args.system)
        if args.role:
            role = store.get_role(args.role)
            if not role:
                print(f"没有角色 {args.role}，先 roles 看清单")
                return 1
            apply_role(params, role)
        messages = [{"role": "user", "content": args.prompt}]
        buf = []
        for piece in chat_stream(backend, model, messages, params):
            buf.append(piece)
            print(piece, end="", flush=True)
        print()
        if args.export:
            out = export_conversation(
                messages + [{"role": "assistant",
                             "content": "".join(buf)}], args.export)
            print(f"已导出 {out}")
        return 0
    if args.cmd == "kb-index":
        kb = KnowledgeBase.load(KB_PATH) if KB_PATH.exists() else KnowledgeBase()
        n = kb.index_paths(args.paths)
        KB_PATH.parent.mkdir(parents=True, exist_ok=True)
        kb.save(KB_PATH)
        print(f"新增 {n} 个片段，知识库共 {len(kb.chunks)} 个片段。")
        return 0
    if args.cmd in ("kb-search", "kb-ask"):
        if not KB_PATH.exists():
            print("知识库为空，先 kb-index 索引文件。")
            return 1
        kb = KnowledgeBase.load(KB_PATH)
        if args.cmd == "kb-search":
            for h in kb.search(args.query, args.top):
                print(f"[{h['score']}] {h['source']}\n{h['text'][:200]}\n")
            return 0
        messages, hits = kb.ask_messages(args.question)
        backend = _pick_backend(args)
        model = args.model or (backend.models[0] if backend.models else "demo")
        for piece in chat_stream(backend, model, messages):
            print(piece, end="", flush=True)
        print("\n引用来源：" + ", ".join(h["source"] for h in hits))
        return 0
    if args.cmd == "serve":
        serve_api(_pick_backend(args), args.model, port=args.port)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
