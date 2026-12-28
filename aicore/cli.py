"""小狗 AI 命令行。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import (AGENT_ROLES, RUNS_PATH, default_workflow,
                    list_run_records, load_workflow, run_workflow,
                    save_workflow, topo_order, validate_workflow)
from .catalog import (OLLAMA_DEFAULT, OllamaClient, OllamaError,
                      catalog_filter, catalog_uses, pull_command,
                      runtime_status)
from .core import (VERSION, Backend, ChatParams, KnowledgeBase, PresetStore,
                   DownloadQueue, apply_role, chat_stream, compare_models,
                   default_model_dirs, detect_backends, download_model,
                   export_conversation, hf_resolve_url, list_hf_files,
                   privacy_report, scan_models, search_hf_gguf, serve_api)

KB_PATH = Path.home() / ".puppy-ai" / "kb.json"
QUEUE_PATH = Path.home() / ".puppy-ai" / "download-queue.json"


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

    p = sub.add_parser("kb-index", help="增量索引本地文件到知识库（未变跳过）")
    p.add_argument("paths", nargs="+")
    p.add_argument("--chunk", type=int, default=1000, help="切块字符数")
    p.add_argument("--overlap", type=int, default=100, help="切块重叠字符")

    p = sub.add_parser("kb-search", help="知识库混合检索 BM25+TF-IDF")
    p.add_argument("query")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--mode", choices=["hybrid", "bm25", "tfidf"],
                   default="hybrid")

    sub.add_parser("kb-stats", help="知识库统计（片段/来源/失效来源）")
    p = sub.add_parser("kb-prune", help="清理源文件已不存在的索引片段（不删源文件）")
    p.add_argument("--yes", action="store_true", help="确认清理索引")

    p = sub.add_parser("queue-add", help="把 https 模型直链加入下载队列")
    p.add_argument("url")
    p.add_argument("--dir", default=str(Path.home() / "models"))
    p.add_argument("--file", default="", help="保存文件名")
    p.add_argument("--sha256", default="")
    p = sub.add_parser("queue-list", help="下载队列列表")
    p.add_argument("--status", default="")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("queue-run", help="顺序执行下载队列（失败隔离）")
    p.add_argument("--limit", type=int, default=0, help="最多跑几项（0=全部）")
    p.add_argument("--retry-failed", action="store_true",
                   help="先把 failed 重置为 pending")
    p = sub.add_parser("queue-remove", help="移除队列记录（不删已下文件）")
    p.add_argument("id")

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

    # v1.2 模型库 / Ollama 对接 / 运行状态 / 智能体工作流
    p = sub.add_parser("catalog", help="内置模型库目录（筛选/搜索）")
    p.add_argument("--query", default="", help="关键词")
    p.add_argument("--use", default="",
                   help="用途：" + "/".join(catalog_uses()))
    p.add_argument("--max-size", type=float, default=None, help="最大 GB")
    p.add_argument("--max-params", type=float, default=None, help="最大参数 B")
    p.add_argument("--license", default="", help="许可证关键词")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("pull-cmd", help="生成可复制的 ollama pull 命令")
    p.add_argument("model")

    p = sub.add_parser("ollama-pull",
                       help="通过本地 Ollama /api/pull 真拉取模型")
    p.add_argument("model")
    p.add_argument("--base-url", default=OLLAMA_DEFAULT)

    p = sub.add_parser("ollama-status",
                       help="Ollama 已装(/api/tags)+运行中(/api/ps)")
    p.add_argument("--base-url", default=OLLAMA_DEFAULT)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("status", help="运行状态面板：后端+已装+运行中")
    p.add_argument("--base-url", default=OLLAMA_DEFAULT)
    p.add_argument("--json", action="store_true")

    sub.add_parser("agent-roles", help="智能体角色预设")

    p = sub.add_parser("agent-template", help="生成默认工作流 JSON")
    p.add_argument("goal")
    p.add_argument("--out", default="", help="写到文件（缺省打印）")

    p = sub.add_parser("agent-validate", help="校验工作流 JSON 并看拓扑序")
    p.add_argument("file")

    p = sub.add_parser("agent-run", help="运行智能体 DAG 工作流")
    p.add_argument("file", nargs="?", default="",
                   help="工作流 JSON 文件（与 --goal 二选一）")
    p.add_argument("--goal", default="", help="用默认流水线跑这个目标")
    p.add_argument("--model", default="")
    p.add_argument("--base-url", default="",
                   help="Ollama/OpenAI 兼容端点（缺省自动检测）")
    p.add_argument("--offline", action="store_true",
                   help="强制离线占位（诚实标注，不假装推理）")
    p.add_argument("--no-record", action="store_true",
                   help="不写运行记录")

    p = sub.add_parser("agent-history", help="智能体运行记录")
    p.add_argument("--limit", type=int, default=10)

    p = sub.add_parser("caveman", help="省token上下文压缩 compress/messages/budget/retrieve/gui")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("pro", help="专业工具箱 fit/fit-catalog/embed-*/json-*/tools/tool-call/gui（pro 无参看子命令）")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("lab", add_help=False, help="实验室 eval/guard/wrap/doctor/modelfile/gui（lab 无参看子命令）")
    p.add_argument("-h", "--help", action="store_true", dest="lab_help",
                   help="看 lab 子命令")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    sub.add_parser("gui", help="图形界面")
    sub.add_parser("version", help="版本")
    args = ap.parse_args(argv)

    if args.cmd in (None, "gui"):
        from .gui import run_gui
        run_gui()
        return 0
    if args.cmd == "caveman":
        from . import caveman
        return caveman.main(args.rest)
    if args.cmd == "pro":
        from . import pro_tools
        return pro_tools.main(args.rest)
    if args.cmd == "lab":
        from . import lab_tools
        rest = [] if getattr(args, "lab_help", False) \
            or args.rest in (["-h"], ["--help"]) else args.rest
        return lab_tools.main(rest)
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
        n = kb.index_paths(args.paths, chunk_chars=args.chunk,
                           overlap=args.overlap)
        KB_PATH.parent.mkdir(parents=True, exist_ok=True)
        kb.save(KB_PATH)
        st = kb.last_index_stats
        print(f"新增 {n} 个片段（跳过未变 {st['skipped_unchanged']} 个文件，"
              f"替换已变 {st['replaced_files']} 个），"
              f"知识库共 {len(kb.chunks)} 个片段。")
        return 0
    if args.cmd == "kb-stats":
        if not KB_PATH.exists():
            print("知识库为空，先 kb-index 索引文件。")
            return 1
        st = KnowledgeBase.load(KB_PATH).stats()
        print(f"片段 {st['chunks']} · 来源 {st['sources']} 个 · "
              f"共 {st['chars']} 字")
        for src, n in st["per_source"].items():
            print(f"  {n:4} 片段  {src}")
        if st["missing_sources"]:
            print("失效来源（源文件已不存在，可 kb-prune --yes 清索引）：")
            for src in st["missing_sources"]:
                print(f"  {src}")
        return 0
    if args.cmd == "kb-prune":
        if not KB_PATH.exists():
            print("知识库为空。")
            return 1
        kb = KnowledgeBase.load(KB_PATH)
        gone = kb.stats()["missing_sources"]
        if not gone:
            print("没有失效来源，索引干净。")
            return 0
        if not args.yes:
            print("以下来源已不存在（只清索引片段，不删任何源文件），"
                  "确认加 --yes：")
            for src in gone:
                print(f"  {src}")
            return 2
        removed = kb.prune_missing()
        kb.save(KB_PATH)
        print(f"已清 {len(removed)} 个失效来源的索引片段，"
              f"剩 {len(kb.chunks)} 个片段。")
        return 0
    if args.cmd == "queue-add":
        try:
            item = DownloadQueue(QUEUE_PATH).add(
                args.url, args.dir, filename=args.file, sha256=args.sha256)
        except ValueError as e:
            print(e)
            return 1
        print(f"{'已在队列（去重）' if item.get('deduped') else '已入队'} "
              f"{item['id']} {item['url']} → {item['dest_dir']}")
        return 0
    if args.cmd == "queue-list":
        rows = DownloadQueue(QUEUE_PATH).list(args.status)
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=1))
        elif not rows:
            print("下载队列为空，用 queue-add 加 https 直链。")
        else:
            for it in rows:
                print(f"{it['id']} [{it['status']}] 尝试{it['attempts']}次 "
                      f"{it['url']} → {it['dest_dir']}"
                      + (f" 错误:{it['error']}" if it["error"] else ""))
        return 0
    if args.cmd == "queue-run":
        queue = DownloadQueue(QUEUE_PATH)
        if args.retry_failed:
            print(f"已重置 {queue.retry_failed()} 个失败项为待下载。")
        def prog(done, total):
            pct = f"{done * 100 // total}%" if total else f"{done}B"
            print(f"\r下载中 {pct} {done / 1e9:.2f}GB", end="", flush=True)
        rows = queue.run(progress=prog, limit=args.limit)
        if not rows:
            print("队列里没有待下载项。")
            return 0
        print()
        for it in rows:
            print(f"{it['id']} [{it['status']}] {it['url']}"
                  + (f" → {it['result']['path']}" if it["result"] else
                     f" 错误:{it['error']}"))
        return 0 if all(it["status"] == "done" for it in rows) else 1
    if args.cmd == "queue-remove":
        try:
            gone = DownloadQueue(QUEUE_PATH).remove(args.id)
        except KeyError as e:
            print(e)
            return 1
        print(f"已移除队列记录 {gone['id']}（已下载文件不动）。")
        return 0
    if args.cmd in ("kb-search", "kb-ask"):
        if not KB_PATH.exists():
            print("知识库为空，先 kb-index 索引文件。")
            return 1
        kb = KnowledgeBase.load(KB_PATH)
        if args.cmd == "kb-search":
            for h in kb.search(args.query, args.top, mode=args.mode):
                print(f"[{h['score']} bm25={h['bm25']} tfidf={h['tfidf']}] "
                      f"{h['source']} @{h['start']}-{h['end']}\n"
                      f"{h['text'][:200]}\n")
            return 0
        messages, hits = kb.ask_messages(args.question)
        backend = _pick_backend(args)
        model = args.model or (backend.models[0] if backend.models else "demo")
        for piece in chat_stream(backend, model, messages):
            print(piece, end="", flush=True)
        print("\n引用来源：" + ", ".join(h["source"] for h in hits))
        return 0
    if args.cmd == "catalog":
        rows = catalog_filter(args.query, args.use, args.max_size,
                              args.max_params, args.license)
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=1))
            return 0
        if not rows:
            print("目录里没有符合条件的模型，换个筛选试试"
                  f"（用途：{'/'.join(catalog_uses())}）")
            return 0
        for m in rows:
            print(f"{m['name']:24} {m['params']:>6} {m['size_gb']:>6}GB "
                  f"{m['quant']} 建议内存≥{m['ram_hint_gb']}GB "
                  f"{'/'.join(m['uses'])}  许可证:{m['license']}")
        print("大小为约数，以 Ollama 模型库为准；拉取：pull-cmd 模型名")
        return 0
    if args.cmd == "pull-cmd":
        try:
            print(pull_command(args.model))
        except ValueError as e:
            print(e)
            return 1
        return 0
    if args.cmd == "ollama-pull":
        client = OllamaClient(args.base_url)

        def prog(obj):
            total, done = obj.get("total") or 0, obj.get("completed") or 0
            pct = f" {done * 100 // total}%" if total else ""
            print(f"\r{obj.get('status', '')}{pct}   ", end="", flush=True)

        try:
            result = client.pull(args.model, progress=prog)
        except (OllamaError, ValueError) as e:
            print(f"\n拉取失败：{e}")
            return 1
        print(f"\n完成：{result['model']} 已由 Ollama 拉取"
              f"（{result['events']} 个状态事件）")
        return 0
    if args.cmd in ("ollama-status", "status"):
        if args.cmd == "status":
            data = runtime_status(args.base_url)
            if args.json:
                print(json.dumps(data, ensure_ascii=False, indent=1))
                return 0
            for b in data["backends"]:
                print(f"后端 {b['name']} {b['base_url']} "
                      f"{'可用' if b['available'] else '不可用'} "
                      f"{b['detail']} {b['models']}")
            st = data["ollama"]
        else:
            st = OllamaClient(args.base_url, timeout=3).status()
            if args.json:
                print(json.dumps(st, ensure_ascii=False, indent=1))
                return 0 if st["reachable"] else 1
        if not st["reachable"]:
            print(f"Ollama 不可达：{st['error']}")
            return 1
        print(f"Ollama {st['base_url']} 已装 {len(st['installed'])} 个：")
        for m in st["installed"]:
            print(f"  {m['name']}  {m['size_gb']}GB  {m['modified_at']}")
        print(f"运行中 {len(st['running'])} 个：")
        for m in st["running"]:
            print(f"  {m['name']}  显存{m['size_vram_gb']}GB/"
                  f"共{m['size_gb']}GB  到期 {m['expires_at']}")
        return 0
    if args.cmd == "agent-roles":
        for r in AGENT_ROLES:
            print(f"{r['name']}  温度{r['temperature']}  "
                  f"{r['system_prompt']}")
        return 0
    if args.cmd == "agent-template":
        try:
            wf = default_workflow(args.goal)
        except ValueError as e:
            print(e)
            return 1
        if args.out:
            print(f"已写 {save_workflow(wf, args.out)}")
        else:
            print(json.dumps(wf, ensure_ascii=False, indent=1))
        return 0
    if args.cmd == "agent-validate":
        try:
            wf = load_workflow(args.file)
        except (ValueError, OSError) as e:
            print(f"校验失败：{e}")
            return 1
        print(f"工作流「{wf['name']}」合法，执行序："
              f"{' → '.join(topo_order(wf))}")
        return 0
    if args.cmd == "agent-run":
        try:
            if args.file:
                wf = load_workflow(args.file)
            elif args.goal:
                wf = default_workflow(args.goal)
            else:
                print("给工作流文件或 --goal 目标")
                return 1
            validate_workflow(wf)
        except (ValueError, OSError) as e:
            print(f"工作流无效：{e}")
            return 1
        if args.offline:
            backend = Backend("demo", "", "离线占位")
        elif args.base_url:
            kind = "ollama" if "11434" in args.base_url else "openai"
            backend = Backend(kind, args.base_url, "自定义后端",
                              available=True)
        else:
            backend = _pick_backend(args)
        record = run_workflow(
            wf, backend=backend, model=args.model,
            record_path=None if args.no_record else RUNS_PATH)
        for nid in record["order"]:
            r = record["nodes"][nid]
            print(f"\n=== {nid} [{r['role']}] {r['status']} "
                  f"{r['mode']} {r['seconds']}s ===")
            print(r["output"] or f"[错误] {r['error']}")
        print(f"\n工作流{'完成' if record['ok'] else '有失败/跳过'}"
              + ("（含离线占位步，未真正推理）" if record["offline"]
                 else "")
              + ("" if args.no_record else f"，记录已存 {RUNS_PATH}"))
        return 0 if record["ok"] else 1
    if args.cmd == "agent-history":
        records = list_run_records(limit=args.limit)
        if not records:
            print("暂无运行记录，先 agent-run 跑一个")
            return 0
        for rec in records:
            states = ",".join(f"{k}:{v['status']}"
                              for k, v in rec["nodes"].items())
            print(f"{rec['started_at']} {rec['workflow']} "
                  f"ok={rec['ok']} offline={rec['offline']} {states}")
        return 0
    if args.cmd == "serve":
        serve_api(_pick_backend(args), args.model, port=args.port)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
