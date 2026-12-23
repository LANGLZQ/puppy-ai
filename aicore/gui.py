"""小狗 AI 图形界面（tkinter）：聊天 / 模型 / 模型库 / 智能体 / 知识库 / 设置。"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from .agent import RUNS_PATH, default_workflow, load_workflow, run_workflow, \
    save_workflow
from .catalog import OllamaClient, catalog_filter, catalog_uses, \
    pull_command, runtime_status
from .core import (Backend, ChatParams, History, KnowledgeBase, PresetStore,
                   apply_role, chat_stream, compare_models,
                   default_model_dirs, detect_backends, download_model,
                   export_conversation, scan_models)

KB_PATH = Path.home() / ".puppy-ai" / "kb.json"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("小狗 AI - 本地大模型运行器")
        self.geometry("980x640")
        self.backend = Backend("demo", "", "演示模式")
        self.messages: list[dict] = []
        self.kb = KnowledgeBase.load(KB_PATH) if KB_PATH.exists() \
            else KnowledgeBase()
        self.history = History()
        self.presets = PresetStore()
        self.q: queue.Queue = queue.Queue()
        self.dark = False
        self._build()
        self.after(100, self._poll)
        self._detect_async()

    # ------------------------------------------------------------ 界面
    def _build(self):
        top = ttk.Frame(self)
        top.pack(fill="x", padx=8, pady=6)
        ttk.Label(top, text="小狗 AI", font=("", 15, "bold")).pack(side="left")
        self.status = ttk.Label(top, text="检测后端中…")
        self.status.pack(side="left", padx=12)
        ttk.Button(top, text="深/浅色", command=self._toggle_theme
                   ).pack(side="right")
        ttk.Button(top, text="重新检测后端", command=self._detect_async
                   ).pack(side="right", padx=6)

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=4)
        chat_tab = ttk.Frame(nb)
        model_tab = ttk.Frame(nb)
        catalog_tab = ttk.Frame(nb)
        agent_tab = ttk.Frame(nb)
        kb_tab = ttk.Frame(nb)
        set_tab = ttk.Frame(nb)
        nb.add(chat_tab, text="聊天")
        nb.add(model_tab, text="模型")
        nb.add(catalog_tab, text="模型库")
        nb.add(agent_tab, text="智能体")
        nb.add(kb_tab, text="知识库")
        nb.add(set_tab, text="设置")
        cave_tab = ttk.Frame(nb)
        nb.add(cave_tab, text="省Token")
        self._build_caveman_tab(cave_tab)

        # 聊天页
        self.chat_view = tk.Text(chat_tab, wrap="word", state="disabled")
        self.chat_view.pack(fill="both", expand=True)
        row = ttk.Frame(chat_tab)
        row.pack(fill="x", pady=6)
        self.use_kb = tk.BooleanVar(value=False)
        ttk.Checkbutton(row, text="带知识库回答", variable=self.use_kb
                        ).pack(side="left")
        ttk.Button(row, text="新对话", command=self._new_chat).pack(side="left", padx=6)
        ttk.Label(row, text="角色").pack(side="left")
        self.role_name = tk.StringVar(value="通用助手")
        ttk.Combobox(row, textvariable=self.role_name, width=10,
                     values=[r["name"] for r in self.presets.all_roles()],
                     state="readonly").pack(side="left", padx=4)
        ttk.Button(row, text="导出对话", command=self._export).pack(
            side="left", padx=4)
        ttk.Button(row, text="多模型对比", command=self._compare).pack(
            side="left", padx=4)
        self.entry = ttk.Entry(row)
        self.entry.pack(side="left", fill="x", expand=True, padx=6)
        self.entry.bind("<Return>", lambda e: self._send())
        ttk.Button(row, text="发送", command=self._send).pack(side="left")

        # 模型页
        bar = ttk.Frame(model_tab)
        bar.pack(fill="x", pady=6)
        ttk.Button(bar, text="扫描本地模型", command=self._scan).pack(side="left")
        ttk.Label(bar, text="模型文件放 ~/models，或用 Ollama 拉取").pack(
            side="left", padx=10)
        dl = ttk.Frame(model_tab)
        dl.pack(fill="x", pady=4)
        ttk.Label(dl, text="下载 GGUF 直链").pack(side="left")
        self.dl_url = ttk.Entry(dl)
        self.dl_url.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(dl, text="下载到 ~/models（续传+校验）",
                   command=self._download).pack(side="left")
        self.model_list = tk.Listbox(model_tab)
        self.model_list.pack(fill="both", expand=True)

        # 模型库页（v1.2：目录筛选 + pull 命令/真拉取 + 运行状态）
        bar3 = ttk.Frame(catalog_tab)
        bar3.pack(fill="x", pady=6)
        ttk.Label(bar3, text="搜索").pack(side="left")
        self.cat_query = ttk.Entry(bar3, width=16)
        self.cat_query.pack(side="left", padx=4)
        ttk.Label(bar3, text="用途").pack(side="left")
        self.cat_use = ttk.Combobox(bar3, width=10, state="readonly",
                                    values=["全部"] + catalog_uses())
        self.cat_use.set("全部")
        self.cat_use.pack(side="left", padx=4)
        ttk.Label(bar3, text="最大GB").pack(side="left")
        self.cat_max = ttk.Entry(bar3, width=6)
        self.cat_max.pack(side="left", padx=4)
        ttk.Button(bar3, text="筛选目录",
                   command=self._catalog_refresh).pack(side="left", padx=4)
        bar4 = ttk.Frame(catalog_tab)
        bar4.pack(fill="x", pady=4)
        ttk.Button(bar4, text="复制 pull 命令",
                   command=self._catalog_copy_pull).pack(side="left")
        ttk.Button(bar4, text="通过 Ollama 拉取选中",
                   command=self._catalog_pull).pack(side="left", padx=6)
        ttk.Button(bar4, text="刷新运行状态",
                   command=self._runtime_refresh).pack(side="left")
        ttk.Label(bar4, text="大小为约数，以 Ollama 模型库为准；"
                             "许可证下前查模型页").pack(side="left", padx=10)
        self.catalog_list = tk.Listbox(catalog_tab, height=12)
        self.catalog_list.pack(fill="x")
        self.runtime_view = tk.Text(catalog_tab, wrap="word",
                                    state="disabled", height=9)
        self.runtime_view.pack(fill="both", expand=True, pady=4)
        self._catalog_rows: list[dict] = []
        self._catalog_refresh()

        # 智能体页（v1.2：角色 DAG 工作流）
        bar5 = ttk.Frame(agent_tab)
        bar5.pack(fill="x", pady=6)
        ttk.Label(bar5, text="目标").pack(side="left")
        self.agent_goal = ttk.Entry(bar5)
        self.agent_goal.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(bar5, text="生成默认工作流",
                   command=self._agent_template).pack(side="left")
        bar6 = ttk.Frame(agent_tab)
        bar6.pack(fill="x", pady=4)
        ttk.Button(bar6, text="运行工作流",
                   command=self._agent_run).pack(side="left")
        ttk.Button(bar6, text="导出工作流 JSON",
                   command=self._agent_export).pack(side="left", padx=6)
        ttk.Button(bar6, text="导入工作流 JSON",
                   command=self._agent_import).pack(side="left")
        ttk.Label(bar6, text="规划→执行→审查→汇总；无后端时离线占位，"
                             "诚实标注不假装").pack(side="left", padx=10)
        self.agent_view = tk.Text(agent_tab, wrap="word", state="disabled")
        self.agent_view.pack(fill="both", expand=True)
        self._workflow = None

        # 知识库页
        bar2 = ttk.Frame(kb_tab)
        bar2.pack(fill="x", pady=6)
        ttk.Button(bar2, text="索引文件夹（增量）", command=self._kb_index
                   ).pack(side="left")
        self.kb_query = ttk.Entry(bar2, width=28)
        self.kb_query.pack(side="left", padx=6)
        ttk.Button(bar2, text="混合检索", command=self._kb_search
                   ).pack(side="left")
        ttk.Button(bar2, text="统计", command=self._kb_stats
                   ).pack(side="left", padx=6)
        self.kb_status = ttk.Label(
            bar2, text=f"知识库 {len(self.kb.chunks)} 个片段")
        self.kb_status.pack(side="left", padx=10)
        self.kb_view = tk.Text(kb_tab, wrap="word", state="disabled")
        self.kb_view.pack(fill="both", expand=True)

        # 设置页
        self.temp = tk.DoubleVar(value=0.7)
        self.ctx = tk.IntVar(value=4096)
        self.system_prompt = tk.StringVar(value="你是一个有帮助的本地 AI 助手。")
        for label, var, lo, hi in (("温度", self.temp, 0.0, 2.0),
                                   ("上下文长度", self.ctx, 512, 32768)):
            r = ttk.Frame(set_tab)
            r.pack(fill="x", pady=8, padx=10)
            ttk.Label(r, text=label, width=14).pack(side="left")
            ttk.Scale(r, from_=lo, to=hi, variable=var).pack(
                side="left", fill="x", expand=True)
            ttk.Label(r, textvariable=var, width=8).pack(side="left")
        r = ttk.Frame(set_tab)
        r.pack(fill="x", pady=8, padx=10)
        ttk.Label(r, text="系统提示词", width=14).pack(side="left")
        ttk.Entry(r, textvariable=self.system_prompt).pack(
            side="left", fill="x", expand=True)
        r = ttk.Frame(set_tab)
        r.pack(fill="x", pady=8, padx=10)
        ttk.Label(r, text="参数预设", width=14).pack(side="left")
        self.preset_name = ttk.Entry(r, width=18)
        self.preset_name.pack(side="left", padx=4)
        ttk.Button(r, text="保存当前参数", command=self._save_preset
                   ).pack(side="left", padx=4)
        self.preset_box = ttk.Combobox(
            r, width=18, state="readonly",
            values=[p["name"] for p in self.presets.params])
        self.preset_box.pack(side="left", padx=4)
        ttk.Button(r, text="应用预设", command=self._apply_preset
                   ).pack(side="left", padx=4)
        ttk.Label(set_tab, wraplength=900, text=(
            "诚实说明：小狗 AI 不自研大模型权重，运行你下载的开源模型，"
            "需已安装 Ollama / LM Studio / llama.cpp 之一并启动服务；"
            "无后端时是明确标注的演示模式，不是 AI 回答。无广告、无账号、"
            "数据不出本机。")).pack(padx=10, pady=16, anchor="w")

    # ------------------------------------------------------------ 行为
    def _build_caveman_tab(self, tab):
        from . import caveman as _cave
        ttk.Label(tab, text="粘贴长上下文/日志/JSON，压缩后看节省报告（估算，诚实标注）").pack(anchor="w", padx=6, pady=4)
        src = tk.Text(tab, height=10, wrap="word"); src.pack(fill="both", expand=True, padx=6)
        out = tk.Text(tab, height=10, wrap="word"); out.pack(fill="both", expand=True, padx=6, pady=4)
        row = ttk.Frame(tab); row.pack(fill="x", padx=6, pady=4)
        budget = tk.StringVar(value="4096")
        ttk.Label(row, text="预算token").pack(side="left")
        ttk.Entry(row, textvariable=budget, width=8).pack(side="left", padx=4)
        def go():
            r = _cave.compress_text(src.get("1.0", "end"))
            b = _cave.budget_check(r["text"], int(budget.get() or 4096))
            out.delete("1.0", "end")
            out.insert("1.0", r["text"] + "\n\n---\n" + _cave.format_report(r["report"])
                       + f"\n预算 {b['usage_percent']}%（{b['level']}）{b['advice']}")
        ttk.Button(row, text="压缩并看报告", command=go).pack(side="left", padx=6)

    def _toggle_theme(self):
        self.dark = not self.dark
        bg, fg = ("#1e1e1e", "#e8e8e8") if self.dark else ("white", "black")
        for w in (self.chat_view, self.kb_view, self.model_list,
                  self.catalog_list, self.runtime_view, self.agent_view):
            w.configure(bg=bg, fg=fg)

    def _detect_async(self):
        def work():
            found = detect_backends()
            self.q.put(("backends", found))
        threading.Thread(target=work, daemon=True).start()

    def _scan(self):
        models = scan_models(default_model_dirs())
        self.model_list.delete(0, "end")
        if not models:
            self.model_list.insert(
                "end", "没找到模型文件。把 GGUF 放进 ~/models 再扫。")
        for m in models:
            self.model_list.insert(
                "end", f"{m.name}  {m.size_gb}GB  {m.quant} {m.params}  {m.path}")
        for name in self.backend.models:
            self.model_list.insert("end", f"[后端] {self.backend.name}: {name}")

    # ------------------------------------------------ v1.2 模型库/智能体
    def _catalog_refresh(self):
        try:
            max_size = float(self.cat_max.get()) \
                if self.cat_max.get().strip() else None
        except ValueError:
            max_size = None
        use = self.cat_use.get()
        self._catalog_rows = catalog_filter(
            self.cat_query.get(), "" if use == "全部" else use, max_size)
        self.catalog_list.delete(0, "end")
        if not self._catalog_rows:
            self.catalog_list.insert("end", "没有符合条件的模型，换个筛选")
        for m in self._catalog_rows:
            self.catalog_list.insert(
                "end", f"{m['name']}  {m['params']}  {m['size_gb']}GB  "
                       f"{m['quant']}  建议内存≥{m['ram_hint_gb']}GB  "
                       f"{'/'.join(m['uses'])}  许可证:{m['license']}")

    def _catalog_selected(self):
        sel = self.catalog_list.curselection()
        return self._catalog_rows[sel[0]] if sel and \
            sel[0] < len(self._catalog_rows) else None

    def _catalog_copy_pull(self):
        m = self._catalog_selected()
        if not m:
            self.status.configure(text="先在模型库选中一个模型")
            return
        cmd = pull_command(m["name"])
        self.clipboard_clear()
        self.clipboard_append(cmd)
        self.status.configure(text=f"已复制：{cmd}")

    def _catalog_pull(self):
        m = self._catalog_selected()
        if not m:
            self.status.configure(text="先在模型库选中一个模型")
            return
        self.status.configure(text=f"Ollama 拉取 {m['name']} 中…")

        def work():
            try:
                OllamaClient().pull(
                    m["name"],
                    progress=lambda o: self.q.put(
                        ("dl", f"{m['name']} {o.get('status', '')}")))
                self.q.put(("dl", f"完成 {m['name']} 已拉取"))
            except Exception as e:  # noqa: BLE001 - 诚实报错
                self.q.put(("dl", f"拉取失败：{e}"))
        threading.Thread(target=work, daemon=True).start()

    def _runtime_refresh(self):
        def work():
            data = runtime_status()
            lines = []
            for b in data["backends"]:
                lines.append(f"后端 {b['name']} {b['base_url']} "
                             f"{'可用' if b['available'] else '不可用'} "
                             f"{b['detail']} {b['models']}")
            st = data["ollama"]
            if not st["reachable"]:
                lines.append(f"Ollama 不可达：{st['error']}")
            else:
                lines.append(f"Ollama 已装 {len(st['installed'])} 个："
                             + ", ".join(f"{m['name']}({m['size_gb']}GB)"
                                         for m in st["installed"]))
                lines.append(f"运行中 {len(st['running'])} 个："
                             + ", ".join(
                                 f"{m['name']}(显存{m['size_vram_gb']}GB,"
                                 f"到期{m['expires_at']})"
                                 for m in st["running"]))
            self.q.put(("runtime", "\n".join(lines)))
        threading.Thread(target=work, daemon=True).start()

    def _agent_show(self, text: str):
        self.agent_view.configure(state="normal")
        self.agent_view.delete("1.0", "end")
        self.agent_view.insert("end", text)
        self.agent_view.configure(state="disabled")

    def _agent_template(self):
        goal = self.agent_goal.get().strip()
        if not goal:
            self._agent_show("先在上方填目标，再生成默认工作流。")
            return
        self._workflow = default_workflow(goal)
        lines = [f"工作流：{self._workflow['name']}"]
        for n in self._workflow["nodes"]:
            deps = ",".join(n["depends_on"]) or "无"
            lines.append(f"- {n['id']} [{n['role']}] 依赖:{deps} "
                         f"任务:{n['task']}")
        lines.append("点「运行工作流」执行；无后端时每步离线占位并标注。")
        self._agent_show("\n".join(lines))

    def _agent_run(self):
        if self._workflow is None:
            self._agent_template()
            if self._workflow is None:
                return
        wf, backend = self._workflow, self.backend
        self._agent_show("运行中…")

        def work():
            record = run_workflow(wf, backend=backend,
                                  record_path=RUNS_PATH)
            lines = []
            for nid in record["order"]:
                r = record["nodes"][nid]
                lines.append(f"\n=== {nid} [{r['role']}] {r['status']} "
                             f"{r['mode']} {r['seconds']}s ===")
                lines.append(r["output"] or f"[错误] {r['error']}")
            lines.append("\n工作流" + ("完成" if record["ok"]
                                       else "有失败/跳过")
                         + ("（含离线占位，未真正推理）"
                            if record["offline"] else "")
                         + f"，记录已存 {RUNS_PATH}")
            self.q.put(("agent", "\n".join(lines)))
        threading.Thread(target=work, daemon=True).start()

    def _agent_export(self):
        if self._workflow is None:
            self._agent_show("先生成或导入工作流，再导出。")
            return
        path = filedialog.asksaveasfilename(
            title="导出工作流", defaultextension=".json",
            filetypes=[("JSON", "*.json")])
        if path:
            self._agent_show(f"已导出 {save_workflow(self._workflow, path)}")

    def _agent_import(self):
        path = filedialog.askopenfilename(
            title="导入工作流", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            self._workflow = load_workflow(path)
        except Exception as e:  # noqa: BLE001
            self._agent_show(f"导入失败：{e}")
            return
        self.agent_goal.delete(0, "end")
        self.agent_goal.insert(0, self._workflow.get("goal", ""))
        lines = [f"已导入：{self._workflow['name']}"]
        for n in self._workflow["nodes"]:
            lines.append(f"- {n['id']} [{n['role']}] "
                         f"依赖:{','.join(n['depends_on']) or '无'} "
                         f"任务:{n['task']}")
        self._agent_show("\n".join(lines))

    def _kb_index(self):
        folder = filedialog.askdirectory(title="选择要索引的文件夹")
        if not folder:
            return

        def work():
            n = self.kb.index_paths([folder])
            KB_PATH.parent.mkdir(parents=True, exist_ok=True)
            self.kb.save(KB_PATH)
            self.q.put(("kb", n))
        threading.Thread(target=work, daemon=True).start()

    def _kb_show(self, text: str):
        self.kb_view.configure(state="normal")
        self.kb_view.delete("1.0", "end")
        self.kb_view.insert("1.0", text)
        self.kb_view.configure(state="disabled")

    def _kb_search(self):
        q = self.kb_query.get().strip()
        if not q:
            self._kb_show("先输入检索词（BM25+TF-IDF 混合检索，带分数与出处）。")
            return
        hits = self.kb.search(q, top_k=8, mode="hybrid")
        if not hits:
            self._kb_show(f"「{q}」无命中。先索引文件夹，或换个词。")
            return
        self._kb_show("\n\n".join(
            f"[{h['score']} bm25={h['bm25']} tfidf={h['tfidf']}] "
            f"{h['source']} @{h['start']}-{h['end']}\n{h['text'][:400]}"
            for h in hits))

    def _kb_stats(self):
        st = self.kb.stats()
        lines = [f"片段 {st['chunks']} · 来源 {st['sources']} 个 · "
                 f"共 {st['chars']} 字"]
        lines += [f"  {n} 片段  {src}"
                  for src, n in st["per_source"].items()]
        if st["missing_sources"]:
            lines.append("失效来源（CLI kb-prune --yes 只清索引）：")
            lines += [f"  {src}" for src in st["missing_sources"]]
        self._kb_show("\n".join(lines))

    def _append(self, text: str):
        self.chat_view.configure(state="normal")
        self.chat_view.insert("end", text)
        self.chat_view.see("end")
        self.chat_view.configure(state="disabled")

    def _new_chat(self):
        if self.messages:
            self.history.add(self.messages[0]["content"][:30], self.messages)
        self.messages = []
        self.chat_view.configure(state="normal")
        self.chat_view.delete("1.0", "end")
        self.chat_view.configure(state="disabled")

    def _params(self) -> ChatParams:
        params = ChatParams(temperature=self.temp.get(),
                            context=self.ctx.get(),
                            system_prompt=self.system_prompt.get())
        role = self.presets.get_role(self.role_name.get())
        if role:
            apply_role(params, role)
        return params

    def _export(self):
        if not self.messages:
            self._append("\n[暂无对话可导出]\n")
            return
        path = filedialog.asksaveasfilename(
            title="导出对话", defaultextension=".md",
            filetypes=[("Markdown", "*.md"), ("文本", "*.txt"),
                       ("JSON", "*.json")])
        if path:
            export_conversation(self.messages, path)
            self._append(f"\n[已导出 {path}]\n")

    def _compare(self):
        text = self.entry.get().strip()
        models = self.backend.models or ["demo-a", "demo-b"]
        if not text:
            self._append("\n[先在输入框写问题，再点多模型对比]\n")
            return
        self._append(f"\n多模型对比：{text}\n")

        def work():
            for r in compare_models(self.backend, models[:4], text,
                                    self._params()):
                self.q.put(("piece",
                            f"\n=== {r['model']} {r['seconds']}s "
                            f"{r['chars']}字 ===\n"
                            + (r.get("text") or r.get("error", ""))))
            self.q.put(("piece", "\n"))
        threading.Thread(target=work, daemon=True).start()

    def _download(self):
        url = self.dl_url.get().strip()
        if not url:
            return
        self.model_list.insert("end", f"下载中 {url} …")

        def work():
            try:
                result = download_model(
                    url, Path.home() / "models",
                    progress=lambda d, t: self.q.put(
                        ("dl", f"{d * 100 // t}%" if t else f"{d}B")))
                self.q.put(("dl", f"完成 {result['path']}"))
            except Exception as e:  # noqa: BLE001
                self.q.put(("dl", f"下载失败：{e}"))
        threading.Thread(target=work, daemon=True).start()

    def _save_preset(self):
        name = self.preset_name.get().strip()
        if name:
            self.presets.save_params(name, self._params())
            self.preset_box.configure(
                values=[p["name"] for p in self.presets.params])

    def _apply_preset(self):
        params = self.presets.get_params(self.preset_box.get())
        if params:
            self.temp.set(params.temperature)
            self.ctx.set(params.context)
            self.system_prompt.set(params.system_prompt)

    def _send(self):
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self._append(f"\n你：{text}\n小狗 AI：")
        hits = []
        if self.use_kb.get() and self.kb.chunks:
            msgs, hits = self.kb.ask_messages(text)
            send_msgs = self.messages + msgs
        else:
            send_msgs = self.messages + [{"role": "user", "content": text}]
        self.messages.append({"role": "user", "content": text})
        params = self._params()
        model = self.backend.models[0] if self.backend.models else "demo"

        def work():
            buf = []
            try:
                for piece in chat_stream(self.backend, model, send_msgs,
                                         params):
                    buf.append(piece)
                    self.q.put(("piece", piece))
            except Exception as e:  # noqa: BLE001
                self.q.put(("piece", f"\n[后端错误：{e}]"))
            if hits:
                src = "\n引用来源：" + ", ".join(h["source"] for h in hits)
                buf.append(src)
                self.q.put(("piece", src))
            self.q.put(("done", "".join(buf)))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "piece":
                    self._append(payload)
                elif kind == "done":
                    self._append("\n")
                    self.messages.append(
                        {"role": "assistant", "content": payload})
                elif kind == "backends":
                    avail = [b for b in payload if b.available]
                    if avail:
                        self.backend = avail[0]
                        self.status.configure(
                            text=f"后端：{self.backend.name} "
                                 f"{self.backend.models}")
                    else:
                        self.backend = Backend("demo", "", "演示模式")
                        self.status.configure(
                            text="未检测到后端 → 演示模式（非 AI）。"
                                 "装 Ollama 并启动后点重新检测")
                    self._scan()
                elif kind == "dl":
                    self.status.configure(text=f"模型下载：{payload}")
                    if payload.startswith(("完成", "下载失败")):
                        self._scan()
                elif kind == "runtime":
                    self.runtime_view.configure(state="normal")
                    self.runtime_view.delete("1.0", "end")
                    self.runtime_view.insert("end", payload)
                    self.runtime_view.configure(state="disabled")
                elif kind == "agent":
                    self._agent_show(payload)
                elif kind == "kb":
                    self.kb_status.configure(
                        text=f"新增 {payload} 片段，共 "
                             f"{len(self.kb.chunks)} 个片段")
        except queue.Empty:
            pass
        self.after(100, self._poll)


def run_gui():
    App().mainloop()


if __name__ == "__main__":
    run_gui()
