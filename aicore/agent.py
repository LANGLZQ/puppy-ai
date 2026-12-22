"""v1.2 智能体工作流基础（学 hermes-agent 的角色/子任务分工、AutoGPT 的
图/DAG 节点+依赖边执行、CrewAI/LangGraph 的规划-执行-审查角色流水线；
全部自写，只学优点）。

诚实说明：这是工作流编排层，不自带推理。每步要么对接已连接的本地模型
后端真推理，要么明确标注「离线占位」未真正执行；单步失败隔离，
依赖它的下游跳过、无关分支照常跑。无工具调用/自主循环（见 README 短板）。
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .core import DATA_DIR, Backend, ChatParams, chat_once

AGENT_ROLES = [
    {"name": "规划", "temperature": 0.4,
     "system_prompt": "你是规划者。把目标拆成可执行步骤，标明每步的产出与"
                      "验收标准，不直接执行。"},
    {"name": "研究", "temperature": 0.4,
     "system_prompt": "你是研究员。只陈述有依据的事实，区分事实/推断/未知，"
                      "不确定就明说。"},
    {"name": "执行", "temperature": 0.3,
     "system_prompt": "你是执行者。按上游计划产出具体成果（代码/文本/方案），"
                      "可直接使用，不空谈。"},
    {"name": "审查", "temperature": 0.2,
     "system_prompt": "你是审查者。逐条核对上游产出与目标/验收标准，"
                      "列出问题与修改建议，没问题就明确说通过。"},
    {"name": "写作", "temperature": 0.8,
     "system_prompt": "你是写作者。把上游材料写成通顺、结构清楚的中文成稿。"},
    {"name": "汇总", "temperature": 0.4,
     "system_prompt": "你是汇总者。合并上游各步产出，给出最终结论与下一步，"
                      "不遗漏审查意见。"},
]

RUNS_PATH = DATA_DIR / "agent_runs.jsonl"


def get_agent_role(name: str) -> dict | None:
    return next((dict(r) for r in AGENT_ROLES if r["name"] == name), None)


def default_workflow(goal: str) -> dict:
    """规划 → 执行 → 审查 → 汇总 的默认流水线。"""
    goal = goal.strip()
    if not goal:
        raise ValueError("目标不能为空")
    return {
        "name": f"智能体工作流：{goal[:40]}",
        "goal": goal,
        "nodes": [
            {"id": "plan", "role": "规划", "depends_on": [],
             "task": f"为目标制定执行计划：{goal}"},
            {"id": "execute", "role": "执行", "depends_on": ["plan"],
             "task": f"按计划产出成果，目标：{goal}"},
            {"id": "review", "role": "审查", "depends_on": ["execute"],
             "task": "审查执行产出是否达到目标与验收标准，列问题或通过。"},
            {"id": "summary", "role": "汇总",
             "depends_on": ["execute", "review"],
             "task": "汇总成果与审查意见，给出最终结论。"},
        ],
    }


def validate_workflow(wf: dict) -> dict:
    """校验并规范化工作流：节点唯一、依赖存在、无环。失败抛 ValueError。"""
    if not isinstance(wf, dict) or not isinstance(wf.get("nodes"), list) \
            or not wf["nodes"]:
        raise ValueError("工作流须是含非空 nodes 列表的 JSON 对象")
    nodes, ids = [], set()
    for raw in wf["nodes"]:
        if not isinstance(raw, dict):
            raise ValueError("每个节点须是 JSON 对象")
        nid = str(raw.get("id", "")).strip()
        role = str(raw.get("role", "")).strip()
        task = str(raw.get("task", "")).strip()
        if not nid or not role or not task:
            raise ValueError("节点须有 id/role/task")
        if nid in ids:
            raise ValueError(f"节点 id 重复：{nid}")
        if get_agent_role(role) is None and not raw.get("system_prompt"):
            raise ValueError(
                f"未知角色 {role}（可选："
                f"{'/'.join(r['name'] for r in AGENT_ROLES)}，"
                "或给节点加 system_prompt 自定义）")
        deps = [str(d).strip() for d in raw.get("depends_on", [])]
        if nid in deps:
            raise ValueError(f"节点 {nid} 不能依赖自己")
        ids.add(nid)
        node = {"id": nid, "role": role, "task": task,
                "depends_on": deps}
        if raw.get("model"):
            node["model"] = str(raw["model"])
        if raw.get("system_prompt"):
            node["system_prompt"] = str(raw["system_prompt"])
        nodes.append(node)
    for node in nodes:
        for dep in node["depends_on"]:
            if dep not in ids:
                raise ValueError(f"节点 {node['id']} 依赖不存在的节点 {dep}")
    out = {"name": str(wf.get("name") or "未命名工作流"),
           "goal": str(wf.get("goal") or ""), "nodes": nodes}
    topo_order(out)  # 环检测
    return out


def topo_order(wf: dict) -> list[str]:
    """拓扑排序（同层按声明顺序，稳定）；有环抛 ValueError 并点名。"""
    nodes = wf["nodes"]
    done: list[str] = []
    remaining = list(nodes)
    while remaining:
        ready = [n for n in remaining
                 if all(d in done for d in n["depends_on"])]
        if not ready:
            stuck = ", ".join(n["id"] for n in remaining)
            raise ValueError(f"工作流有环或依赖无法满足，卡住的节点：{stuck}")
        for n in ready:
            done.append(n["id"])
            remaining.remove(n)
    return done


def workflow_to_json(wf: dict) -> str:
    return json.dumps(validate_workflow(wf), ensure_ascii=False, indent=1)


def workflow_from_json(text: str) -> dict:
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ValueError(f"工作流 JSON 解析失败：{e}") from e
    return validate_workflow(data)


def save_workflow(wf: dict, path) -> str:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(workflow_to_json(wf), encoding="utf-8")
    return str(path)


def load_workflow(path) -> dict:
    return workflow_from_json(Path(path).expanduser()
                              .read_text(encoding="utf-8"))


def _offline_output(node: dict, upstream: dict) -> str:
    up = "；".join(f"{k} 已占位" for k in upstream) or "无上游"
    return (f"【离线占位】未连接本地模型后端，本步未真正执行 AI 推理，"
            f"这不是模型回答。角色={node['role']} 任务={node['task']} "
            f"上游={up}。连接 Ollama 等后端后重跑即可真执行。")


def run_workflow(wf: dict, backend: Backend | None = None,
                 model: str = "", runner=None,
                 record_path=None, on_event=None) -> dict:
    """按拓扑序执行 DAG。

    runner(node, upstream_outputs, role) 可注入自定义执行器（测试/扩展）；
    否则 backend 可用则真推理，无后端/演示模式则离线占位并诚实标注。
    单步失败隔离：该步 failed，依赖它的下游 skipped，无关分支继续。
    """
    wf = validate_workflow(wf)
    order = topo_order(wf)
    by_id = {n["id"]: n for n in wf["nodes"]}
    results: dict[str, dict] = {}
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for nid in order:
        node = by_id[nid]
        role = get_agent_role(node["role"]) or {
            "name": node["role"],
            "system_prompt": node.get("system_prompt", ""),
            "temperature": 0.5}
        blocked = [d for d in node["depends_on"]
                   if results[d]["status"] in ("failed", "skipped")]
        if blocked:
            results[nid] = {
                "role": node["role"], "status": "skipped", "mode": "",
                "output": "", "seconds": 0.0,
                "error": f"上游 {', '.join(blocked)} 失败/跳过，本步跳过"}
            if on_event:
                on_event(nid, results[nid])
            continue
        upstream = {d: results[d]["output"] for d in node["depends_on"]}
        use_model = node.get("model") or model or (
            backend.models[0] if backend and backend.models else "")
        t0 = time.time()
        try:
            if runner is not None:
                output, mode = runner(node, upstream, role), "custom"
            elif backend is not None and backend.kind != "demo" \
                    and backend.available:
                ctx = "\n\n".join(f"【上游 {k} 产出】\n{v}"
                                  for k, v in upstream.items())
                prompt = (f"目标：{wf['goal']}\n你的任务：{node['task']}"
                          + (f"\n\n{ctx}" if ctx else ""))
                params = ChatParams(
                    temperature=role["temperature"],
                    system_prompt=role["system_prompt"])
                output = chat_once(backend, use_model,
                                   [{"role": "user", "content": prompt}],
                                   params)
                mode = f"backend:{backend.kind}:{use_model}"
            else:
                output, mode = _offline_output(node, upstream), \
                    "offline_placeholder"
            status = "offline_placeholder" \
                if mode == "offline_placeholder" else "ok"
            results[nid] = {"role": node["role"], "status": status,
                            "mode": mode, "output": output, "error": "",
                            "seconds": round(time.time() - t0, 3)}
        except Exception as e:  # noqa: BLE001 - 失败隔离是设计要求
            results[nid] = {"role": node["role"], "status": "failed",
                            "mode": "", "output": "",
                            "error": f"{type(e).__name__}: {e}",
                            "seconds": round(time.time() - t0, 3)}
        if on_event:
            on_event(nid, results[nid])
    record = {
        "workflow": wf["name"], "goal": wf["goal"],
        "started_at": started,
        "finished_at": datetime.now(timezone.utc)
        .isoformat(timespec="seconds"),
        "order": order, "nodes": results,
        "ok": all(r["status"] in ("ok", "offline_placeholder")
                  for r in results.values()),
        "offline": any(r["status"] == "offline_placeholder"
                       for r in results.values()),
    }
    if record_path:
        path = Path(record_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def list_run_records(path=None, limit: int = 10) -> list[dict]:
    path = Path(path).expanduser() if path else RUNS_PATH
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    return records[-limit:]
