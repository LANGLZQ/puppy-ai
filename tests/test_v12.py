import contextlib
import io
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aicore.agent import (AGENT_ROLES, default_workflow, list_run_records,
                          load_workflow, run_workflow, save_workflow,
                          topo_order, validate_workflow, workflow_from_json,
                          workflow_to_json)
from aicore.catalog import (MODEL_CATALOG, OllamaClient, OllamaError,
                            catalog_filter, catalog_uses, find_catalog,
                            pull_command)
from aicore.cli import main as cli_main
from aicore.core import Backend


class FakeOllama(BaseHTTPRequestHandler):
    pulled = []

    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json({"models": [
                {"name": "qwen2.5:7b", "size": 4700000000,
                 "modified_at": "2026-12-22", "digest": "abcdef1234567890"},
                {"name": "llama3.2:3b", "size": 2000000000,
                 "modified_at": "2026-12-21", "digest": "1234"}]})
        elif self.path == "/api/ps":
            self._json({"models": [
                {"name": "qwen2.5:7b", "size": 5000000000,
                 "size_vram": 4500000000,
                 "expires_at": "2026-12-22T20:00:00Z"}]})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length))
        assert self.path == "/api/pull" and req["stream"] is True
        FakeOllama.pulled.append(req["model"])
        self.send_response(200)
        self.end_headers()
        if req["model"] == "nope:1b":
            self.wfile.write(json.dumps(
                {"error": "model not found"}).encode() + b"\n")
            return
        for obj in ({"status": "pulling manifest"},
                    {"status": "downloading", "total": 100,
                     "completed": 50},
                    {"status": "success"}):
            self.wfile.write(json.dumps(obj).encode() + b"\n")


class TestCatalog(unittest.TestCase):
    def test_catalog_shape(self):
        self.assertGreaterEqual(len(MODEL_CATALOG), 24)
        for m in MODEL_CATALOG:
            self.assertTrue(m["name"] and m["license"] and m["uses"])
            self.assertGreater(m["size_gb"], 0)
            self.assertGreater(m["ram_hint_gb"], m["size_gb"])
        self.assertIn("编程", catalog_uses())
        self.assertEqual(find_catalog("QWEN2.5:7B")["family"], "Qwen2.5")
        self.assertIsNone(find_catalog("不存在:1b"))

    def test_filter(self):
        code = catalog_filter(use="编程", max_size_gb=5)
        self.assertTrue(code)
        self.assertTrue(all("编程" in m["uses"] and m["size_gb"] <= 5
                            for m in code))
        self.assertEqual([m["size_gb"] for m in code],
                         sorted(m["size_gb"] for m in code))
        small = catalog_filter(max_params_b=1.5, use="轻量")
        self.assertTrue(all(m["params_b"] <= 1.5 for m in small))
        self.assertTrue(catalog_filter(query="deepseek"))
        self.assertTrue(all("apache" in m["license"].lower()
                            for m in catalog_filter(license_contains="Apache")))
        self.assertEqual(catalog_filter(use="编程", max_size_gb=0.1), [])

    def test_pull_command(self):
        self.assertEqual(pull_command("qwen2.5:7b"), "ollama pull qwen2.5:7b")
        self.assertEqual(pull_command(" Nomic-Embed-Text "),
                         "ollama pull nomic-embed-text")
        for bad in ("", "a b", "x;rm -rf", "../evil", "a:b:c"):
            with self.assertRaises(ValueError):
                pull_command(bad)


class TestOllamaClient(unittest.TestCase):
    def setUp(self):
        FakeOllama.pulled = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()
        self.client = OllamaClient(
            f"http://127.0.0.1:{self.server.server_port}", timeout=3)

    def tearDown(self):
        self.server.shutdown()

    def test_tags_ps_status(self):
        tags = self.client.tags()
        self.assertEqual(tags[0]["name"], "qwen2.5:7b")
        self.assertEqual(tags[0]["size_gb"], 4.7)
        running = self.client.ps()
        self.assertEqual(running[0]["size_vram_gb"], 4.5)
        st = self.client.status()
        self.assertTrue(st["reachable"])
        self.assertEqual(len(st["installed"]), 2)
        self.assertEqual(len(st["running"]), 1)

    def test_pull_stream_and_error(self):
        seen = []
        result = self.client.pull("qwen2.5:7b", progress=seen.append)
        self.assertEqual(result["status"], "success")
        self.assertEqual(FakeOllama.pulled, ["qwen2.5:7b"])
        self.assertTrue(any(o.get("completed") == 50 for o in seen))
        with self.assertRaises(OllamaError):
            self.client.pull("nope:1b")

    def test_unreachable_honest(self):
        dead = OllamaClient("http://127.0.0.1:1", timeout=1)
        with self.assertRaises(OllamaError) as cm:
            dead.tags()
        self.assertIn("连不上 Ollama", str(cm.exception))
        self.assertIn("没有拉取", str(cm.exception))
        st = dead.status()
        self.assertFalse(st["reachable"])
        self.assertEqual(st["installed"], [])
        self.assertTrue(st["error"])


DIAMOND = {
    "name": "菱形", "goal": "测试",
    "nodes": [
        {"id": "a", "role": "规划", "task": "定计划", "depends_on": []},
        {"id": "b", "role": "执行", "task": "做左边", "depends_on": ["a"]},
        {"id": "c", "role": "研究", "task": "做右边", "depends_on": ["a"]},
        {"id": "d", "role": "汇总", "task": "合并", "depends_on": ["b", "c"]},
    ],
}


class TestAgentWorkflow(unittest.TestCase):
    def test_roles_and_default(self):
        names = [r["name"] for r in AGENT_ROLES]
        for role in ("规划", "执行", "审查"):
            self.assertIn(role, names)
        wf = default_workflow("写一份周报")
        self.assertEqual(topo_order(wf),
                         ["plan", "execute", "review", "summary"])
        with self.assertRaises(ValueError):
            default_workflow("  ")

    def test_topo_diamond_and_cycle(self):
        order = topo_order(validate_workflow(DIAMOND))
        self.assertEqual(order[0], "a")
        self.assertEqual(order[-1], "d")
        self.assertLess(order.index("b"), order.index("d"))
        cyclic = {"nodes": [
            {"id": "x", "role": "规划", "task": "t", "depends_on": ["y"]},
            {"id": "y", "role": "执行", "task": "t", "depends_on": ["x"]}]}
        with self.assertRaises(ValueError) as cm:
            validate_workflow(cyclic)
        self.assertIn("环", str(cm.exception))

    def test_validate_errors(self):
        bad_cases = [
            {"nodes": []},
            {"nodes": [{"id": "a", "role": "规划", "task": "t",
                        "depends_on": ["不存在"]}]},
            {"nodes": [{"id": "a", "role": "规划", "task": "t",
                        "depends_on": ["a"]}]},
            {"nodes": [{"id": "a", "role": "不存在的角色", "task": "t"}]},
            {"nodes": [{"id": "a", "role": "规划", "task": "t"},
                       {"id": "a", "role": "执行", "task": "t"}]},
        ]
        for wf in bad_cases:
            with self.assertRaises(ValueError):
                validate_workflow(wf)
        # 自定义角色带 system_prompt 可过
        ok = validate_workflow({"nodes": [
            {"id": "a", "role": "我的角色", "task": "t",
             "system_prompt": "你是测试员"}]})
        self.assertEqual(ok["nodes"][0]["role"], "我的角色")

    def test_run_with_runner_upstream(self):
        def runner(node, upstream, role):
            return f"{node['id']}({role['name']})<-{sorted(upstream)}"
        rec = run_workflow(DIAMOND, runner=runner)
        self.assertTrue(rec["ok"])
        self.assertFalse(rec["offline"])
        self.assertIn("['b', 'c']", rec["nodes"]["d"]["output"])
        self.assertEqual(rec["nodes"]["a"]["status"], "ok")

    def test_failure_isolation(self):
        def runner(node, upstream, role):
            if node["id"] == "b":
                raise RuntimeError("左边炸了")
            return f"{node['id']} done"
        rec = run_workflow(DIAMOND, runner=runner)
        self.assertFalse(rec["ok"])
        self.assertEqual(rec["nodes"]["b"]["status"], "failed")
        self.assertIn("左边炸了", rec["nodes"]["b"]["error"])
        self.assertEqual(rec["nodes"]["c"]["status"], "ok")  # 无关分支继续
        self.assertEqual(rec["nodes"]["d"]["status"], "skipped")
        self.assertIn("b", rec["nodes"]["d"]["error"])

    def test_offline_placeholder_honest(self):
        rec = run_workflow(default_workflow("做个东西"),
                           backend=Backend("demo", "", "演示"))
        self.assertTrue(rec["ok"])
        self.assertTrue(rec["offline"])
        for r in rec["nodes"].values():
            self.assertEqual(r["status"], "offline_placeholder")
            self.assertIn("离线占位", r["output"])
            self.assertIn("不是模型回答", r["output"])

    def test_json_roundtrip_and_records(self):
        wf = validate_workflow(DIAMOND)
        self.assertEqual(workflow_from_json(workflow_to_json(wf)), wf)
        with self.assertRaises(ValueError):
            workflow_from_json("{不是json")
        with TemporaryDirectory() as d:
            path = save_workflow(wf, Path(d) / "wf.json")
            self.assertEqual(load_workflow(path), wf)
            runs = Path(d) / "runs.jsonl"
            run_workflow(wf, runner=lambda n, u, r: "ok",
                         record_path=runs)
            run_workflow(wf, runner=lambda n, u, r: "ok2",
                         record_path=runs)
            records = list_run_records(runs)
            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["workflow"], "菱形")
        self.assertEqual(list_run_records("/nonexistent/x.jsonl"), [])


class TestCLI12(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(argv)
        return code, buf.getvalue()

    def test_catalog_and_pull_cmd(self):
        code, out = self.run_cli(["catalog", "--use", "编程",
                                  "--max-size", "5"])
        self.assertEqual(code, 0)
        self.assertIn("qwen2.5-coder:7b", out)
        code, out = self.run_cli(["pull-cmd", "qwen2.5:7b"])
        self.assertEqual((code, out.strip()),
                         (0, "ollama pull qwen2.5:7b"))
        code, _ = self.run_cli(["pull-cmd", "a;rm"])
        self.assertEqual(code, 1)

    def test_agent_cli_offline(self):
        code, out = self.run_cli(["agent-run", "--goal", "写周报",
                                  "--offline", "--no-record"])
        self.assertEqual(code, 0)
        self.assertIn("离线占位", out)
        self.assertIn("plan", out)
        code, out = self.run_cli(["agent-roles"])
        self.assertIn("审查", out)
        with TemporaryDirectory() as d:
            path = str(Path(d) / "wf.json")
            code, _ = self.run_cli(["agent-template", "目标X",
                                    "--out", path])
            self.assertEqual(code, 0)
            code, out = self.run_cli(["agent-validate", path])
            self.assertEqual(code, 0)
            self.assertIn("plan → execute", out)

    def test_ollama_status_unreachable_cli(self):
        code, out = self.run_cli(
            ["ollama-status", "--base-url", "http://127.0.0.1:1"])
        self.assertEqual(code, 1)
        self.assertIn("不可达", out)


if __name__ == "__main__":
    unittest.main()
