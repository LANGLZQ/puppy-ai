import hashlib
import json
import re
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aicore.core import (Backend, ChatParams, PresetStore, apply_role,
                         compare_models, download_model,
                         export_conversation, hf_resolve_url, privacy_report)

PAYLOAD = b"GGUF" + b"x" * 5000


class RangeServer(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        rng = self.headers.get("Range", "")
        m = re.match(r"bytes=(\d+)-", rng)
        if m:
            start = int(m.group(1))
            body = PAYLOAD[start:]
            self.send_response(206)
            self.send_header("Content-Range",
                             f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}")
        else:
            body = PAYLOAD
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestDownload(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), RangeServer)
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()
        self.url = (f"http://127.0.0.1:{self.server.server_port}"
                    "/qwen-7b-q4_k_m.gguf")

    def tearDown(self):
        self.server.shutdown()

    def test_resume_and_sha(self):
        with TemporaryDirectory() as d:
            part = Path(d) / "qwen-7b-q4_k_m.gguf.part"
            part.write_bytes(PAYLOAD[:2000])  # 模拟下了一半
            seen = []
            result = download_model(
                self.url, d, sha256=hashlib.sha256(PAYLOAD).hexdigest(),
                progress=lambda done, total: seen.append((done, total)))
            self.assertTrue(result["resumed"])
            self.assertEqual(Path(result["path"]).read_bytes(), PAYLOAD)
            self.assertTrue(seen)
            with self.assertRaises(FileExistsError):  # 不覆盖
                download_model(self.url, d)

    def test_bad_sha_and_scheme(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(IOError):
                download_model(self.url, d, sha256="0" * 64)
            self.assertFalse((Path(d) / "qwen-7b-q4_k_m.gguf").exists())
            with self.assertRaises(ValueError):
                download_model("http://example.com/m.gguf", d)

    def test_hf_url(self):
        url = hf_resolve_url("Qwen/Qwen2.5-7B-Instruct-GGUF",
                             "qwen2.5-7b-instruct-q4_k_m.gguf")
        self.assertIn("huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF"
                      "/resolve/main/", url)
        with self.assertRaises(ValueError):
            hf_resolve_url("bad", "../evil.gguf")


class TestPresetsRoles(unittest.TestCase):
    def test_roundtrip(self):
        with TemporaryDirectory() as d:
            store = PresetStore(Path(d) / "presets.json")
            self.assertTrue(any(r["name"] == "编程助手"
                                for r in store.all_roles()))
            store.save_role("我的角色", "你是测试员", 0.1)
            params = ChatParams(temperature=9, top_k=5)  # 超界应钳制
            store.save_params("精确", params)
            again = PresetStore(Path(d) / "presets.json")
            role = again.get_role("我的角色")
            p = apply_role(ChatParams(), role)
            self.assertEqual(p.system_prompt, "你是测试员")
            self.assertEqual(p.temperature, 0.1)
            got = again.get_params("精确")
            self.assertEqual(got.temperature, 2.0)
            self.assertEqual(got.top_k, 5)
            self.assertTrue(again.delete("role", "我的角色"))


class TestCompareExport(unittest.TestCase):
    def test_compare_demo_and_failure_isolation(self):
        results = compare_models(Backend("demo", "", "演示"),
                                 ["demo-a", "demo-b"], "你好")
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r["ok"] and "演示模式" in r["text"]
                            for r in results))
        self.assertTrue(all(r["chars"] > 0 for r in results))
        bad = compare_models(
            Backend("openai", "http://127.0.0.1:1", "坏后端"),
            ["m1"], "hi")
        self.assertFalse(bad[0]["ok"])

    def test_export_formats(self):
        msgs = [{"role": "user", "content": "问题"},
                {"role": "assistant", "content": "回答"}]
        with TemporaryDirectory() as d:
            md = export_conversation(msgs, Path(d) / "c.md")
            self.assertIn("## 你", Path(md).read_text(encoding="utf-8"))
            txt = export_conversation(msgs, Path(d) / "c.txt")
            self.assertIn("小狗 AI：回答", Path(txt).read_text(encoding="utf-8"))
            js = export_conversation(msgs, Path(d) / "c.json")
            self.assertEqual(json.loads(
                Path(js).read_text(encoding="utf-8"))["messages"], msgs)
            with self.assertRaises(ValueError):
                export_conversation(msgs, Path(d) / "c.pdf")

    def test_privacy(self):
        report = privacy_report()
        self.assertEqual(report["telemetry"], "无")
        self.assertIn("不出本机", report["network"])


if __name__ == "__main__":
    unittest.main()
