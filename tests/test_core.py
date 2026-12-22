import json
import struct
import sys
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aicore.core import (Backend, ChatParams, KnowledgeBase, chat_once,
                         chat_stream, guess_params, guess_quant,
                         make_api_server, parse_gguf_header, parse_sse_line,
                         probe_backend, scan_models)


def write_fake_gguf(path: Path):
    def s(text):
        b = text.encode()
        return struct.pack("<Q", len(b)) + b
    kvs = [
        (b"general.name", 8, s("Qwen-Test-7B")),
        (b"general.architecture", 8, s("qwen2")),
        (b"qwen2.context_length", 4, struct.pack("<I", 32768)),
    ]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 100, len(kvs)))
        for key, vtype, val in kvs:
            f.write(struct.pack("<Q", len(key)) + key)
            f.write(struct.pack("<I", vtype) + val)
        f.write(b"\0" * 1024)


class MockOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"models": [{"name": "qwen-test:7b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length))
        assert req["model"] == "qwen-test:7b"
        self.send_response(200)
        self.end_headers()
        for piece in ("你好", "，我是", "本地模型"):
            line = json.dumps({"message": {"content": piece},
                               "done": False}) + "\n"
            self.wfile.write(line.encode())
        self.wfile.write(json.dumps(
            {"message": {"content": ""}, "done": True}).encode() + b"\n")


class TestModels(unittest.TestCase):
    def test_guess(self):
        self.assertEqual(guess_quant("qwen2.5-7b-q4_k_m.gguf"), "Q4_K_M")
        self.assertEqual(guess_params("llama-3.1-8B-Q8_0.gguf"), "8B")

    def test_scan_gguf(self):
        with TemporaryDirectory() as d:
            write_fake_gguf(Path(d) / "qwen-7b-q4_k_m.gguf")
            (Path(d) / "readme.txt").write_text("x")
            models = scan_models([d])
            self.assertEqual(len(models), 1)
            m = models[0]
            self.assertEqual(m.name, "Qwen-Test-7B")
            self.assertEqual(m.arch, "qwen2")
            self.assertEqual(m.context, 32768)
            self.assertEqual(m.quant, "Q4_K_M")

    def test_bad_gguf(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "bad.gguf"
            p.write_bytes(b"NOPE1234")
            self.assertEqual(parse_gguf_header(p), {})


class TestChat(unittest.TestCase):
    def test_demo_labeled(self):
        text = chat_once(Backend("demo", "", "演示"),
                         "demo", [{"role": "user", "content": "你好"}])
        self.assertIn("演示模式", text)
        self.assertIn("不是 AI", text)

    def test_sse_parse(self):
        line = 'data: {"choices":[{"delta":{"content":"你"}}]}'
        self.assertEqual(parse_sse_line(line), "你")
        self.assertIsNone(parse_sse_line("data: [DONE]"))

    def test_mock_ollama_stream(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), MockOllama)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            backend = probe_backend("ollama", base, "Mock")
            self.assertTrue(backend.available)
            self.assertEqual(backend.models, ["qwen-test:7b"])
            pieces = list(chat_stream(
                backend, "qwen-test:7b",
                [{"role": "user", "content": "hi"}], ChatParams()))
            self.assertEqual("".join(pieces), "你好，我是本地模型")
        finally:
            server.shutdown()


class TestKB(unittest.TestCase):
    def test_search_and_citation(self):
        with TemporaryDirectory() as d:
            (Path(d) / "a.md").write_text(
                "小狗压缩工具支持七种格式，带密码箱。", encoding="utf-8")
            (Path(d) / "b.md").write_text(
                "今天天气晴朗，适合散步。", encoding="utf-8")
            kb = KnowledgeBase()
            self.assertGreaterEqual(kb.index_paths([d]), 2)
            hits = kb.search("压缩工具密码箱")
            self.assertTrue(hits)
            self.assertTrue(hits[0]["source"].endswith("a.md"))
            msgs, cited = kb.ask_messages("压缩工具有什么功能")
            self.assertIn("[1]", msgs[0]["content"])
            self.assertTrue(cited)
            # 保存/加载往返
            p = Path(d) / "kb.json"
            kb.save(p)
            self.assertEqual(len(KnowledgeBase.load(p).chunks),
                             len(kb.chunks))


class TestAPI(unittest.TestCase):
    def test_openai_compatible(self):
        server = make_api_server(Backend("demo", "", "演示"), port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urllib.request.urlopen(base + "/v1/models") as r:
                data = json.loads(r.read())
            self.assertEqual(data["data"][0]["id"], "puppy-ai")
            body = json.dumps({"model": "puppy-ai", "messages": [
                {"role": "user", "content": "你好"}]}).encode()
            req = urllib.request.Request(
                base + "/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                data = json.loads(r.read())
            self.assertIn("演示模式",
                          data["choices"][0]["message"]["content"])
            # 流式
            body = json.dumps({"stream": True, "messages": [
                {"role": "user", "content": "hi"}]}).encode()
            req = urllib.request.Request(
                base + "/v1/chat/completions", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req) as r:
                text = r.read().decode()
            self.assertIn("[DONE]", text)
            self.assertIn("演示", text)
        finally:
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
