"""助手四轮 pro_tools 测试：适配估算/embedding/结构化/安全工具。"""
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aicore import pro_tools as pt  # noqa: E402


class TestFit(unittest.TestCase):
    def test_7b_q4_fits_16gb(self):
        r = pt.estimate_fit(7, "Q4_K_M", 8192, 16)
        self.assertEqual(r["verdict"], "perfect")
        self.assertGreater(r["weights_gb"], 4.0)
        self.assertLess(r["total_gb"], 7.0)
        self.assertEqual(r["recommended_quant"], "Q8_0")

    def test_70b_wont_fit_16gb_and_recommend_none(self):
        r = pt.estimate_fit(70, "Q4_K_M", 8192, 16)
        self.assertEqual(r["verdict"], "wont_fit")
        self.assertIsNone(r["recommended_quant"])

    def test_exact_kv_formula_and_speed(self):
        r = pt.estimate_fit(8, "Q4_K_M", 8192, 16, bandwidth_gbs=448,
                            layers=32, kv_heads=8, head_dim=128)
        self.assertAlmostEqual(r["kv_cache_gb"], 1.07, places=2)
        self.assertEqual(len(r["speed_est_tokens_s"]), 2)
        self.assertLess(r["speed_est_tokens_s"][0], r["speed_est_tokens_s"][1])

    def test_unified_usable_ratio_and_bad_inputs(self):
        r = pt.estimate_fit(7, memory_gb=16, unified=True)
        self.assertEqual(r["usable_gb"], 12.0)
        with self.assertRaises(ValueError):
            pt.estimate_fit(0)
        with self.assertRaises(ValueError):
            pt.estimate_fit(7, "Q9_X")

    def test_catalog_fit(self):
        rows = pt.catalog_fit(16, top=5)
        self.assertTrue(rows)
        self.assertTrue(all(r["verdict"] in ("perfect", "fits") for r in rows))
        self.assertGreaterEqual(rows[0]["params_b"], rows[-1]["params_b"])


class _FakeEmbed(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeEmbed.seen.append((self.path, body))
        inputs = body.get("input") or [body.get("prompt", "")]
        # 假向量：按关键词给方向，验证检索排序真走余弦
        vecs = [[1.0, 0.0] if "猫" in t else [0.0, 1.0] for t in inputs]
        payload = json.dumps({"embeddings": vecs}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):
        pass


class TestEmbed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), _FakeEmbed)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_embed_prefix_and_index_search_incremental(self):
        with tempfile.TemporaryDirectory() as d:
            doc = Path(d) / "a.md"
            doc.write_text("小猫喜欢晒太阳。\n\n汽车需要汽油。", encoding="utf-8")
            store = Path(d) / "v.json"
            emb = pt.OllamaEmbedder(self.url, "nomic-embed-text")
            r1 = pt.embed_index([str(doc)], store, emb, chunk_chars=10)
            self.assertEqual(r1["added"], 2)
            # nomic 前缀真的发出了
            sent = _FakeEmbed.seen[-1][1]["input"]
            self.assertTrue(all(s.startswith("search_document: ") for s in sent))
            r2 = pt.embed_index([str(doc)], store, emb, chunk_chars=10)
            self.assertEqual((r2["added"], r2["skipped_unchanged"]), (0, 2))
            vs = pt.VectorStore(store, model="nomic-embed-text")
            q = emb.embed(["猫"], kind="query")[0]
            self.assertTrue(_FakeEmbed.seen[-1][1]["input"][0]
                            .startswith("search_query: "))
            hits = vs.search_vector(q, top=1)
            self.assertIn("小猫", hits[0]["text"])
            self.assertEqual(vs.stats()["dim"], 2)

    def test_model_mismatch_refused(self):
        with tempfile.TemporaryDirectory() as d:
            store = Path(d) / "v.json"
            vs = pt.VectorStore(store, model="m1")
            vs.add(["x"], ["s"], [[1.0, 0.0]], "m1")
            vs.save()
            with self.assertRaises(pt.EmbedError):
                pt.VectorStore(store, model="m2")

    def test_unreachable_honest_error(self):
        emb = pt.OllamaEmbedder("http://127.0.0.1:1", timeout=1)
        with self.assertRaises(pt.EmbedError) as ctx:
            emb.embed(["hi"])
        self.assertIn("不假装", str(ctx.exception))

    def test_cosine_and_rrf(self):
        self.assertAlmostEqual(pt.cosine([1, 0], [1, 0]), 1.0)
        self.assertEqual(pt.cosine([1], [1, 2]), 0.0)
        fused = pt.rrf_fuse([["a", "b"], ["b", "c"]])
        self.assertEqual(fused[0]["id"], "b")


class TestStructured(unittest.TestCase):
    SCHEMA = {"type": "object", "required": ["name", "age"],
              "additionalProperties": False,
              "properties": {"name": {"type": "string", "minLength": 1},
                             "age": {"type": "integer", "minimum": 0},
                             "tags": {"type": "array",
                                      "items": {"enum": ["a", "b"]}}}}

    def test_extract_fenced_and_prose(self):
        self.assertEqual(pt.extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(pt.extract_json('结果是 {"a": "} 不是结束"} 完毕'),
                         {"a": "} 不是结束"})
        with self.assertRaises(ValueError):
            pt.extract_json("没有 JSON")

    def test_validate_ok_and_errors_with_paths(self):
        self.assertEqual(pt.validate_schema(
            {"name": "小狗", "age": 3, "tags": ["a"]}, self.SCHEMA), [])
        errs = pt.validate_schema({"age": -1, "extra": 1}, self.SCHEMA)
        joined = " ".join(errs)
        self.assertIn("$.name", joined)
        self.assertIn("$.age", joined)
        self.assertIn("$.extra", joined)
        # bool 不是 integer
        self.assertTrue(pt.validate_schema(
            {"name": "x", "age": True}, self.SCHEMA))

    def test_payload_styles(self):
        self.assertIn("format", pt.structured_payload(self.SCHEMA, "ollama"))
        p = pt.structured_payload(self.SCHEMA, "openai")
        self.assertTrue(p["response_format"]["json_schema"]["strict"])
        with self.assertRaises(ValueError):
            pt.structured_payload(self.SCHEMA, "nope")


class TestTools(unittest.TestCase):
    def test_calc_safe_and_rejects_code(self):
        r = pt.execute_tool("calc", {"expression": "(1+2)*3**2"})
        self.assertEqual(r["result"]["value"], 27)
        for bad in ["__import__('os')", "1;2", "x+1", "2**99999"]:
            self.assertFalse(pt.execute_tool("calc", {"expression": bad})["ok"],
                             bad)

    def test_read_list_search_within_root(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "note.md").write_text("小狗压缩工具\n第二行", encoding="utf-8")
            r = pt.execute_tool("read_text", {"path": "note.md"}, root=d)
            self.assertIn("小狗", r["result"]["text"])
            r = pt.execute_tool("list_dir", {}, root=d)
            self.assertEqual(r["result"]["entries"][0]["name"], "note.md")
            r = pt.execute_tool("search_text", {"query": "压缩"}, root=d)
            self.assertEqual(r["result"]["hits"][0]["line"], 1)

    def test_traversal_and_unknown_and_bad_args(self):
        with tempfile.TemporaryDirectory() as d:
            r = pt.execute_tool("read_text", {"path": "../secret.txt"}, root=d)
            self.assertFalse(r["ok"])
            self.assertIn("逃出", r["error"])
        self.assertFalse(pt.execute_tool("shell", {"cmd": "ls"})["ok"])
        self.assertFalse(pt.execute_tool("calc", {"expression": 1})["ok"])
        self.assertFalse(pt.execute_tool("calc", {"expression": "1",
                                                  "extra": 1})["ok"])

    def test_parse_openai_style_call(self):
        name, args = pt.parse_tool_call({"function": {
            "name": "calc", "arguments": '{"expression": "1+1"}'}})
        self.assertEqual((name, args), ("calc", {"expression": "1+1"}))
        name, _ = pt.parse_tool_call('{"name":"text_stats","arguments":{"text":"hi"}}')
        self.assertEqual(name, "text_stats")

    def test_text_stats(self):
        r = pt.execute_tool("text_stats", {"text": "你好 world\n第二行"})
        self.assertEqual(r["result"]["cjk_chars"], 5)
        self.assertEqual(r["result"]["lines"], 2)


class TestCLI(unittest.TestCase):
    def test_cli_smoke(self):
        self.assertEqual(pt.main(["fit", "--params", "7", "--memory", "16"]), 0)
        self.assertEqual(pt.main(["fit-catalog", "--memory", "16"]), 0)
        self.assertEqual(pt.main(["tools"]), 0)
        self.assertEqual(pt.main(
            ["tool-call", '{"name":"calc","arguments":{"expression":"2+3"}}']), 0)
        self.assertEqual(pt.main(["json-check", '{"a":1}']), 0)
        self.assertEqual(pt.main(["fit", "--params", "-1"]), 1)


if __name__ == "__main__":
    unittest.main()
