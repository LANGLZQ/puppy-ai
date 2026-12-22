import json, tempfile, unittest
from pathlib import Path
from aicore.core import DownloadQueue, KnowledgeBase, split_text
from aicore.cli import main as cli_main

class TestV13(unittest.TestCase):
    def test_split_overlap_and_bounds(self):
        text = "第一段内容。" * 60 + "\n\n" + "第二段说明。" * 60
        pieces = split_text(text, chunk_chars=200, overlap=40)
        self.assertGreater(len(pieces), 2)
        for start, end, piece in pieces:
            self.assertLess(end - start, 260)
            self.assertTrue(piece)
        # 相邻块有重叠（下一块起点 < 上一块终点）
        self.assertLess(pieces[1][0], pieces[0][1])

    def test_incremental_index_skip_and_replace(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.md"; f.write_text("压缩工具支持断点续传。", encoding="utf-8")
            kb = KnowledgeBase()
            self.assertGreaterEqual(kb.index_paths([d]), 1)
            n = len(kb.chunks)
            self.assertEqual(kb.index_paths([d]), 0)  # 未变跳过，不重复
            self.assertEqual(len(kb.chunks), n)
            self.assertEqual(kb.last_index_stats["skipped_unchanged"], 1)
            f.write_text("下载工具支持多线程与 BT。", encoding="utf-8")
            self.assertGreaterEqual(kb.index_paths([d]), 1)
            self.assertEqual(kb.last_index_stats["replaced_files"], 1)
            self.assertTrue(kb.search("多线程"))
            self.assertFalse(kb.search("断点续传"))

    def test_hybrid_search_modes_and_scores(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.md").write_text("小狗压缩工具支持 ZIP 修复与批量解压。", encoding="utf-8")
            Path(d, "b.md").write_text("小狗音乐是音序器，可以编曲。", encoding="utf-8")
            kb = KnowledgeBase(); kb.index_paths([d])
            for mode in ("hybrid", "bm25", "tfidf"):
                hits = kb.search("ZIP 修复", mode=mode)
                self.assertTrue(hits, mode)
                self.assertIn("a.md", hits[0]["source"])
                self.assertIn("bm25", hits[0]); self.assertIn("tfidf", hits[0])
            with self.assertRaises(ValueError):
                kb.search("x", mode="vector")

    def test_stats_prune_missing_and_old_format_load(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.md"; f.write_text("临时资料内容。", encoding="utf-8")
            kb = KnowledgeBase(); kb.index_paths([d])
            st = kb.stats(); self.assertEqual(st["sources"], 1)
            f.unlink()
            self.assertEqual(len(kb.stats()["missing_sources"]), 1)
            self.assertEqual(len(kb.prune_missing()), 1)
            self.assertEqual(len(kb.chunks), 0)
            # 旧版 kb.json（无 start/hash 字段）仍可加载
            p = Path(d) / "kb.json"
            p.write_text(json.dumps([{"source": "x.md", "index": 0,
                                      "text": "旧片段"}]), encoding="utf-8")
            self.assertEqual(len(KnowledgeBase.load(p).chunks), 1)

    def test_download_queue_dedupe_run_failure_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            q = DownloadQueue(Path(d) / "q.json")
            a = q.add("https://example.com/a.gguf", d)
            again = q.add("https://example.com/a.gguf", d)
            self.assertTrue(again["deduped"]); self.assertEqual(len(q.list()), 1)
            q.add("https://example.com/bad.gguf", d)
            q.add("https://example.com/c.gguf", d)
            def fake(url, dest, filename="", sha256="", progress=None):
                if "bad" in url: raise IOError("模拟失败")
                return {"path": str(Path(dest) / Path(url).name), "size": 3,
                        "sha256": "x", "resumed": False}
            rows = q.run(downloader=fake)
            self.assertEqual([r["status"] for r in rows],
                             ["done", "failed", "done"])
            self.assertEqual(q.retry_failed(), 1)
            q.remove(a["id"])
            self.assertEqual(len(q.list()), 2)
            with self.assertRaises(ValueError):
                q.add("http://example.com/x.gguf", d)  # 非本机 http 拒绝
            # 持久化往返
            self.assertEqual(len(DownloadQueue(Path(d) / "q.json").list()), 2)

    def test_cli_queue_and_kb_stats(self):
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["version"]), 0)
        self.assertIn("1.3.0", buf.getvalue())

if __name__ == "__main__":
    unittest.main()
