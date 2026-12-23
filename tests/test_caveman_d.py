"""v1.5 caveman 省token：格式压缩/去重/摘要/预算/原文回取。"""
import json
import tempfile
import unittest
from pathlib import Path

from aicore import caveman
from aicore.cli import main as cli_main


class TestCaveman(unittest.TestCase):
    def test_estimate_and_budget_levels(self):
        self.assertGreater(caveman.estimate_tokens("你好世界"), 0)
        self.assertEqual(caveman.budget_check("短", 1000)["level"], "ok")
        self.assertEqual(caveman.budget_check("字" * 900, 1000)["level"], "warn")
        over = caveman.budget_check([{"role": "user", "content": "字" * 2000}], 1000)
        self.assertEqual(over["level"], "over")
        self.assertIn("user", over["per_role"])

    def test_log_fold_keeps_errors(self):
        log = "\n".join([f"2026-12-23 08:00:{i:02d} INFO worker processed item {i} ok"
                         for i in range(30)] + ["ERROR disk full at /data/x"])
        r = caveman.compress_text(log)
        self.assertEqual(r["kind"], "log")
        self.assertIn("ERROR disk full", r["text"])
        self.assertLess(r["report"]["after_tokens_est"],
                        r["report"]["before_tokens_est"])
        self.assertTrue(any("有损" in n for n in r["notes"]))

    def test_json_compact_dedup_lossless(self):
        src = json.dumps({"items": [1, 1, 2, 2, 3], "name": "小狗"}, ensure_ascii=False)
        r = caveman.compress_text(src)
        self.assertEqual(json.loads(r["text"]), {"items": [1, 2, 3], "name": "小狗"})
        self.assertTrue(any("无损" in n for n in r["notes"]))

    def test_text_dedup_preserves_code_fence(self):
        text = ("这是一段重复的说明文字啊。\n这是一段重复的说明文字啊。\n"
                "```python\nx = 1  \n\n\n\ny = 2\n```\n")
        r = caveman.compress_text(text)
        self.assertEqual(r["text"].count("重复的说明"), 1)
        self.assertIn("x = 1  ", r["text"])  # 围栏原样

    def test_code_strip_comments_labeled_lossy(self):
        code = "# 注释一\ndef f():\n    return 1  \n\n\n\n# 注释二\n"
        r = caveman.compress_text(code, kind="code", strip_comments=True)
        self.assertNotIn("注释一", r["text"])
        self.assertTrue(any("有损" in n for n in r["notes"]))

    def test_messages_dedup_summarize_budget(self):
        msgs = [{"role": "system", "content": "你是助手"}]
        msgs += [{"role": "user", "content": "重复的问题内容在这里"}] * 4
        msgs += [{"role": "user", "content": "长" * 500 + " 结论是 42，路径 /tmp/a"}]
        msgs += [{"role": "assistant", "content": f"回复{i}"} for i in range(3)]
        r = caveman.compress_messages(msgs, budget_tokens=100000, keep_recent=3)
        contents = [m["content"] for m in r["messages"]]
        self.assertEqual(contents[0], "你是助手")
        self.assertEqual(contents[-1], "回复2")  # 最近原样
        self.assertTrue(any("摘要" in c for c in contents))
        self.assertLess(r["report"]["after_tokens_est"],
                        r["report"]["before_tokens_est"])
        self.assertIn("budget", r["report"])

    def test_original_store_roundtrip_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            handle = caveman.save_original("原文内容 abc", td)
            self.assertEqual(caveman.retrieve_original(handle, td), "原文内容 abc")
            with self.assertRaises(ValueError):
                caveman.retrieve_original("../etc", td)
            f = Path(td) / "log.txt"
            f.write_text("\n".join(f"INFO item {i} done ok" for i in range(20)),
                         encoding="utf-8")
            self.assertEqual(cli_main(["caveman", "compress", str(f),
                                       "--budget", "100"]), 0)
            self.assertEqual(cli_main(["caveman", "budget", str(f),
                                       "--budget", "10"]), 0)


if __name__ == "__main__":
    unittest.main()
