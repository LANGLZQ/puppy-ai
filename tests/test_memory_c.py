import sys, tempfile, time, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aicore.memory import MemoryStore, decay, score_importance, tokenize

class T(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory(); self.s=MemoryStore(Path(self.d.name)/"m.json")
    def tearDown(self): self.d.cleanup()
    def test_add_recall(self):
        self.s.add("用户喜欢用 Python 写软件","preference"); self.s.add("今天下雨","event")
        h=self.s.recall("Python 偏好"); self.assertTrue(h); self.assertIn("Python",h[0]["text"])
    def test_synonym_recall(self):
        self.s.add("主人偏好深色界面","preference")
        self.assertTrue(self.s.recall("喜欢什么界面"))
    def test_private_rejected(self):
        r=self.s.add("<private>秘密地址</private>"); self.assertFalse(r["stored"]); self.assertEqual(self.s.stats()["total"],0)
    def test_private_stripped(self):
        self.s.add("公开事实 <private>秘密</private>","fact")
        self.assertNotIn("秘密",self.s.items[0]["text"])
    def test_secret_rejected(self):
        self.assertFalse(self.s.add("my password is abc")["stored"])
    def test_dedup(self):
        a=self.s.add("事实一"); b=self.s.add("事实一")
        self.assertTrue(b["dedup"]); self.assertEqual(self.s.stats()["total"],1)
    def test_importance(self):
        self.assertGreater(score_importance("记住:永远不要删","decision"),score_importance("也许吧","event"))
        self.assertEqual(score_importance("x","fact",2),1.0)
    def test_decay(self):
        self.assertAlmostEqual(decay(1,90),0.5,places=3)
        self.assertGreater(decay(1,90,access_count=5),decay(1,90))
    def test_prompt_budget(self):
        for i in range(5): self.s.add(f"Python 项目经验 {i} "+"长"*100,"fact")
        r=self.s.build_prompt("Python 项目",max_chars=200)
        self.assertLessEqual(len(r["prompt"]),400); self.assertGreater(r["dropped"],0)
    def test_prompt_empty_honest(self):
        r=self.s.build_prompt("火星"); self.assertEqual(r["prompt"],"")
    def test_delete_confirm(self):
        self.s.add("要删的")
        with self.assertRaises(ValueError): self.s.delete(all_=True)
        self.assertEqual(self.s.delete(all_=True,confirm=True)["deleted"],1)
    def test_delete_category(self):
        self.s.add("偏好甲","preference"); self.s.add("事实乙","fact")
        self.s.delete(category="preference",confirm=True); self.assertEqual(self.s.stats()["total"],1)
    def test_export_import(self):
        self.s.add("导出我","decision"); p=Path(self.d.name)/"e.json"; self.s.export(p)
        s2=MemoryStore(Path(self.d.name)/"m2.json"); r=s2.import_(p)
        self.assertEqual(r["added"],1); self.assertEqual(s2.import_(p)["skipped"],1)
    def test_prune(self):
        old=time.time()-86400*2000
        self.s.add("很旧的","event",importance=0.1,now=old); self.s.add("新的","fact")
        self.assertEqual(self.s.prune(dry_run=True)["removed"],1)
        self.assertEqual(self.s.stats()["total"],2)
        self.s.prune(); self.assertEqual(self.s.stats()["total"],1)
    def test_bad_category(self):
        with self.assertRaises(ValueError): self.s.add("x","nope")
    def test_recall_touch_strengthens(self):
        self.s.add("强化测试词条","fact"); self.s.recall("强化测试")
        self.assertEqual(self.s.items[0]["access_count"],1)
if __name__=="__main__": unittest.main()
