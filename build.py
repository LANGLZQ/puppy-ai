#!/usr/bin/env python3
"""PyInstaller 打包小狗 AI。"""
import subprocess, sys
cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onefile",
       "--windowed", "--name", "puppy-ai", "--collect-all", "aicore",
       "puppy_ai.py"]
print("Running:", " ".join(cmd))
raise SystemExit(subprocess.call(cmd))
