# 小狗 AI puppy-ai

本地大模型运行器：聊天、模型管理、本地知识库问答、OpenAI 兼容 API。
无广告、无账号、数据不出本机。

## 诚实说明

- **不自研大模型权重**，运行你自己下载的开源模型（如 Qwen、Llama、DeepSeek 的 GGUF 量化版）。
- 推理靠已安装的后端之一：[Ollama](https://ollama.com)（推荐，11434）、
  LM Studio（1234）、llama.cpp 的 `llama-server`（8080）。小狗 AI 自动检测连接。
- **没有后端/模型时只有明确标注的演示模式**，回复会写明「不是 AI 回答」，绝不假装。
- 知识库检索是 BM25 关键词检索（非向量语义），引用来源逐条标注。

## 快速开始

1. 装 Ollama，拉一个模型：`ollama pull qwen2.5:7b`（按你的内存选大小）。
2. 打开小狗 AI，顶部显示已连接后端即可聊天；或把 GGUF 放进 `~/models` 在「模型」页扫描。
3. 命令行：

```bash
python puppy_ai.py backends          # 检测后端
python puppy_ai.py scan ~/models     # 扫描模型文件
python puppy_ai.py chat "你好"        # 流式聊天
python puppy_ai.py kb-index ~/文档    # 索引知识库
python puppy_ai.py kb-ask "压缩工具有什么功能"   # 带引用问答
python puppy_ai.py serve --port 8766 # OpenAI 兼容 API: http://127.0.0.1:8766/v1
python puppy_ai.py search-hf qwen gguf   # 搜 Hugging Face 公开 GGUF 仓库
python puppy_ai.py hf-files Qwen/Qwen2.5-7B-Instruct-GGUF  # 看文件清单
python puppy_ai.py download Qwen/Qwen2.5-7B-Instruct-GGUF \
  --file qwen2.5-7b-instruct-q4_k_m.gguf   # 下载到 ~/models（续传+校验）
python puppy_ai.py roles             # 角色预设；chat --role 编程助手
python puppy_ai.py presets --save 精确 --temperature 0.2  # 参数预设
python puppy_ai.py compare "你好" --models qwen2.5:7b,llama3.1:8b  # 多模型对比
python puppy_ai.py chat "你好" --export 对话.md   # 对话导出 md/txt/json
python puppy_ai.py privacy           # 隐私自检
python puppy_ai.py gui               # 图形界面（默认）
```

## 功能

- 模型管理：扫描 GGUF/bin/safetensors/onnx，解析 GGUF 头（名称/架构/上下文），
  识别量化等级（Q4_K_M 等）与参数规模，大小展示。
- 后端对接：自动检测 Ollama / LM Studio / llama.cpp，流式输出；
  自定义 `--base-url` 可接 vLLM 等 OpenAI 兼容服务。
- 聊天：流式、历史保存、系统提示词、温度/上下文调节、深浅色。
- 知识库：索引 txt/md/代码等文件，BM25 检索，回答带 [编号] 引用与来源。
- API 服务：`/v1/models`、`/v1/chat/completions`（流式+非流式），
  其他小狗软件可直接调用。
- 模型下载（v1.1）：HF GGUF 搜索/清单、https 直链、断点续传、
  SHA256/大小/GGUF 头校验、不覆盖已有文件。只下公开模型，遵守其许可证。
- 角色预设（内置 6 个+自定义）、参数预设（温度/top_p/top_k/
  repeat_penalty/seed/上下文）、多模型并发对比（计时/字数）、
  对话导出 md/txt/json、隐私自检。
- 后端全家桶检测：Ollama/LM Studio/llama.cpp/LocalAI/Jan/GPT4All。

## 硬件参考

7B Q4 量化约 4-5GB，16GB 内存可跑；内存小选 1.5B/3B。速度由硬件与模型决定。

## 路线图

v1.2 向量语义检索 → v1.3 模型下载队列/速度限制 → v1.4 语音输入输出 →
v2.0 工作台内嵌+安卓版。
