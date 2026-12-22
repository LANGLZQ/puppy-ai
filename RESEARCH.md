# 搜索记录与学到的优点（2026-12-22）

## 来源
- 网页横评：toolsdepth / bestaifor / llmcostlab《Ollama vs LM Studio vs GPT4All 2026》、
  yomxxx《2026 本地 AI 工具横评》、syncbricks / dev.to《Ollama vs LM Studio vs
  llama.cpp vs vLLM》、Kunavo / agentlist《AnythingLLM vs Open WebUI》。
- GitHub 生态：ollama/ollama、ggml-org/llama.cpp、nomic-ai/gpt4all、
  vllm-project/vllm、huggingface/transformers、Mintplex-Labs/anything-llm、
  open-webui/open-webui。

## 学了什么 → 落地
- Ollama：一条命令拉模型、后台服务、OpenAI 兼容 API → 自动检测 11434 并对接，
  API 服务同样 OpenAI 兼容。
- LM Studio：图形化模型浏览/聊天、本地 server 1234 → GUI 四页签 + 检测 1234。
- llama.cpp：GGUF 引擎本体、llama-server 8080、精细参数 → GGUF 头解析、
  温度/上下文参数、检测 8080。
- GPT4All：LocalDocs 文档问答、新手友好 → 本地知识库带引用问答。
- AnythingLLM：workspace=知识库、开箱 RAG → 知识库索引/检索/引用。
- Open WebUI：聊天界面、模型切换 → 聊天历史/系统提示词。
- vLLM：高吞吐服务 → 自定义 base-url 可接其 OpenAI 接口（不做生产级吞吐）。

## 不学
广告、会员、遥测默认开、云端锁定。无模型时诚实演示模式，不假装 AI。

## v1.1 逐家抽优点（2026-12-22 加强轮）
来源补充：inventivehq《Ollama vs LM Studio vs llama.cpp》、
clonzone《Ollama vs LM Studio vs Jan vs GPT4All》、
agenticwire《Ollama Alternatives》、aiproductivity《Best Local LLM Tools 2026》。
- Ollama：模型库一条命令 pull、后台服务、OpenAI 兼容 API →
  `search-hf`/`hf-files`/`download` 一条命令找并下 GGUF，API 保持兼容。
- LM Studio：图形化模型浏览/下载、并排对比、预设 →
  GUI 下载直链+进度、多模型对比、参数预设保存/应用。
- llama.cpp：引擎精细参数（top_k/repeat_penalty/seed/上下文）→
  ChatParams 全参数透传 Ollama options 与 OpenAI 兼容请求，自动钳制。
- GPT4All：LocalDocs 文档问答、新手友好 → 知识库带引用问答（v1.0 已有，
  本轮后端检测新增 GPT4All 4891）。
- vLLM：高吞吐并发服务 → 多模型对比并发执行、API 线程服务器；
  不冒充生产级吞吐，自定义 base-url 仍可接真 vLLM。
- Jan：隐私离线优先 → `privacy` 自检明说数据位置/无遥测/无账号，
  预设与历史只存本机；后端检测新增 Jan 1337。
- LocalAI：多后端全家桶网关 → 统一检测 Ollama/LM Studio/llama.cpp/
  LocalAI/Jan/GPT4All，一个入口对接全部。
