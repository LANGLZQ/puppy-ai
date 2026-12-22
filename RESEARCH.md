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

## v1.2 逐家抽优点（2026-12-22 加强轮：模型库 + 智能体）
来源：网络横评/API 参考（howtocodepage、mljourney、serverman 的 Ollama
管理 API 与 CLI 速查；hackingpc/az9713 的 LM Studio 指南；aihubhq/
freakyjolly 的 Jan 评测；hermesatlas/hermesagents/orbitbuilder 的
hermes-agent 指南；quidproquo/discoverybook 的多智能体框架对比）+
GitHub（ollama/ollama 模型库标签与大小、janhq/jan、
NousResearch/hermes-agent、Significant-Gravitas/AutoGPT 及
agent-reviews 对其图执行引擎的评审）。只学优点自写，不抄代码/数据表；
目录大小为自写约数，以 Ollama 模型库为准。
- Ollama：模型库 family:tag 目录、一条命令 pull、list 已装 vs ps 运行中、
  /api/tags、/api/ps、/api/pull 流式进度 → 内置 32 条模型目录、
  `pull-cmd` 生成可复制命令、`ollama-pull` 真请求 /api/pull 流式进度、
  `ollama-status` 已装+运行中（显存/到期），端点不可达诚实报错。
  没做：自建模型注册表/推送、Modelfile 创建、云端模型。
- LM Studio：Discover 按家族/大小/量化/许可证筛选、下载进度、硬件适配
  → 目录按用途/大小/参数量/许可证筛选搜索、建议内存提示。
  没做：MLX 引擎、GPU 层数精细调节、硬件自动探测。
- Jan：Hub 的 Fits/May be slow/Won't fit 适配徽章、离线隐私、自定义助手
  → 每条目录给建议内存（大小×1.5+2GB）、运行状态面板明说后端情况。
  没做：内置推理引擎、MCP、云端供应商接入（与离线定位冲突）。
- hermes-agent（NousResearch）：角色化子任务分工、并行子智能体、
  持久记忆/技能、OpenAI 兼容 API → 智能体角色预设（规划/研究/执行/
  审查/写作/汇总）+ 运行记录落盘；API 兼容 v1.0 已有。
  没做：自主工具调用循环、技能自生成、多平台消息网关、沙箱执行。
- AutoGPT：工作流=DAG 图、节点=块、依赖边、图执行引擎、执行历史
  → DAG 工作流（节点=角色任务、depends_on 边、拓扑执行、失败隔离、
  下游跳过、无关分支继续）、JSON 导入导出、运行记录 JSONL。
  没做：可视化拖拽编辑器、90+ 集成块、市场、定时/webhook 触发。
- CrewAI / LangGraph：规划-执行-审查角色流水线、状态在节点间传递
  → 默认工作流规划→执行→审查→汇总，上游产出注入下游提示词；
  每步可对接本地模型真推理，无后端离线占位诚实标注。
  没做：条件边/循环修订、并行同层执行、人工审批门。

## v1.3 逐家抽优点（2026-12-22 晚上轮：知识库混合检索 + 下载队列）
来源：网络横评（ai-tools-compared《Best Free Local LLM Chatbots 2026》、
locul.ai、vdf.ai、exploreai.directory 本地 AI 横评，覆盖 LM Studio/Ollama/
Open WebUI/Jan/AnythingLLM/GPT4All/KoboldCpp/Msty/LocalAI/llamafile）+
RAG 专题（Open WebUI RAG 调优：chunk 1024/overlap 100、hybrid BM25+vector+
rerank、TopK；AnythingLLM chunk 1000/overlap 20、内置 embedder；
Ollama embedding 模型 nomic-embed-text/embeddinggemma）。只学机制自写。
- Open WebUI：chunk+overlap、hybrid search（BM25+向量+重排）、知识库集合
  → 段落/句界切块+重叠、BM25+TF-IDF 融合检索（无 embedding 模型，
  诚实标注词面余弦非语义）、kb-stats/prune 管理索引。
  没做：cross-encoder 重排、向量库、多用户权限。
- AnythingLLM：workspace 文档为中心、增量加文档、内置 embedder
  → 增量索引（哈希未变跳过、变了替换）。没做：内置 embedding 引擎、
  PDF/OCR 解析（仍只索引文本类文件）。
- LM Studio：模型浏览器排队下载、硬件适配提示 → 下载队列
  （去重/顺序/失败隔离/重试）。没做：并行下载、限速、MLX。
- Ollama：embedding 模型与 /api/embed、一条命令拉模型 → 路线 v1.4 接
  embedding 做真语义检索；本轮不假装已有。没做：云端模型/付费层（故意）。
- Jan/GPT4All/KoboldCpp/Msty：离线隐私、低配可用 → 保持纯标准库、
  无遥测无账号；不学付费云层与遥测默认开。
