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

## v1.4 调研（2026-12-23 助手五C组：跨会话持久记忆）
真实搜索：claude-mem persistent memory、AI agent long-term memory Mem0 Zep Letta。
- claude-mem（thedotmack，Apache-2.0）：跨会话持久记忆、渐进披露（先紧凑索引
  再按 id 取详情，省 token）、<private> 隐私标签、引用 id、上下文注入可配置
  → 落地：分类记忆+注入拼装字数预算+#id 溯源+<private> 拒绝入库。
  没做：hooks 自动捕获工具调用、worker 服务/Web 查看器、Chroma 向量（需模型/服务）。
- Mem0：抽取事实、三作用域、语义+关键词+实体融合召回 → 落地：分类+重要性+
  词面/同义融合打分。没做：LLM 自动抽取（无内置模型时不假装）、图记忆付费层（不学）。
- Zep/Graphiti：时序知识图谱（事实何时为真）→ 落地：created/updated 时间+
  遗忘衰减。没做：实体关系图谱（成本高，留待评估）。
- Letta/MemGPT：核心/召回/归档分层、agent 自管记忆 → 落地：重要性分层+
  prune 归档式清理。没做：agent 自主改记忆（需接模型循环）。
- Cognee/LangMem 等：知识图谱记忆 → 只参考概念，未做图谱。
诚实：召回是词面+同义扩展，非语义向量；无自动捕获，需手动/调用方写入。
不学：云同步付费层、遥测、广告会员。只学机制自写，未复制代码。

## v1.5 轮换调研（2026-12-23 助手四D组：caveman 省token，只学优点自写）
- Caveman：按格式（JSON/日志/diff/代码）压缩工具输出、原文先存可回取、检测不调模型 → 落地格式压缩+原文 handle 回取；没做框架中间件自动拦截。
- LLMLingua/LongLLMLingua/LLMLingua-2（MIT）：小模型打分删低信息 token、预算控制器、问题感知 → 学预算驱动思路；没做模型打分（无权重，诚实标注启发式）。
- Selective Context：删低自信息词 → 学去冗余；没做熵打分。
- Routerly optimizers：session-dedup 无损去重、旧轮次摘要、headroom 预算、代码/URL/数字原样保留 → 落地去重/摘要/预算预警/围栏保留。
- 上下文预算实践：系统/历史/检索/工具/输出分账、留 slack → 落地 per-role 统计+reserve。
许可证：只学公开概念自写；有损压缩逐项标注，不冒充无损。

## 2026-12-23 助手四轮（专业工具箱 pro_tools，只学优点自写）
真实搜索（网络横评+GitHub 生态+专题）：
- 本地运行器横评：Ollama、LM Studio、Jan、GPT4All、Open WebUI、AnythingLLM、
  KoboldCpp、Msty、LocalAI、llama.cpp、LibreChat、Lemonade、Docker Model Runner
  （plugsky/altaitools/ai-tools-compared/vdf.ai/freakyjolly/byoklist 及
  GitHub awesome-ai-tools/curated-local-ai 清单）。
- 智能体框架：LangGraph、CrewAI、AutoGen、AutoGPT、hermes-agent
  （deploybase/dev.to/devplaybook/techplained 对比）。
- RAG/embedding 专题：Ollama /api/embed、nomic-embed-text 前缀、
  mxbai-embed-large/bge-m3/embeddinggemma、LanceDB/Chroma/FAISS/sqlite-vec、
  BM25+向量 RRF 融合、cross-encoder rerank（stackmindset/bitbytecore/runitlocal）。
- VRAM 计算器专题：runyard/llmhardware/sillectus/perfcalcpro
  （权重=params×bpw/8、KV=2×层×KV头×头维×上下文、可用比例、带宽速度上限）。
- 结构化输出专题：OpenAI Structured Outputs/Ollama format、JSON mode 与
  strict schema 与 tool calling 的区别、XGrammar/Outlines/llguidance 约束解码。

抽优点 → 落地（独立模块 aicore/pro_tools.py，CLI `pro …`）：
- LM Studio/Jan 硬件适配徽章 + VRAM 计算器分账 → `pro fit`（权重/KV/开销分账、
  perfect/fits/spill/wont_fit、推荐量化、带宽速度估算）与 `pro fit-catalog`
  按内存筛内置目录。没做：真机 GPU 探测、MLX、GPU 层数调节。
- Ollama embedding + Open WebUI/AnythingLLM 混合检索 → `pro embed-index/
  embed-search/embed-stats`（/api/embed 批量、nomic 前缀、模型一致性守卫、
  余弦检索、RRF 融合函数、哈希增量）。没做：向量数据库 ANN、rerank 模型、
  PDF/OCR；无后端诚实报错不冒充语义。
- OpenAI/Ollama structured outputs → `pro json-check/json-payload`
  （提取围栏/散文中的 JSON、Schema 子集校验带路径报错、生成两种请求载荷）。
  没做：约束解码本身（那是推理引擎的事），不保证模型输出一定合法。
- LangGraph tool node / CrewAI 工具生态 → `pro tools/tool-call` 安全只读工具
  （AST 白名单计算器、文本统计、受限目录读/列/搜，schema 校验参数、
  路径穿越与符号链接逃逸拒绝、可选审计日志）。没做：shell/写文件/联网工具
  （故意，安全优先）、自主工具循环。
不学：云端付费层、遥测默认开、广告会员、多用户 RBAC（单机定位不需要）。
许可证：只学公开机制与公式思路自写，未复制代码/数据表。

## 2026-12-23 晚轮（实验室 lab_tools，只学优点自写；叠加于 pro 之上不重复）
真实搜索 8 组（网络热门横评 + GitHub 生态 + 专题）：
- 本地运行器横评：LM Studio、Ollama、Open WebUI、Jan、AnythingLLM、GPT4All、
  KoboldCpp、Msty、LibreChat、LocalAI、Lemonade、Docker Model Runner、llama.cpp
  （ai-tools-compared/vdf.ai/altaitools/byoklist/freakyjolly/beancount/aigcwhy +
  GitHub av/awesome-llm-services、awesome-ai-tools/curated-local-ai、
  CastelDazur/awesome-local-ai）。
- 智能体/MCP 安全：PiBot（pibotspace/PiBot，沙箱+策略引擎+风险审批+回滚）、
  Atmosphere、sandbase-harness、spring-ai-playground（工具先测后上线、审批门、
  审计）、OWASP LLM01 注入/LLM06 过度代理、agent-guard（风险分级决策表）。
- RAG：Open WebUI（hybrid+rerank 默认关需开）、AnythingLLM（内置 embedder+
  LanceDB reranker、workspace、Query 模式只答文档）、RAGFlow（扫描件/表格）、
  LibreChat（消息搜索/多供应商）。本轮不重复 pro 的 embedding 与 v1.3 混合检索。
- 评测：promptfoo（用例+断言+延迟断言+对比报告）、EleutherAI
  lm-evaluation-harness（可复现基准）、llm-eval（同题并发多模型、TTFT/tok/s）、
  llama-bench（pp/tg 分账）、本地基准实践（TTFT/prefill/延迟方差）。
- Ollama 新面：Modelfile 烘焙系统提示+参数、structured output format、
  /api/embed、tool calling、vision images 字段（lmversity/pythondatabench）。

抽优点 → 落地（独立模块 aicore/lab_tools.py，CLI `lab …`，不改既有命令）：
- promptfoo/lm-eval/llm-eval → `lab eval-template/eval`：自备用例集 JSON、
  11 种断言（contains/not_contains/regex/not_regex/starts_with/equals/
  json_valid/json_path_equals/min_chars/max_chars/max_latency_ms）、
  多模型同题、失败隔离、TTFT+延迟 p50/p90+字/秒、md/json 报告。
  没做：学术基准题库（不冒充 MMLU 分数）、LLM 裁判打分、并发压测。
- OWASP/PiBot/agent-guard → `lab guard/wrap`：中英注入话术/索取系统提示/
  角色劫持/外发/破坏/命令执行/索取凭据/伪造批准 8 类规则+疑似密钥脱敏+
  不可见字符检测，风险分级与 require_approval 处置；不可信内容定界包裹
  （伪造结束标记中和）。诚实：启发式抓不全，低分≠安全，授权在模型之外。
  没做：沙箱执行、MCP 代理、自动拦截中间件（故意，先给证据与审批建议）。
- LM Studio/Ollama 状态面板 → `lab doctor`：Python/tkinter/磁盘/数据文件/
  模型目录/后端可用性只读体检+可执行建议，无后端如实报演示模式。
- Ollama Modelfile → `lab modelfile`：FROM+PARAMETER+SYSTEM 生成与
  create 命令，模型名防注入校验、三引号中和。没做：真执行 ollama create
  （只生成，用户确认后自己跑）、模板 TEMPLATE/ADAPTER。
不学：云端付费层、遥测默认开、广告会员、多用户 RBAC、GPT4All 已停更路线。
许可证：只学公开机制自写，未复制代码/题库/数据表。
