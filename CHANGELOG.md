# 更新日志

## 未升版 - 2026-12-23 晚轮（实验室 lab，叠加于 v1.5.0+pro 之上；小优化不升版）
- 实验室（独立模块 aicore/lab_tools.py，CLI `lab …`，不改既有命令行为）：
  模型评测 eval-template/eval（自备用例集、11 种断言、多模型同题、失败隔离、
  TTFT/延迟 p50·p90/字每秒、md/json 报告）、注入防护 guard/wrap（中英 8 类
  注入规则+疑似密钥脱敏+不可见字符、风险分级 require_approval、不可信内容
  定界包裹）、环境体检 doctor（后端/磁盘/模型/数据文件只读+建议）、
  Ollama Modelfile 生成（防注入校验，只生成不执行）、lab gui 小窗口。
  诚实标注：评测是自备小用例回归非学术基准，demo 非真成绩；guard 为启发式，
  低分不等于安全，高风险动作仍须人工确认。
- 测试 78 → 93（新增 test_lab_tools_f.py 15 个），全过；CLI/GUI 自我使用通过。

## 未升版 - 2026-12-23（助手四轮，叠加于 v1.5.0 之上；小优化不升版）
- 专业工具箱（独立模块 aicore/pro_tools.py，CLI `pro …`，不改既有命令行为）：
  硬件适配估算 fit/fit-catalog（权重+KV+开销分账、适配徽章、推荐量化、带宽速度估算）、
  Ollama embedding 语义检索 embed-index/search/stats（批量/nomic前缀/模型守卫/RRF/增量）、
  结构化输出 json-check/json-payload（JSON 提取+Schema 子集校验+载荷生成）、
  安全只读工具 tools/tool-call（计算器/文本统计/受限目录读列搜，防穿越，无 shell/无写）。
  诚实标注：适配为估算非实测、json 为事后校验非约束解码、无 embedding 后端时报错不冒充。
- 测试 60 → 78（新增 test_pro_tools_e.py 18 个），全过；CLI 自我使用通过。


## v1.5.0 - 2026-12-23（助手四D组，叠加于 v1.4.0 记忆库之上）
- caveman 省token（独立模块 aicore/caveman.py）：按格式压缩（JSON紧凑去重无损/日志折叠保ERROR/代码压缩/文本重复行去重保代码围栏）、对话上下文压缩（重复消息去重+早期轮次抽取式摘要+最近原样）、token预算统计与80%/100%预警、压缩前后对比报告、原文存取 handle 回取。诚实标注：token启发式估算非真分词，无损/有损逐项标注，无收益保留原文。
- CLI: caveman compress/messages/budget/retrieve/gui；GUI 新增「省Token」页签。测试 53→60 全过。

## v1.4.0 - 2026-12-23（助手五C组）
- 跨会话持久记忆库（对标 claude-mem/Mem0/Zep/Letta，独立模块 aicore/memory.py）：
  事实/偏好/决策/事件分类、重要性评分、遗忘曲线衰减（半衰期+召回强化）、
  词面+同义扩展召回（诚实标注非语义向量）、记忆注入提示词拼装（字数预算+
  #id 溯源）、导入导出合并去重、隐私删除（<private> 不入库、疑似密钥拒绝、
  删除需 --yes）、prune 清已遗忘。CLI: python -m aicore.memory add/recall/
  prompt/stats/prune/delete/export/import/gui。
- 测试 37 → 53（新增 test_memory_c.py 16 个），全过；CLI 自我使用通过。
## v1.3.0 - 2026-12-22（晚上轮）
- 知识库升级（Open WebUI/AnythingLLM 式 chunk+overlap+hybrid）：段落/句界
  优先切块（默认 1000 字、重叠 100，可调）、增量索引（文件哈希未变跳过、
  变了只替换该文件片段，不再重复堆片段）、BM25+TF-IDF 余弦混合检索
  （--mode hybrid/bm25/tfidf，分数与出处偏移量逐条展示）、kb-stats 统计、
  kb-prune 清失效来源索引（需 --yes，只清索引不删源文件）；旧 kb.json 兼容加载。
  诚实标注：TF-IDF 是词面余弦不是语义向量（无 embedding 模型时不冒充）。
- 下载队列（LM Studio/Ollama 排队下载式）：queue-add/list/run/remove，
  持久化、待下载去重、顺序执行、单项失败隔离继续下一项、--retry-failed
  重置失败项、移除只删队列记录不删已下文件；只接受 https（本机 http 除外）。
- GUI 知识库页：增量索引、混合检索输入框、统计按钮。
- 测试 31 → 37。

## v1.2.0 - 2026-12-22
- 模型库目录（Ollama/LM Studio/Jan 式）：内置 32 条常用开源模型
  （名称/参数量/约量化/大小/用途/许可证提示/建议内存，自写整理），
  按关键词/用途/大小/参数量/许可证筛选搜索；GUI 新增「模型库」页签。
- Ollama 端点对接：`pull-cmd` 生成可复制 `ollama pull xxx`；
  `ollama-pull` 真请求 /api/pull 流式进度；`ollama-status` 列
  /api/tags 已装 + /api/ps 运行中（显存/到期）；`status` 运行状态面板
  （全部后端检测+已装+运行中）。端点不可达诚实报错，不假装。
- 智能体工作流（hermes-agent/AutoGPT/CrewAI 式）：角色预设
  规划/研究/执行/审查/写作/汇总；DAG 工作流（节点=角色任务、依赖边、
  拓扑执行、环检测、失败隔离+下游跳过+无关分支继续）；每步对接本地
  模型真推理或离线占位诚实标注；工作流 JSON 导入导出、运行记录 JSONL。
  CLI：agent-roles/agent-template/agent-validate/agent-run/agent-history；
  GUI 新增「智能体」页签。
- 测试 15 → 31（新增目录筛选/pull 命令/假 Ollama 服务真测
  tags/ps/pull/不可达诚实报错/DAG 拓扑与失败隔离/JSON 往返/CLI 冒烟）。

## v1.1.0 - 2026-12-22
- 逐家抽优点加强：Ollama 模型库/API、LM Studio 图形化浏览、llama.cpp
  精细参数、GPT4All 文档问答、vLLM 高吞吐、Jan 隐私、LocalAI 全家桶网关。
- 模型下载管理：Hugging Face GGUF 搜索/文件清单、https 直链下载、
  断点续传（.part+Range）、进度、SHA256/大小/GGUF 头校验、不覆盖。
- 角色预设（内置 6 个+自定义保存）、参数预设保存/应用（温度/top_p/
  top_k/repeat_penalty/seed/上下文，自动钳制）。
- 多模型对比：同一问题并发问多个模型，计时/字数/字每秒，失败隔离。
- 对话导出 md/txt/json；隐私自检命令；后端检测新增 Jan(1337)/
  GPT4All(4891)，8080 标注 llama.cpp/LocalAI。
- GUI：角色选择、导出、对比、下载直链、参数预设保存/应用。

## v1.0.0 - 2026-12-22
- 首版：本地大模型运行器（不自研权重，运行用户下载的开源模型）。
- 模型扫描：GGUF 头解析（名称/架构/上下文）、量化/参数识别。
- 后端自动检测：Ollama / LM Studio / llama.cpp，流式聊天。
- 知识库：文件索引、BM25 检索、带引用问答。
- OpenAI 兼容 API 服务（流式+非流式）。
- 无后端时明确标注演示模式，不假装 AI。
- GUI 四页签（聊天/模型/知识库/设置）+ CLI 全套，深浅色。

