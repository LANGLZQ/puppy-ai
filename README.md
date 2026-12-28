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
python puppy_ai.py catalog --use 编程 --max-size 5  # 模型库目录筛选
python puppy_ai.py pull-cmd qwen2.5:7b    # 生成可复制的 ollama pull 命令
python puppy_ai.py ollama-pull qwen2.5:7b # 通过本地 Ollama 真拉取（流式进度）
python puppy_ai.py ollama-status          # 已装(/api/tags)+运行中(/api/ps)
python puppy_ai.py status                 # 运行状态面板：后端+已装+运行中
python puppy_ai.py agent-run --goal "写一份周报"  # 智能体 DAG：规划→执行→审查→汇总
python puppy_ai.py agent-template "目标" --out wf.json  # 导出工作流 JSON 再改
python puppy_ai.py agent-history          # 智能体运行记录
python puppy_ai.py kb-index ~/文档 --chunk 1000 --overlap 100  # 增量索引（未变跳过）
python puppy_ai.py kb-search "ZIP 修复" --mode hybrid  # BM25+TF-IDF 混合检索
python puppy_ai.py kb-stats             # 知识库统计/失效来源
python puppy_ai.py kb-prune --yes       # 清失效来源索引（不删源文件）
python puppy_ai.py queue-add https://…/model.gguf  # 下载队列：入队
python puppy_ai.py queue-run            # 顺序下载，失败隔离；--retry-failed 重试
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
- 模型库目录（v1.2）：内置 32 条常用开源模型（参数量/约量化/大小/用途/
  许可证提示/建议内存），按用途/大小/参数量/许可证筛选；一键生成
  `ollama pull xxx` 命令，或经本地 Ollama /api/pull 真拉取（流式进度）。
- 运行状态面板（v1.2）：后端检测 + Ollama 已装模型（/api/tags）+
  运行中模型（/api/ps，显存/到期）；端点不可达诚实报错。
- 智能体工作流（v1.2）：角色预设（规划/研究/执行/审查/写作/汇总）+
  DAG 工作流（依赖边、拓扑执行、环检测、失败隔离），每步对接本地模型
  真推理或离线占位诚实标注；工作流 JSON 导入导出、运行记录。
  GUI 六页签：聊天/模型/模型库/智能体/知识库/设置。

- 知识库（v1.3）：段落/句界切块+重叠、增量索引（哈希跳过未变）、
  BM25+TF-IDF 混合检索、统计与失效索引清理；下载队列（去重/顺序/
  失败隔离/重试）。GUI 知识库页可直接混合检索与看统计。

## 诚实短板（v1.5）

- 模型目录大小/量化是约数（默认约 Q4），以 Ollama 模型库页面为准；
  许可证只是提示，下载/商用前查模型页；目录不自动联网更新。
- 智能体是编排层：无工具调用、无自主循环、无条件边/并行同层执行、
  无可视化拖拽编辑器；产出质量取决于所连本地模型。
- Ollama 拉取依赖本机已装并启动 Ollama；本软件不自带推理引擎/权重。
- 知识库是 BM25+TF-IDF 词面混合检索（非 embedding 语义向量）；
  下载队列顺序执行不支持并行/限速；GUI 未在真机（Win/Mac）验证（Xvfb 冒烟过）。

## 硬件参考

7B Q4 量化约 4-5GB，16GB 内存可跑；内存小选 1.5B/3B。速度由硬件与模型决定。

## 路线图

v1.4 embedding 语义检索（接 Ollama embedding 模型）/智能体工具调用/语音 →
v2.0 工作台内嵌+安卓版。

## 记忆库（v1.4）
跨会话持久记忆：`python -m aicore.memory add "主人偏好深色界面" --category preference`、
`recall "喜欢什么界面"`、`prompt "问题"`（拼注入提示词）、`stats/prune/delete --yes/export/import/gui`。
分类 事实/偏好/决策/事件，重要性+遗忘衰减，`<private>…</private>` 不入库。
诚实：词面+同义召回，非语义向量。

## v1.5 新增（caveman 省token）
- `python puppy_ai.py caveman compress log.txt --budget 4096 --store .cave-store`：格式压缩+报告+原文 handle。
- `python puppy_ai.py caveman messages chat.json --budget 8192 --keep-recent 6`：对话去重+早期摘要。
- `python puppy_ai.py caveman budget file.txt --budget 4096 --reserve 1024`：预算预警。GUI「省Token」页签。
- 短板：token 为启发式估算（非真分词）；日志折叠/摘要/注释剥离有损，报告逐项标注。

## 专业工具箱 pro（2026-12-23 助手四轮，未升版）
- `python puppy_ai.py pro fit --params 7 --quant Q4_K_M --memory 16 --bandwidth 448`：硬件适配估算（权重/KV/开销分账、能不能跑、推荐量化、速度估算；估算非实测）。
- `python puppy_ai.py pro fit-catalog --memory 16 --use 编程`：按内存从模型目录筛能跑的。
- `python puppy_ai.py pro embed-index ~/文档` / `pro embed-search "问题"` / `pro embed-stats`：Ollama embedding 语义检索（需先 `ollama pull nomic-embed-text`；无后端诚实报错）。
- `python puppy_ai.py pro json-check @out.txt --schema schema.json` / `pro json-payload schema.json --style openai`：结构化输出提取+Schema 校验+请求载荷生成（事后校验，非约束解码）。
- `python puppy_ai.py pro tools` / `pro tool-call '{"name":"calc","arguments":{"expression":"1+2"}}' --root ~/文档`：安全只读工具调用（无 shell/无写/防路径穿越）。
- `python puppy_ai.py pro gui`：硬件适配估算小窗口。

## 实验室 lab（2026-12-23 晚轮，未升版）
- `python puppy_ai.py lab eval-template --out cases.json` 后改用例，
  `lab eval cases.json --models qwen2.5:7b,llama3.1:8b --report report.md`：
  多模型同题断言判分（contains/regex/JSON/延迟等 11 种）、TTFT 与延迟
  p50/p90、失败隔离。诚实：自备小用例回归评测，非学术基准；`--demo`
  只验证流程，不是真模型成绩。
- `python puppy_ai.py lab guard @外部文本.txt`：注入话术/疑似密钥（脱敏）/
  不可见字符启发式扫描，风险分级（高风险 exit 1 建议人工审批）；
  `lab wrap @文件` 把不可信内容定界包裹成数据段。低分不等于安全。
- `python puppy_ai.py lab doctor`：后端/磁盘/模型目录/数据文件只读体检+建议。
- `python puppy_ai.py lab modelfile qwen2.5:7b --name puppy --system "你是小狗助手"`：
  生成 Ollama Modelfile 与 create 命令（只生成不执行）。
- `python puppy_ai.py lab gui`：注入扫描/体检小窗口。
