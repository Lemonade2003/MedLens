# 运行环境与数据边界

[项目首页](../README.md) · [技术笔记](README.md) · [实验复盘](design-review/README.md)

## 离线回放

在仓库根目录使用 uv。已在 Windows x64、Python 3.11 和独立环境中验证。其他平台的原生依赖与 ONNX 后端未做完整验证。

```bash
uv sync --locked
uv run --locked --offline python -m medlens.replay
uv run --locked --offline python -m medlens.replay --topic T21 --k 5
uv run --locked --offline python -m medlens.replay --json
uv run --locked --offline python -m unittest discover -s tests -q
uv run --locked --offline ruff check medlens scripts tests
```

先读 [replay.py](../medlens/replay.py) 和 [test_replay.py](../tests/test_replay.py)。回放固定初始候选与本地重排分数，不读取 API 配置。输出中的 `zh` 与 `en` 分别指用中文原问、英文译文对同一组候选重排。可选 `--k` 为 1–10，只影响检索评测，压缩与裁判数据属于另外两次冻结的实验。

| 文件 | 保留内容 | 复算过程 |
|---|---|---|
| [retrieval.jsonl](../examples/offline/retrieval.jsonl) | 30 道题各四路 Top 10 名次、重排分数、语言及 945 个分级标签 | 按同一 ID 融合，校验候选顺序，用保存的 logits 重排，再算 Hit、Recall、MRR、nDCG |
| [compression.jsonl](../examples/offline/compression.jsonl) | 50 题的正文长度、直接证据数及保留计数 | 用总 Token 数和总证据数分别计算降幅和保留率 |
| [judge.jsonl](../examples/offline/judge.jsonl) | 119 条开发样本的编号、变体类型、预标与预测 | 排除 3 条争议记录，计算错误检测 F1、配对率和四分类 Macro-F1 |

片段 ID 按题局部重编号，保留相同分数下的字典序。D001 在不同问题中可以代表完全不同的段落。检索等级 2 为能直接回答，1 为部分信息，0 为无支持。Recall 的分母是该问题在判定池中的全部 2 级片段。平均值按题计算。评测用的标签不参与候选排序。

## 完整实验环境

完整实验涉及由多个来源组成的知识快照、术语映射、预训练模型和受限的推理接口。仓库没有分发原始语料或下载凭证。只有自行准备兼容资产后才能运行相应模块。复制任意 PDF 或换一套模型时要调整数据适配器和实验配置，历史校验摘要也不再适用。

| 本地路径或配置 | 用途 |
|---|---|
| `data/knowledge/` | MedlinePlus、Health3、国内 PDF 和网页、国际机构网页及 AI 整理材料。文件清单、定位字段和加载约定见[加载笔记](01-data-loading.md) |
| `data/terminology/synonyms/` | `concepts.jsonl`、`aliases.jsonl`、`ambiguous_terms.csv`。用于词典分词及安全扩展 |
| `data/baseline_chunks/` | 清洗前的本地参照快照，用于清洗分块对比 |
| `models/bge-m3/` | tokenizer.json、onnx/model.onnx 及其外部权重。模型目录可用进程环境变量 `MEDLENS_BGE_DIR` 指定。分块仍读取项目下的 tokenizer |
| `models/bge-reranker-v2-m3/` | tokenizer.json 与 onnx/model_int8.onnx。可用进程环境变量 `MEDLENS_RERANK_DIR` 指定 |
| `data/indexes/` | 本地构建的 FAISS、BM25S 索引和映射，勿加载来源不明的索引 |
| `data/benchmark/`、`data/qa/` | 各阶段生成的实验快照、缓存和含原文的本地交互页面，未随 Git 仓库分发 |

评测模块也引用未公开的测试题卡、参考材料与留出变体。记录见[复盘](design-review/19-judge-benchmark.md)。完整实验按具体快照校验，缺少这些文件时，仅使用公开版的回放入口。通用测试使用合成词典和模拟客户端，依赖完整快照的回归测试会跳过。请勿将模拟词典当成生产术语库。

### 已备齐本地资产的 Windows 工作流

```powershell
.\scripts\medlens.ps1 load
.\scripts\medlens.ps1 clean
.\scripts\medlens.ps1 vector -Provider cpu
.\scripts\medlens.ps1 bm25
.\scripts\medlens.ps1 query-rerank -Offline -Query 'CEA 检测有什么用途？'
```

`clean` 包含清洗、分块、筛选。向量化和 BM25S 共享同一份入选片段。上述离线查询跳过在线解析和翻译，与评测中的双语路径有区别。详细命令见[混合检索](07-hybrid-retrieval.md)和[基础问答](14-basic-rag.md)。

### API 边界

离线回放和通用测试无需密钥。在线调用使用 [OpenAI 兼容客户端](../medlens/llm.py) 和[结构化评测网关](../medlens/benchmark/gateway.py)，需要支持 Chat Completions 和 JSON 输出的服务。

- 参考 [.env.example](../.env.example)，在本机 .env 或进程环境变量中同时设置 `MEDLENS_BASE_URL` 和 `MEDLENS_API_KEY`。地址需包含 API 版本路径，使用 HTTPS，无需追加 `/chat/completions`。没有内置地址或默认密钥。
- 将 MEDLENS_MODEL 设为生成模型的部署名。需要复现实验中的裁判角色时，另配 MEDLENS_QWEN_MODEL、MEDLENS_GLM_MODEL。裁判实验沿用 chat_template_kwargs 参数，需要对应服务支持。修改配置后请重启进程，并为不同服务使用独立的评测缓存。
- uv 的 `--offline` 限制依赖下载，不能拦截业务代码发起的请求。回放命令本身不创建在线模型请求。联网的 `ask` 命令和显式 `--online` 会消耗服务额度。

## 数据与使用限制

本项目仅用于 AI 应用开发和离线评估。知识来源包含医学资料、术语映射、生成式整理材料和刻意设置的错误样本。原始来源、模型权重与第三方依赖各有使用条件，使用时请分别核对。代码中保留部分自制开发题卡和测试所需的短文本。自动标注无法替代医学专业复核，检索或裁判分数不能用于推断临床准确率。
