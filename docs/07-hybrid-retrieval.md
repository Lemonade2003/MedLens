# 07　RRF 混合检索与 Cross-Encoder 重排

> [实验环境与数据边界](SETUP.md) · 以下为本地实验记录。原始资料、运行缓存和交互页仅保留在本机，完整重跑需要对应快照。

[项目首页](../README.md) · [上一步构建查询](06-query-construction.md) · [设计复盘](design-review/08-hybrid-retrieval.md)

## 从问题到最终文档

用户问「根据 MedlinePlus 的资料，CEA 检测有什么用途？」时，先复用第 06 节的结构化查询。来源约束始终作用于两路召回。进入重排时，模型看到的是用户原句和每个候选的完整分块文本。整个检索流程最多解析一次问题。

| 步骤 | 默认上限 | 输入与输出 |
|---|---|---|
| [双路召回](../medlens/retrieval/routes.py) | 每路 10 条 | BM25S 使用关键词，FAISS 使用语义查询。各自先应用相同过滤条件，再取候选 |
| [RRF](../medlens/retrieval/fusion.py) | 10 条 | 按 Document.id 合并，使用两路名次计算融合分 |
| [重排](../medlens/retrieval/rerank.py) | 5 条 | 每个问题与候选组成一对，按模型的原始相关性分数降序排列 |
| [LangChain 接口](../medlens/retrieval/hybrid.py) | 最多 5 条 | 返回 Document 列表，保留完整正文、出处和各阶段名次 |

### 手算 RRF

对某个 Chunk，遍历命中它的检索路，累加 `1 / (c + rank)`。第一名的 rank 为 1，默认 c 为 60。例如一个块在 BM25 中排第 2、在 FAISS 中排第 4，得分为 `1/62 + 1/64 ≈ 0.031754`。某路未命中就不计那一项。

同一个 ID 在同一路重复出现时只计首次贡献。正文相同但 ID 不同的两条来源仍分别保留。同一 ID 出现不同正文时停止，提示快照不一致。同分先比较最好的单路名次，再按 ID 升序。全部去重、计分后才截取融合候选。

### 为什么还需要重排

RRF 只读两张排名表，无法看到用户在问检测用途还是标本要求。Cross-Encoder 将问题与一个 Chunk 放在同一条模型输入中，通过注意力交互得到一个 logit。每个候选独立打分，同分保留 RRF 顺序。即使所有分数都是负数也照常排序。分数仅用于同一个问题内的相对排序，不能当作医学可信度。

本机复用 BGE-reranker-v2-m3 的 ONNX INT8 权重，使用 CPU 推理。配套分词器生成 `<s>问题</s></s>分块</s>`，按长度分批并补齐，推理后还原原始位置。应用层限制每对 1,024 个 token，超长时明确报错。BGE-M3 的单路向量查询仍遵循原有 512 token 限制。加载时核验模型和分词器的 SHA-256，无需重建任何索引。

## 运行与查看

```powershell
# Run from the repository root.
$q = '根据 MedlinePlus 的资料，CEA 检测有什么用途？'
.\scripts\medlens.ps1 query-search -Query $q -Offline
.\scripts\medlens.ps1 query-rrf -Query $q -Offline -RecallK 10 -RrfC 60 -TopK 10
.\scripts\medlens.ps1 query-rerank -Query $q -Offline -RecallK 10 -FusionK 10 -TopK 5
```

- `-Offline` 完全跳过 DeepSeek，用原问题检索并保留本地可识别的来源条件。去掉该选项会沿用在线查询解析，只使用公开示例。查询解析阶段不向模型发送分块。
- `query-search` 仍分别返回两路。单独运行 `query-rrf` 用 TopK 决定融合输出数量，不加载重排模型。运行 `query-rerank` 时 FusionK 控制交给模型的数量，TopK 控制最终返回数量。两路去重后不足上限就按实际数量返回。
- 在 `results.rerank` 查看结果。每条的 `stages` 保留命中路的原始名次与分数、RRF 各路贡献和重排名次。命令行只预览前 220 个字符。实际重排读取完整正文。
- 模型目录可通过 `MEDLENS_RERANK_DIR` 指定，需要含 `tokenizer.json` 与 `onnx/model_int8.onnx`。默认先查项目的 `models/bge-reranker-v2-m3`，然后查 D 盘归档的同名目录。模型缺失或校验失败时会报错，可显式使用 `query-rrf`。

### Python 和 LangChain

```python
from medlens.retrieval.hybrid import MedicalHybridRetriever

retriever = MedicalHybridRetriever(offline=True, recall_k=10, fusion_k=10, k=5, c=60)
hits = retriever.invoke("根据 MedlinePlus 的资料，CEA 检测有什么用途？")
for doc in hits:
    print(doc.id, doc.metadata["rrf"]["rank"], doc.metadata["rerank"]["rank"])
```

Python 检索器默认离线。已有 MedicalQuery 时调用 `retriever.search(plan)`，直接复用结构化结果。重复使用同一个实例可复用索引、分词器和推理会话。应用只需要融合时设置 `stage="rrf", k=10`。

## 面试自测

**为什么不直接把 BM25 和余弦相似度相加？** 两路分数的尺度不同，RRF 只需要各自的排名，容易在缺少标注时搭建。代价是丢失了名次间原始分差。

**为什么融合 10 条、最后取 5 条？** 留出候选空间，重排器才有机会把原来排在第 6 至 10 名的文档提到前面。候选数量是初始配置，后续需要在固定评测集上验证。

**为什么重排不能解决所有漏召回？** 融合时已经被截掉的候选不会被送入模型。排查时应先确认块在原始两路中是否出现，再分别追踪融合名次和重排名次。
