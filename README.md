# MedLens · 可溯源的医学检验知识问答

**用中文提问，在中英文资料里找依据，让每条回答都能回到原句。** MedLens 面向检验指标含义、标本要求和检测局限等知识查询。当前实验在 5,786 个中英文知识片段上完成。Lens 指向一项具体能力，即把回答中的判断定位到相应文档、段落和原句。

[快速开始](docs/SETUP.md) · [19 篇技术笔记](docs/README.md) · [设计复盘](docs/design-review/README.md) · [离线评测回放](medlens/replay.py)


> 这是一个医学知识检索与评测项目。实验题来自公开知识和合成场景，未经临床验证。请勿上传病历、个人报告或身份信息。测试中包含刻意写错的断言。

## 从一个问题看系统如何工作

“除了血液，皮质醇检测还可以用哪两种常见样本？” 这道 [P16 样例](docs/18-generation-quality.md) 需要读懂两句相邻的英文原文。前一句给出了体液名称，后一句用 *these fluids* 回指对象并说明测量用途。只保留关键词命中的一句，就可能丢掉答案成立所需的关系。

MedLens 将检索、上下文构建和生成分开评测。这样可以区分没找到原文、选段时删掉了关键条件、生成时引错原句和自动裁判误判。

```mermaid
flowchart LR
    Q[中文提问] --> P[实体与意图解析 / 来源约束 / 英文改写]
    P --> K[中英文 BM25S]
    P --> V[中英文 BGE-M3 + FAISS]
    K --> R[RRF 合并前十]
    V --> R
    R --> S[Cross-Encoder 重排]
    S --> C[选段与可选抽取压缩]
    C --> A[DeepSeek 回答与引用]
    A --> E[原文坐标校验与独立评测]
```

## 先离线复算一次

使用 Python 3.11 和 uv，在仓库根目录运行。首次安装需要获取锁定依赖。回放无需模型权重、显卡、API 密钥或原始医学文档。

```bash
uv sync --locked
uv run --locked --offline python -m medlens.replay
uv run --locked --offline python -m medlens.replay --topic T21 --k 5
```

回放从[已保存的四路排名与模型分数](examples/offline/)开始，重新执行 RRF、排序和指标计算。第二条回放命令额外列出单题前五名与相关性等级。它不会重新编码知识库、调用在线模型或生成诊疗建议。完整问答流程所需的本地资产见[运行说明](docs/SETUP.md)。

## 实验结果

用 20 道自建题开发检索方案，再用 30 道新增题比较固定的方案，共标注 945 组问题与候选片段。每个片段标为无支持、部分支持或直接支持。下表按题取平均。[检索协议与结果](docs/12-retrieval-benchmark.md)

| 检索方案 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|
| 中文 BM25 | 39.83% | 0.4900 | 0.4245 |
| 中文 Dense | 69.17% | 0.7000 | 0.6390 |
| 中英文四路 + RRF | 88.11% | 0.8278 | 0.7821 |
| **四路 + RRF + 中文重排** | **93.89%** | **0.9500** | **0.8862** |
| 四路 + RRF + 英文重排 | 94.22% | 0.9667 | 0.8859 |

中文重排主方案相对中文 Dense 的 Recall@5 增加 **24.72 个百分点**，同时改变了语言、召回通道、候选预算和重排方式。该差值是组合方案的结果。

- **上下文压缩**　50 道题的正文从 60,367 降到 39,673 个 BGE-M3 Token，减少 **34.28%**。保留 99/102 条直接证据，覆盖 49/50 题。正文长度与 API 实际计费不同。[压缩实验](docs/16-extractive-compression.md)
- **引用核验**　6 道题、18 份实答的 51 次引用均可定位，但背景引文仍可能无法支持核心结论。[案例复核](docs/18-generation-quality.md)
- **裁判基线**　Qwen 在开发集检出 49/57 个问题样本，二分类 F1 为 92.45%，四分类 Macro-F1 为 73.16%。这组分数衡量裁判识别受控错误的能力。[错误注入实验](docs/19-judge-benchmark.md)

## 代码入口

| 模块 | 实现 |
|---|---|
| [加载](medlens/loading/) · [清洗](medlens/cleaning/) · [分块](medlens/chunking/) | LangChain Document、多源 HTML/PDF/JSON、原文坐标及递归分块 |
| [向量存储](medlens/vectorstore/) | BGE-M3 ONNX 编码、归一化、FAISS 与文档 ID 映射 |
| [检索](medlens/retrieval/) | 医学术语分词、查询构建、BM25S、四路融合、重排与可选 MMR |
| [问答](medlens/qa/) | 上下文预算、抽取压缩、结构化回答与逐句引文回查 |
| [评测](medlens/benchmark/) | 检索指标、参考事实、证据组合、裁判基线与错误注入 |
| [测试](tests/) · [脚本](scripts/) | 离线回归、数据完整性校验与 Windows 命令入口 |

## 开发与验证

```bash
uv run --locked --offline python -m unittest discover -s tests -q
uv run --locked --offline ruff check medlens scripts tests
```

仓库提供代码、实验说明、可移植测试样例和精简的数值回放记录。原始文档、术语全库、权重、索引、裁判响应缓存、真实接口配置及留出的裁判题卡未随仓库分发。依赖这些文件的集成测试会提示跳过。更多细节见[数据与运行边界](docs/SETUP.md)。
