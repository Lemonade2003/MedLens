# 06　从用户问题到两路查询

> [实验环境与数据边界](SETUP.md) · 以下为本地实验记录。原始资料、运行缓存和交互页仅保留在本机，完整重跑需要对应快照。

[项目首页](../README.md) · [上一篇 BM25](05-bm25.md) · [设计复盘](design-review/07-query-construction.md)

## 一次请求怎样变成两路检索

用「根据 MedlinePlus 的资料，CEA 检测有什么用途？」追踪一次真实调用。模型返回的核心信息是指标 CEA 和意图 purpose。程序从原问题校验来源，查本地别名表，再组装出下面的结果。

| 字段 | 本次结果 | 谁使用 |
|---|---|---|
| original_query | 根据 MedlinePlus 的资料，CEA 检测有什么用途？ | 留作回退、排查和后续评测 |
| filters | collection = medlineplus | 两路共用，只允许命中该集合 |
| sparse_query | CEA 癌胚抗原 检测 用途 | 医学分词器 → BM25S |
| dense_query | CEA（癌胚抗原）检测有什么用途？ | BGE-M3 → FAISS |

**分工**　模型负责语义抽取，本地代码控制术语扩展和实际查询内容。索引里的文档、向量和词频统计都不随问题变化。query-search 单独返回两路结果。[下一步](07-hybrid-retrieval.md)可用 query-rrf 融合，或用 query-rerank 继续执行本地重排。

1. [查询入口](../medlens/retrieval/query.py) 检查输入和能在本地识别的来源条件。普通单轮问题最多请求一次模型。
2. [LangChain 解析器](../medlens/retrieval/parse.py) 用 ChatPromptTemplate 和 `with_structured_output` 的 JSON 模式，利用 Pydantic 校验实体、每项的方向、11 类意图、限定词和可选来源。额外检查原始 JSON 是否完整，以防输出被截断。
3. [来源校验](../medlens/retrieval/scope.py) 将来源、机构和资料语言映射到当前分块元数据。明确的医院名可对应 source_id，多个字段按 AND 组合。中文提问仍可查英文资料。「用英文回答」不会限制资料语言。检测到无法支持的来源组合时停止查询。
4. [术语校验](../medlens/retrieval/terms.py) 只用已批准的查询别名作一次精确匹配。实体的 expansions 是可供选择的候选，组装时每个实体最多补一个。不靠概念 ID 限制文档。歧义、仅供参考或未收录的词保留原文。
5. [组装](../medlens/retrieval/query.py) 对 BM25 拼接实体、少量别名、方向、限定和意图关键词。中文、单实体、单意图且没有特殊限定时，可以套用自然语言模板。英文问题、比较、复杂条件等优先保留原问题作为稠密输入。否定表达或 other 意图时，两路都保留原句。
6. [分路执行](../medlens/retrieval/routes.py) 对 BM25 的正分候选先筛选再截取前 K。FAISS 有过滤条件时检查当前全库候选，在合格结果中取前 K，避免只筛前 20 条导致意外漏检。没有匹配就返回空列表。

## 运行与排查

```powershell
# Run from the repository root.
.\scripts\medlens.ps1 llm-check
.\scripts\medlens.ps1 query-build -Query '测白蛋白需要哪种标本？'
.\scripts\medlens.ps1 query-build -Query 'CEA 检测有什么用途？' -NoExpand
.\scripts\medlens.ps1 query-search -Query '根据 MedlinePlus 的资料，CEA 检测有什么用途？' -TopK 3
```

上面四条命令各自可能调用一次在线接口。llm-check 用固定的公开 CEA 问题检查解析和来源，回退也会判失败。query-build 只检查查询计划，query-search 再执行本地检索。-NoExpand 关闭查询文本中的别名追加，仍可看到候选词。做严格对照时应对同一份 Extraction 各调用一次 `compose(..., expand=True/False)`，避免模型两次解析本身不同。

- `mode=structured` 表示结构化解析通过。可查看实体的 status、expansions、direction，以及最终两个 query。结构正确不保证语义正确。
- `mode=fallback` 表示回到了原文，两路继续执行已识别的限制。检查 fallback_reason，例如 http_429 表示接口限流，invalid_structured_output 表示返回结构不合格。程序不自动重试。
- 加 -Offline 时 mode=original，跳过模型解析并保留本地能识别的来源约束。也可使用原有的 bm25-query 或 vector-query。两条旧命令不解析来源。test 和 lint 也不调用外部模型。

### 本机配置

[客户端](../medlens/llm.py) 从环境变量或本地 .env 读取模型、HTTPS 地址和密钥。详见[配置说明](SETUP.md)。查询解析不自动重试、不跟随重定向，并关闭外部链路追踪。

仅用公开或无敏感信息的样例。请勿提交 .env、密钥或含个人信息的查询记录。uv 的 --offline 只限制依赖下载，不能阻止业务代码调用模型。

## 面试可以怎么讲

**为什么不用一个查询同时送两路？** BM25 对罕见词敏感，口语词可能拉高无关文档分数。向量检索需要完整意图和限定条件。两路共享同一份解析结果，各自构造适合的输入。

**为什么不让模型直接生成同义词和过滤表达式？** 本地别名有使用方向和歧义标记，来源也有实际存在的枚举值。用程序核验后，两路可以执行同一个范围，还能追踪某个词从哪里来。

**怎样判断优化有效？** 固定原问题、相关文档标注、索引及 K，分别比较原句、结构化组装、再加别名三组。观察目标证据排名、Recall@K、MRR、解析失败率和额外延迟。诊断样例与独立评测集要分开。
