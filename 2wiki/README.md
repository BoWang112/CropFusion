# 2WikiMultiHopQA 外部验证实验

本目录是在 **2WikiMultiHopQA** 英文多跳数据集上单独实现的适配实验，用于
在统一证据预算和生成设置下比较 9 种方法。它**不是**农业主系统
（`CDPKG/`）的同一套实现，也不使用农业系统的 MultiDiGraph 本体、中文
BGE 模型、480 条 QA 集或 2048-token 生成参数。

| 项目 | 本目录 | 农业主系统 |
|---|---|---|
| 数据 | 2WikiMultiHopQA，100 条测试（每类 25）+ 40 条 few-shot | 480 条 QA 候选 + 180 条 few-shot |
| 文本单元 | 英文句子 | 中文 segment 片段 |
| 嵌入 | BGE-base-en-v1.5（768 维） | BGE-large-zh |
| 图 | 每个问题独立的 article mention 图，无关系标签 | 27 实体 / 20 关系 MultiDiGraph |
| 生成 | `deepseek-chat`，max_tokens=64 | 可切换 provider，max_tokens=2048 |
| 指标 | Answer EM / F1，分任务，token/延迟，bootstrap | P@3/R@3/F1@3/NDCG@3 与 BLEU/ROUGE/BERTScore |

> 仓库提供代码、使用方法，以及论文使用的 2WikiMultiHopQA 样本：
> `data/sample.jsonl`（100 条测试样本）、`data/sample_ids.json` 和
> `data/fewshot_pool.jsonl`（40 条 few-shot）。原始 parquet、句级语料、嵌入、
> 图缓存、预测、结果表和 LLM 缓存不随仓库提供。

---

## 1. 数据准备

`common.py` 中的固定配置：

| 配置 | 值 |
|---|---:|
| 测试类型 | `comparison`, `inference`, `compositional`, `bridge-comparison` |
| `TEST_PER_TYPE` | 25（共 100 条，与论文一致） |
| `FEWSHOT_PER_TYPE` | 10（共 40 条） |
| 随机种子 | 42 |
| 测试来源 | development split |
| Few-shot 来源 | train split |

### 1.1 下载原始数据

```bash
cd 2wiki/experiments/2wiki
python download_data.py
```

脚本从 `hf-mirror.com` 的 `datadream/wiki_hop` parquet 镜像下载：

```
2wiki/data/validation.parquet
2wiki/data/train_0.parquet
```

已存在的文件会跳过。若镜像不可达，需要自行从 2WikiMultiHopQA 的公开来源
获取同等字段的 parquet 文件。

### 1.2 分层抽样

```bash
python prepare_data.py
```

- 从 development split 按 4 个 type 各抽取 25 条，共 100 条；
- 从 train split 按 4 个 type 各抽取 10 条，共 40 条 few-shot；
- 固定 seed=42，输出 `sample.jsonl`、`sample_ids.json`、
  `fewshot_pool.jsonl`；
- 校验测试集与 few-shot 的 id/问题文本不重叠。

> `prepare_data.py` 的默认设置（`TEST_PER_TYPE=25`、`seed=42`）即论文报告的
> 抽样配置，输出与仓库已提供的 `data/sample.jsonl`、`data/sample_ids.json`、
> `data/fewshot_pool.jsonl` 一致；早期探索性实验使用的 400 条配置（每类
> 100 条）可用 `python prepare_data.py --per_type 100` 重新生成，但不是论文
> 报告的数据规模；`validate_protocol.py` 会按 100 条标准报错。

### 1.3 文本索引

```bash
python build_text_index.py
```

从 `sample.jsonl` 和 `fewshot_pool.jsonl` 的 candidate context 拆句：

- `sentences.jsonl`：`{question_id, title, sentence_id, text, evidence_id}`；
- `sentence_embeddings.npy`：BGE-base-en 句子向量；
- `question_embeddings.npy`：测试/ few-shot 问题向量；
- `sentence_lookup.json`：question 顺序、type、question→句子索引。

每个问题只能访问自己的 candidate context；BM25 在运行时按 question 过滤
构建，避免跨问题检索。

### 1.4 构图

```bash
python build_graph.py
```

每个问题单独构建一个 article mention 图：

- 节点：candidate context 中的 article title；
- 节点属性：`paragraph_text`、`sentence_ids`、BGE(title+paragraph) 向量；
- 边：title 全名或去括号主名出现在另一 article 正文中；
- 无边/重复边会去重；输出 `graphs.json`。

该图**没有关系类型标签**；图重排序的结构分数使用 mention 有向边，若严格
有向路径不存在则回退无向视图。

### 1.5 协议检查

```bash
python validate_protocol.py
```

`validate_protocol.py` 静态检查数据规模、类型均衡、id/问题隔离、证据预算、
生成参数和泄漏防护等 14 项。任一检查失败时不应继续正式实验。

---

## 2. 九种方法

`run_method.py` 中的方法如下。所有方法共享同一 sentence corpus、question
embedding、BM25、LLM、证据预算和输出格式。

| # | 方法 | 本目录中的实际实现 |
|---:|---|---|
| 1 | LLM-No Retrieval | 仅问题 + 回答约束，无检索 |
| 2 | NaiveRAG | Dense（BGE 余弦）Top-20 |
| 3 | Hybrid RAG | Dense + BM25 → RRF → 证据单元 |
| 4 | GraphRAG | 语义锚点 Top-5 → 2-hop BFS → 节点段落/邻接线性化 |
| 5 | LightRAG | 显式实体锚点 + 语义锚点 → 2-hop BFS |
| 6 | G-Retriever | 问题感知节点 embedding 打分 → Top-5 锚点 → 2-hop BFS |
| 7 | PathRAG | 实体+语义锚点 → 2-hop 路径枚举/打分/去重 → Top-5 路径 |
| 8 | SG-RAG | 实体+语义候选 → 查询条件词匹配 → Top-5 子图 |
| 9 | Ours-Full | `run_ours_ablation.py --variant pure_graph8_fs_type`：实体锚点强制 + 语义排序 + 2-hop 展开 + 8 个图节点证据 + 按题型动态 Few-shot |

> **Ours-Full 的实际来源。** 2Wiki 实验中的 `Ours-Full` 行由
> `run_ours_ablation.py --variant pure_graph8_fs_type` 产生，`evaluate.py` 的
> `Ours-Full` 行读取 `outputs/predictions/pure_graph8_fs_type.jsonl`。
> `run_method.py` 中的 `ours_full` 是另一套较早的四路检索配置，仅保留作对比，
> **不是** Ours-Full 对应的实现。

`run_ours_ablation.py` 另含 15 个独立消融/变体（如 `anchor_retain`、
`pure_graph8_fs_type` 等），其中只有 `pure_graph8_fs_type` 对应论文的
Ours-Full，其余不属于上述 9 个主方法。

### 2.1 Ours-Full 细节

论文的 Ours-Full 由 `run_ours_ablation.py --variant pure_graph8_fs_type`
实现（`run_variant()` 中该变体分支）：

1. 同时构造 Dense 与 BM25 文本检索列表，但本变体的证据池只使用图谱证据
   （`pure_graph8` 系列不拼接文本句子）；
2. 锚点 = 显式实体锚点 + 语义锚点（问题向量 vs 节点向量 Top-5）；
3. 2-hop BFS 展开候选节点；
4. 候选节点按语义分数（问题向量与节点 embedding 的余弦）降序，显式实体锚点
   强制保留在最前，取前 8 个节点；
5. 每个节点线性化为 `[Graph: title links to ...] + 节点段落`，按 8 units /
   1500 tokens 预算截断后作为证据；
6. 用问题文本规则预测题型，从 40 条 few-shot 池中取同题型 Top-3；
7. 单次生成（`max_tokens=64`）。

对照：`run_method.py --method ours_full` 是另一套配置（Dense+BM25 RRF 文本
证据 + 语义/实体图锚点 + 图重排序 + 跨题型 Top-3 few-shot + 三次生成一致性），
不作为 Ours-Full 的实现。

### 2.2 共享协议

| 参数 | 值 |
|---|---:|
| Dense Top-K | 20 |
| BM25 Top-K | 20 |
| RRF k | 60 |
| 语义锚点数 | 5 |
| 图扩展跳数 | 2 |
| Few-shot Top-K | 3（仅 Ours-Full 使用） |
| 图证据 Top-K | 5（`pure_graph8_fs_type` 取 8 个图节点） |
| 证据预算 | ≤ 8 units，≤ 1500 tokens |
| LLM | `deepseek-chat` |
| Temperature / top_p / max_tokens | 0.2 / 0.9 / 64 |
| 文本/结构图重排序权重（`run_method.py` 的 Ours） | 0.5 / 0.5 |

---

## 3. 运行

以下命令在 `2wiki/experiments/2wiki/` 下执行：

```bash
cd 2wiki/experiments/2wiki

# 0. 下载/抽样/索引/构图
python download_data.py
python prepare_data.py
python build_text_index.py
python build_graph.py

# 1. 协议检查
python validate_protocol.py

# 2. 单方法冒烟测试（--limit 2）
python run_method.py --method hybrid_rag --limit 2

# 3. 基线方法全量运行（可断点续跑）
python run_all.py

# 4. 只跑某个方法
python run_method.py --method ours_full
python run_all.py --method pathrag

# 5. Ours-Full 与消融/变体（--variant 必填）
#    论文 Ours-Full = pure_graph8_fs_type，需在 evaluate.py 之前运行
python run_ours_ablation.py --variant pure_graph8_fs_type

# 6. 评价与置信区间
python evaluate.py
python bootstrap.py
python summary.py
```

参数：

- `run_method.py`：`--method`（必填）、`--limit`、`--start`、`--force`；
- `run_all.py`：`--limit`、`--force`、`--method`；
- `run_ours_ablation.py`：`--variant`（必填）、`--limit`、`--start`、
  `--force`。

`run_method.py` 读取已有 `outputs/predictions/<method>.jsonl` 并跳过已完成
题目；`--force` 强制重跑。LLM 请求缓存位于 `outputs/llm_cache/`，key 为
`sha256(model + method + question_id + prompt + gen_cfg)`。

---

## 4. 输出与评价

### 4.1 预测文件

```
2wiki/outputs/predictions/
├── llm_no_retrieval.jsonl
├── naive_rag.jsonl
├── hybrid_rag.jsonl
├── graphrag.jsonl
├── lightrag.jsonl
├── g_retriever.jsonl
├── pathrag.jsonl
├── sg_rag.jsonl
├── pure_graph8_fs_type.jsonl   # 论文 Ours-Full
└── <ablation_variant>.jsonl
```

每条记录包含 `id/method/question/gold_answer/gold_type/prediction/
retrieved_evidence/input_tokens/output_tokens/latency_sec`。`run_method.py`
的 `ours_full` 额外保存三次生成、投票、覆盖度和选中下标等 `generation`
审计字段；`pure_graph8_fs_type` 为单次生成，不含这些字段。

预测文件、结果表和 LLM 缓存均不随仓库提供。

### 4.2 评价

```bash
python evaluate.py
```

默认写出：

```
2wiki/outputs/tables/table_overall.csv     # Answer EM/F1、平均 token、平均延迟
2wiki/outputs/tables/table_taskwise.csv    # 4 个 type × Answer EM/F1
2wiki/outputs/tables/token_usage.csv       # 调用次数与 token 统计
```

评价使用 `normalize_answer`（小写、去标点、去冠词、压缩空白）和 token 级
F1。`evaluate.py` 还包含 support/joint 指标辅助函数，但默认 CSV 输出是
Answer EM/F1、分任务 Answer EM/F1 和 token/延迟，不是 Support/Joint 表。

### 4.3 Bootstrap 与摘要

```bash
python bootstrap.py
python summary.py
```

- `bootstrap.py`：从 8 个基线中选 Answer F1 最高者，计算 Ours-Full 与它的
  paired bootstrap（1,000 次重采样，seed=42）95% CI；
- `summary.py`：打印各方法 EM/F1、最佳基线、Delta F1、95% CI 以及证据预算
  检查；需要全部 9 个预测文件存在。

### 4.4 可选绘图

`plot_results.py` 需要一张包含 `Overall` 和 `Task-wise` 两个 sheet 的外部
xlsx；仓库未提供该工作簿。若已有结果表：

```bash
python plot_results.py --xlsx /path/to/results.xlsx --out /path/to/charts
```

---

## 5. 已知限制

- 2Wiki 的原始 parquet、处理后的 sentence/graph/embedding、预测、结果表和
  LLM 缓存均不随仓库提供；`download_data.py` 只负责从公开镜像下载原始
  parquet，后续文件需要按顺序运行脚本生成。
- `run_method.py`/`run_all.py`/`run_ours_ablation.py` 的生成需要有效 API Key；
  没有农业主系统那样的模拟 LLM 降级。
- `bootstrap.py` 和 `summary.py` 直接读取全部 9 个预测文件，缺少文件会失败。
- 2Wiki 图是 article mention 图，没有农业 KG 的关系类型；结构分数不能与
  主系统的 MultiDiGraph 路径紧凑性逐项等同。
- `run_ours_ablation.py` 是探索性变体集合，只有 `pure_graph8_fs_type` 对应
  Ours-Full；其余变体不应与主系统 README 中的七项消融混为一谈。
- `pure_graph8_fs_type` 在共享检索设置（Top-20 dense/BM25、RRF k=60、2-hop
  扩展）之上，以实体锚点强制 + 语义排序选出 8 个图节点作为证据，并按题型
  选取 3 条 few-shot。
