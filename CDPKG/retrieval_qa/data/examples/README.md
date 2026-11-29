# 数据示例

本目录只包含少量示例，用于说明数据结构；**完整的农业问答数据集不在本仓库发布**。

| 文件 | 内容 |
|---|---|
| `qa_test_examples.json` | 6 条问答示例（六类任务各 1 条），字段与 `generate_qa_test.py` 生成的 `data/qa_test.json` 完全一致 |
| `fewshot_pool_examples.json` | 6 条 few-shot 示例（六类任务各 1 条），字段与 `generate_fewshot_pool.py` 生成的 `data/fewshot_pool.json` 完全一致 |

两个文件中的 `review_status` 均为 `pending`，与生成脚本的默认输出一致。

完整数据集的规模、随机种子和生成方式见
[`../../README.md`](../../README.md) 第 8 节：

```bash
cd CDPKG/retrieval_qa
python generate_qa_test.py                 # data/qa_test.json
python generate_fewshot_pool.py --per_task 30   # data/fewshot_pool.json
```

生成脚本需要先按 [`../../README.md`](../../README.md) 第 2 节构建检索索引
（依赖知识图谱与 BGE 模型）。
