# 知识图谱示例

本目录只包含知识图谱的一小段示例，用于说明 `build_kg_29x20.py` 输出的
CSV 结构；**完整知识图谱不在本仓库发布**。

| 文件 | 内容 |
|---|---|
| `nodes_example.csv` | 以水稻—稻瘟病为中心的 2-hop 邻域共 60 个节点，列为 `id:ID, name, entity, props` |
| `relationships_example.csv` | 上述节点之间的 80 条关系，列为 `:START_ID, :TYPE, :END_ID, props` |

两个文件的列名、ID 引用方式和 `props` 中的来源（provenance）字段与完整文件
`nodes.csv` / `relationships.csv` 一致，可直接用 `CropPestKG` 加载，也可导入
Neo4j。

完整图谱由 [`../../../README.md`](../../../README.md) 中的
`extract_knowledge_merged.py` 与 `build_kg_29x20.py` 从原始知识库生成。
