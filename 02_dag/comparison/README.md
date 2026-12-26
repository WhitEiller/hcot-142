# Math-CoT 与 OpenR1 的推理图规模比较

比较 LCoT2Tree、Mapping the Minds、CoT2Graph 和 CoT2DAG 的平均推理节点数与内部边数。公开代码不包含数据、模型、缓存或私有数据库。

## 用已有结果复算

在本目录运行。只用 Python 标准库。将 MATH_DB、R1_DB 指向两次构图的 results.db，V5 指向 Math-CoT 的 03_dag_budget_v5 目录。两个数据库均以只读方式打开。

```bash
python compare.py extract "$MATH_DB" > math.csv
python compare.py extract "$R1_DB" > open.csv
python compare.py table math.csv "$V5" open.csv
```

默认在每个数据集按样本编号和复杂度标签取四方法成功交集。节点和边使用同一批路径，排除问题、答案、虚拟根及其连接。Mapping the Minds 输出镜像邻接，默认每对只计一次。保留零边图。成功代表程序通过结构检查，逻辑质量仍需抽检。两个数据集使用不同的 CoT2DAG 配置，不宜将差异全部归因于数据分布。

## 仅核查原始阶段表

原始记录截至北京时间 2026-12-26 09:22:42。以下命令只适用于该批原始数据库及对应 V5 图。重新运行会改变样本成功集合和写入顺序。历史表的口径混合，正式比较建议使用默认命令。

```bash
python compare.py extract "$R1_DB" --until 1798248162 > open_snapshot.csv
python compare.py table math.csv "$V5" open_snapshot.csv --historical
```

- Math-CoT 节点来自较早的五方法共同成功快照。按数据库写入顺序重建的前 225 条与保留的分档汇总一致，包含 80 条 Easy、80 条 Middle、65 条 Hard。额外方法 Graph-Based CoT Pruning 仅影响历史样本范围。
- Math-CoT 三个基线的边来自 1,201 条共同路径。原表 CoT2DAG 边对应 V5 全部 29,912 张图的汇总。历史模式从 summary.json 读取该值。
- OpenR1 节点和边来自 17 条共同成功路径。历史统计对 Mapping the Minds 按有向邻接计数，包含镜像。report100.py 和 monitor100.py 保留此运行时口径。跨数据集对比请用 compare.py。

## 重新运行构图

在 Linux CUDA 环境使用支持 Qwen3 的 torch、transformers、accelerate、sentence-transformers、huggingface_hub、pyarrow、PyYAML、numpy、networkx 和 plotly。两次运行使用独立空目录，避免复用其他实验的缓存。按 sources.json 的 GitHub 仓库名及提交版本将三个项目放在各自工作目录的 vendor/ 下，子目录名使用仓库名。将 Qwen/Qwen3-4B-Instruct-2507 和 sentence-transformers/all-mpnet-base-v2 分别放到 models/Qwen3-4B-Instruct-2507 和 models/all-mpnet-base-v2。可使用软链接共享模型和 vendor 目录。

在本目录设置绝对路径。MATH_DATA 指向已有 02_rewrites 和 03_dag 的 Math-CoT 数据目录。已有 V4 或 V5 输出时可跳过对应步骤。

```bash
SRC="$PWD"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python ../compact_dag.py "$MATH_DATA" "$MATH_DATA/03_dag_functional_v4" --mode refined --allow-single
python ../budget_dag.py "$MATH_DATA" "$MATH_DATA/03_dag_budget_v5" --middle 3 --hard 4
cp methods.py run.py report.py sources.json "$MATH_RUN/"
(cd "$MATH_RUN" && python "$SRC/prepare.py" "$MATH_DATA" && python -u run.py)
```

Math-CoT 离线合并既有推理图，V5 的 Middle 和 Hard 采用目标平均节点预算。run.py 用 12K 上下文运行三种基线，可用 --limit 控制输入条数。report.py 中的 CoT2DAG 计数来自合并前的图，最终由 compare.py 读入 V5 替换。

```bash
cp methods.py adapt.py pilot.py profile_inputs.py monitor100.py report100.py sources.json "$R1_RUN/"
cp ../build_dag.py ../compact_dag.py ../joint_dependencies.py ../split_thought.py "$R1_RUN/"
(cd "$R1_RUN" && python "$SRC/sample.py" && python profile_inputs.py && python -u pilot.py --limit 100)
```

OpenR1 按固定版本训练集顺序取不同 UUID 和题面，选择第一条完整且通过 Math-Verify 的 think 推理，共准备一万条。试跑只取前 100 条，32K 上下文，超限记为失败。CoT2DAG 以片段编号区间和父节点列表构图，恢复原始文本，采用 refined 合并并保留推理边约束，不使用 Math-CoT 分档预算。两个运行入口均缓存结果，重复运行跳过已有记录。已裁掉表外基线，旧缓存仅用于只读统计。
