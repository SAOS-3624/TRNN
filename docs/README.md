# docs 索引

这个仓库只放**与任务无关**的东西：架构本身、合成任务上的实验、通用体检。
真实视频/切点那一套（特征、判据、素材、部署接入）在
`dsh-video-storyboard/bench/eval/train/trnn/docs/`，不进这里 —— 否则"通用架构"会被一个具体业务
的噪声占满，而这类实验的数字又依赖那边的判据，两边分开才查得清。

## 架构与理论

| 文件 | 讲什么 |
|---|---|
| `想法-把状态翻转融进低通-20261208.md` | 为什么低通 + 正交旋转能承载"翻转/计数"，倾角恒等式 |
| `实验-第三通道-判定标准-20261208.md` | 给"计算支路"定的验收标准（不是"能降 loss"） |
| `实验-第三通道-结果-20261208.md` | 三种 Z 形式的成败：对称低秩失败、相位累加器学不出、自由矩阵成功 |
| `方案-多项式谱拟合-20261205.md` | 谱拟合路线 |

## 轮次记录（合成任务）

| 文件 | 讲什么 |
|---|---|
| `TRNN-vs-RNN-实验-20261205.md` | 与 RNN/LSTM/GRU 在 echo/parity/sine 上的对比 |
| `TRNN_第四轮交接_实测结果与结论_20261205.md` | 第四轮 |
| `TRNN_第五轮交接_实测结果与结论_20261205.md` | 第五轮 |
| `TRNN_第五轮实测_代数上界_预测填充_换基_20261205.md` | 第五轮的三块实测 |

## 代码 ↔ 文档对应

- `bench_seq/ring.py` —— 记忆环（`MemoryRing` / `RingPlan`），门在 `tests/test_ring.py`
- `bench_seq/fast_scan.py` —— 闭式扫描 + CUDA graph（`TRNN_FAST=0` 可关）
- `bench_seq/models.py` —— 各档模型（环 + 计算支路 + 读出 的拼装）
- `probe_flip.py` / `probe_dual_z.py` / `probe_three_block.py` —— 通用体检
- `bench_seq/run_dual.py` + `train.py` + `tasks.py` —— 合成任务基准
- `bench_seq/bench_speed_calc.py` —— 各档推理开销
