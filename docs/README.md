# docs 索引

这个仓库只放**与任务无关**的东西：架构本身、合成任务上的实验、通用体检。
真实视频/切点那一套（特征、判据、素材、部署接入）在
`dsh-video-storyboard/bench/eval/train/trnn/docs/`，不进这里 —— 否则"通用架构"会被一个具体业务
的噪声占满，而这类实验的数字又依赖那边的判据，两边分开才查得清。

## 仓库边界（2026-12-10 定死）

本仓库是**能力层**，不是任何应用的运行时依赖：

- 不 import、不引用任何应用仓库（`dsh-video-storyboard` 等）；
- 代码里不出现本机绝对路径（换台机器要能跑）；
- 应用侧的素材名 / 判据 / 导出不进来；试新场景就**建独立目录**（如 `bench_lm/`），
  不要往 `bench_seq/` 里塞；
- **机器闸**：`bench_seq/tests/test_boundaries.py`（三条断言，写坏了会红）。

反向的一条同样重要：**应用侧不许把本仓库插进 `sys.path`**。
它应该冻结一份快照 —— 现在是
`dsh-video-storyboard/scripts/trnn-cuts/_vendor/`（见那边 `VENDOR.md`），
同步用 `sync_vendor.py` 显式执行，同步后重跑该应用的 5 折验收。
理由：2026-12-10 之前是活链接，本仓库清一个文件就把那边的评测打断过。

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

## 外部任务（判据不由我们定）

| 文件 | 讲什么 |
|---|---|
| `实验-语言模型-字符级-20261210.md` | **字符级语言模型**（tiny shakespeare）：能训到 2.79~2.86 BPC，但没赢同参数 RNN；FFT 输入吃 0.49 BPC、门控 Z 补回 0.06、续状态解码不吃分 |

## 代码 ↔ 文档对应

- `bench_seq/ring.py` —— 记忆环（`MemoryRing` / `RingPlan`），门在 `tests/test_ring.py`
- `bench_seq/fast_scan.py` —— 闭式扫描 + CUDA graph（`TRNN_FAST=0` 可关）
- `bench_seq/models.py` —— 各档模型（环 + 计算支路 + 读出 的拼装）；`TRNN_Calc.step()` 是单步解码
- `probe_flip.py` / `probe_dual_z.py` / `probe_three_block.py` —— 通用体检
- `bench_seq/run_dual.py` + `train.py` + `tasks.py` —— 合成任务基准
- `bench_seq/bench_speed_calc.py` —— 各档推理开销
- `bench_lm/train_lm.py` + `plot_runs.py` —— 字符级语言模型（语料在 `bench_lm/data/`，不入库）
- `bench_lm/test_decode.py` —— `step()` 与 `forward()` 的逐位等价门

## 交接

- `docs/交接-20261213-语言模型线.md` —— **语言模型这条线的当前状态、已验证事实、已判死的路、
  三个方向（Z 提速 / 环参数分配 / 放大规模）的起点**。接手先看这份。
