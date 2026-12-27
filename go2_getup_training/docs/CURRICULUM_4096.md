# 低起点、受控晋升的课程训练（4096 并行环境）

这一轮针对上一版“课程从 `difficulty=0.30` 起步，开局就混有约 23% 仰躺、29% 均匀 SO(3) 与 6% 带初速度跌落，且 12 个关节一上来就在 80% 软限位内随机”的问题，重新设计了课程。目标不是简单调低一个阈值，而是让**姿态方向、关节扰动、初速度与晋升节奏**一起从易到难。

## 1. 新课程设计

一个标量 `difficulty∈[0,1]` 同时控制以下四项，训练从 **0.0** 开始：

| 项目 | difficulty = 0（易起点） | difficulty = 1（满难度） |
|---|---|---|
| standing（直立附近小扰动） | 30% | 5% |
| prone（趴倒、机身近直立但低） | 40% | 10% |
| side_left / side_right | 各 10% | 各 12% |
| back（仰躺） | 4% | 26% |
| arbitrary（均匀随机 SO(3)） | 6% | 25% |
| falling（带初速度跌落） | 0% | 10% |
| 12 关节初始扰动 | 默认站姿 ±16% 半行程内 | 软限位 80% 完整范围（与旧版硬分布完全一致） |
| falling 初速度倍率 | 0.25（不出现） | 1.0（水平 ±0.45 m/s、角速度 ±1 rad/s） |

实现位置：`go2_getup/mdp/events.py` 的 `reset_recovery_pose()`。低难度下随机关节围绕默认站姿做小幅扰动，随后线性插值到完整随机关节空间；`difficulty=1` 的分布与旧版完全相同，因此之前 384 环境 × 8 s 的严格评估口径和已交付检查点仍兼容。256 环境实测初始分布：

| difficulty | 初始 projected_gravity_b.z 均值 | 初始关节平均绝对偏差 |
|---:|---:|---:|
| 0.0 | −0.684 | 0.100 rad |
| 1.0 | +0.034 | 0.583 rad |

`g_z` 越接近 −1 越接近直立；`d=0` 开局整体更接近直立、关节更接近默认站姿。

### 晋升规则（`go2_getup/mdp/curriculums.py`）

- 统计最近 `window_size=4096` 个复位回合的“结构恢复成功”率（训练成功门：直立、高度 0.25–0.46 m、≥3 足接触、连续 0.30 s；与最终严格评估门不同）。
- 成功率 **>0.65** 且距上次难度变化至少 **600 个环境步** → `difficulty += 0.05`。
- 成功率 **<0.30** → `difficulty -= 0.02`，并把冷却重新计时，防止振荡。
- `difficulty` 范围 [0, 1]；不设高于 0 的初始下限。
- 冷却 600 环境步对应 `num_steps_per_env=24` 时的约 **25 个 PPO 迭代**；240 步内最多从 0 升到约 0.50，因此不会像旧版那样因简单样本快速成功而几个迭代内直接顶到 1.0。名义最快也需约 500 个迭代才到 1.0，实际会更慢。
- 4096 环境验证时发现阈值 0.70 在 `difficulty=0.10` 附近因成功率 0.66 停滞（学习率/策略均值小幅波动），因此把晋升阈值定为 **0.65**、回退阈值 0.30；0.70 的教训记录在 `docs/EXPERIMENTS.md`。
- 所有超参都在 `Go2GetUpCurriculumCfg.reset_difficulty.params` 可改，日志中的 `Curriculum/reset_difficulty/difficulty` 与 `success_rate` 可看当前进度。
- 想从中间难度续训时，用 `train.ps1 -StartDifficulty 0.30`（环境变量 `GO2_GETUP_INITIAL_DIFFICULTY`）；课程下限会一起抬到该值，不会回落到 0。

## 2. 任务与 4096 环境默认值

| 任务 | 用途 | 默认环境数 | 课程 |
|---|---|---:|---|
| `Go2-GetUp-Flat` | 第一阶段：平路，轻平滑代价，无低通滤波 | **4096** | difficulty 0→1 |
| `Go2-GetUp-Mixed` | 第二阶段：四类地形，强平滑代价 + α=0.6 动作低通 | **4096** | difficulty 0→1 |
| `Go2-GetUp-Mixed-Full` | 可选终段：只做满难度混合地形微调 | **4096** | 固定 1.0，无课程 |
| `Go2-GetUp-Showcase` | 仅 demo/录制，1×4 紧凑场景 | play 模式 8 | 固定 1.0 |

- `scripts/train.ps1` 默认 `-NumEnvs 4096`；`run_train_flat.cmd` 用 4096 环境 / 3000 迭代，`run_train_mixed.cmd` 用 4096 环境 / 4000 迭代。
- PPO 每次迭代采集 `4096 × 24 = 98,304` 个环境转移；`num_learning_epochs=5`、`num_mini_batches=4`，此规模下仍远低于 16 GB 显存。
- 训练入口不变：`--external_callback go2_getup.external_callback.register` 注册任务；脚本已封装。
- 评估/演示的 `play_mode()/eval_mode()` 仍强制 `difficulty=1.0` 并关闭课程，环境数由评估脚本单独传（24 场景 ×384）或 demo 用 8，不受训练默认 4096 影响。

## 3. 4096 环境实测（Flat 课程，从零）

机器：RTX 4080 16 GB，Isaac Lab 3.1.0 / Newton MJWarp。使用 `scripts/train.ps1 -Task Go2-GetUp-Flat -NumEnvs 4096`。

### 3.1 吞吐与资源

- 4096 环境第一次冒烟：1 次迭代、24 步；含首轮 kernel 预热共 2.93 s（33.6k 环境步/s），退出正常，无 `njmax/nconmax` 告警或显存不足。
- 进入稳定训练后：**11–14 万环境步/s**，每 PPO 迭代约 **0.7–0.9 s**（不同难度下回合约 55–325 步、进入稳态的均值略有变化）；`nvidia-smi` 显存占用约 **4.16 GB**，GPU 利用率约 47%。对比之前 2304 环境约 7 万步/s，4096 并行的吞吐约翻倍且显存仍富余。
- 对比：4096 环境 ×24 步的 98,304 个环境转移，每迭代比 2304×24=55,296 多 78% 样本，实际迭代时间仅约 0.7–0.9 s。

### 3.2 课程推进记录

`cur4096_flat_s1` 从 `difficulty=0.0` 无检查点开始；第 92 次迭代首次晋升到 0.05，第 183 次到 0.10，随后由于阈值 0.70 在 0.10 处徘徊（成功率约 0.66），暂停并从 `model_300.pt` 以 `-StartDifficulty 0.10` 重启为 `cur4096_flat_s2`（把晋升阈值改为 0.65，保持网络结构/奖励不变，并重新初始化优化器）。

<!-- CURVE_START -->
`cur4096_flat_s1`（从零，`difficulty=0.0`）：

| 迭代 | 课程 difficulty | 备注 |
|---:|---:|---|
| 0 | 0.00 | 从零、易起点；成功率 0 |
| 92 | 0.05 | 首个合格窗口；成功率约 0.74 |
| 183 | 0.10 | 成功率约 0.70；之后成功率在 0.66 附近波动，0.70 阈值不再触发 |

在第 311 次迭代提前停止 `s1`，从 `model_300.pt` 用 `-StartDifficulty 0.10`、`--no-resume_optimizer_state` 和 `up_threshold=0.65` 重启为 `cur4096_flat_s2`（本次再跑 400 个迭代，到总迭代 700；训练 400 迭代共 333 s，约 0.83 s/迭代）：

| 总迭代 | 晋升到的 difficulty | 该迭代日志的窗口成功率 | 说明 |
|---:|---:|---:|---|
| 300 | 0.10 | 起始 | 强制最低起点为 0.10 |
| 341 | 0.15 | 0.730 | 冷却满足后晋升 |
| 370 | 0.20 | 0.661 | |
| 411 | 0.25 | 0.757 | |
| 437 | 0.30 | 0.729 | |
| 463 | 0.35 | 0.710 | |
| 491 | 0.40 | 0.683 | |
| 519 | 0.45 | 0.662 | |
| 550 | 0.50 | 0.661 | |
| 658 | 0.55 | 0.654 | 其后没有再满足下一次晋升条件 |

第 699 次迭代结束：`difficulty=0.55`、最近窗口成功率约 0.609、`recovered_stable` 日志值约 0.614、平均回合长度约 143 步（2.9 s）。整个 0→0.55 花了 658 个迭代，其中多次因刚晋升后成功率下降而等待冷却/再次达标；课程没有出现“一开局就满难度”，也没有卡死：

- 从 0.10 到 0.55 的 9 次晋升都满足 ≥600 环境步冷却，窗口成功率均在 0.65 以上；
- 晋升后成功率从 0.75 左右逐步回落到 0.61 左右，说明难度确实提高了；
- 本次是新课程的**平衡性/推进验证运行**，700 个迭代时只到 0.55，尚未跑完全课程，不应当作最终满难度模型；继续从 `logs/rsl_rl/go2_getup_flat/2026-12-26_15-33-01_cur4096_flat_s2/model_699.pt` 恢复训练（或后续用 Mixed/Mixed-Full）即可。之前交付的 `artifacts/checkpoints/go2_getup_final.pt` 仍是在旧课程下完成的满难度检查点，与本课程验证分开保留。
<!-- CURVE_END -->

## 4. 推荐命令

```powershell
$ps = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"

# 1) 平路课程（默认 4096 环境、从 difficulty=0 起步）
& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
    -Task Go2-GetUp-Flat -NumEnvs 4096 -MaxIterations 3000 -Seed 61 -RunName flat_curriculum

# 2) 混合地形课程：可从零开始，也可加载平路检查点并用合适的起点
& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
    -Task Go2-GetUp-Mixed -NumEnvs 4096 -MaxIterations 3000 -Seed 62 `
    -RunName mixed_curriculum -Checkpoint "logs\rsl_rl\go2_getup_flat\<run>\model_<iter>.pt" `
    -StartDifficulty 0.30 -ExtraArgs '--no-resume_optimizer_state'

# 3) 可选：把课程完成的检查点放到满难度混合地形上继续平滑微调
& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
    -Task Go2-GetUp-Mixed-Full -NumEnvs 4096 -MaxIterations 600 -Seed 63 `
    -RunName mixed_full -Checkpoint "logs\rsl_rl\go2_getup_mixed\<run>\model_<iter>.pt" `
    -ExtraArgs '--no-resume_optimizer_state'
```

说明：

- `-MaxIterations` 是本次调用新增的迭代数；加载检查点后续训时 RSL 从检查点的 `current_learning_iteration` 继续，所以日志里总迭代数可能是 300→700。
- `-StartDifficulty` 是课程**下限/起点**，不是只影响第一个回合；设为 0.30 后课程不会回落到 0.30 以下。
- 从 Flat 检查点切到 Mixed 时，地形从纯平路变为四类地形，建议起点可取 0.20–0.50（取决于 Flat 课程实际达到的难度和成功率）；完全从零时省略 `-StartDifficulty`。
- 评估使用的是已交付的 `artifacts/checkpoints/go2_getup_final.pt`（旧检查点），它没有被本次课程重设计改动；`evaluate.py` 的 `eval_mode()` 固定 `difficulty=1.0`，所以评估仍是同一满难度口径。若要评估新课程训练出的检查点，可直接用 `scripts/evaluate.ps1 -Checkpoint <新检查点路径>`。
