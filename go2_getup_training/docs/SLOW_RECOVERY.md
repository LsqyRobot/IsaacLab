# 慢速自起身变体（Go2-GetUp-Slow）

2026-12-27：在已完成的满难度最终模型 `go2_getup_final.pt`（s4b/1800）基础上，增加了一个**动作更缓慢**的微调检查点和专用任务 `Go2-GetUp-Slow`。

## 1. 为什么之前“更平滑”没有真正变慢

此前尝试过加大角速度/关节速度/动作惩罚、加强动作低通（α=0.35）、速度门控直立奖励等，最高成功率模型仍以比较快的翻转完成（仰躺约 1.3 s，平路仰躺机身角速度峰值 P50 约 6.5 rad/s）。原因是：

- 逐时惩罚的积分太小，一次快速翻滚几秒钟就能获得完整站立奖励，PPO 更偏爱“尽快站好”；
- 这个任务的成功终止门只看结构与连续 0.3 s 稳定，不看峰值速度，快速翻身仍会提前成功；
- 之前用过的高斯速度门仍给快动作可观的奖励（每秒都在奖励），策略没动力切换到慢轨迹。

## 2. 本轮方法：硬速度上限失败终止

新任务 `Go2-GetUp-Slow` 继承满难度混合地形 `Go2-GetUp-Mixed-Full`：四类地形、全部 6 种非直立初始姿态、`difficulty=1.0`、无课程、α=0.6 动作低通、4096 环境。从 `go2_getup_final.pt` 开始微调（新优化器，学习率 1e-3 经 AdaptKL 调整）。

新增终止项 `SpeedLimitTermination`（`go2_getup/mdp/terminations.py`）：

- 环境复位后前 3 个控制步（0.06 s）为落地缓冲，不判超限；
- 之后只要 **机身角速度 >4.5 rad/s** 或 **任一关节速度绝对值 >22 rad/s**，该回合立即作为**失败**结束（`time_out=False`，PPO 不 bootstrap）；
- 只有把翻身动作真正放慢、在速度上限内达到安静站立，才能获得后续站立奖励。超速的概率不再只是“少一点奖励”，而是丢失剩余全部回报。

配套奖励变化（`Go2GetUpSlowRewardsCfg`）：

- 取消“未站立时间压力”（`not_standing` 权重 −0.10 → 0），不催促尽快起来；
- 更重但仍柔和的平滑代价：base 角速度 L2 −0.15→−0.20、角速度软上限 −0.30→−0.50（阈 2.5 rad/s）、关节速度软上限 −0.018→−0.020（8→6 rad/s）、硬上限 −0.06→−0.10（12→10 rad/s）、动作一阶差分 −0.025→−0.040、二阶差分 −0.008→−0.012；静止奖励 3→4；
- 其余站立/高度/四足/姿态/接触奖励保持不变；
- PPO 探索 entropy 0.003→0.004；训练步数上限默认 3000。

注意：`eval_mode()`/`play_mode()` 会自动关闭 `recovered_stable` **和** `slow_speed_limit` 两个终止项；严格评估仍然是固定 8 s 视界、旧版同样的稳定判定与 5/20/0.25 的 gentle 口径，没有用新的速度终止来“刷”指标。

## 3. 训练过程与选择

所有训练均为 4096 环境、Isaac Lab 3.1.0 / Newton MJWarp，RTX 4080 16GB。

| 运行 | 初始检查点 | 新增迭代 | 训练结束状态（带速度上限的训练环境） | 严格评估 | 选择 |
|---|---|---:|---|---|---|
| `go2_getup_slow/2026-12-27_08-00-43_slow_s1/model_2149.pt` | `go2_getup_final.pt` | 350 | 结构成功 57.5%、超速 42.3%、平均回合 50.9 步；约 6.4 分钟 | 总成功 **90.9%**、曾稳定 0.5s 93.9%、**gentle 54.3%**、最差 72.9% | **采用** |
| `go2_getup_slow/2026-12-27_08-10-05_slow_s2/model_2448.pt` | slow_s1/model_2149 | 300 | 结构成功 60.7%、超速 38.9%、平均回合 47.8 步；约 4.7 分钟 | 总成功 89.9%、gentle 49.0%、最差 69.8% | 不采用 |

训练中“超速失败 42%”不是最终评估失败率：它包含很多本来会以快动作成功、但在训练中被截断的回合；严格评估关闭了速度终止和成功截断，因此其成功率 90.9% 是独立、完整 8 s 评估的结果。s2 的成功率与平稳率都略降（特别是楼梯从 84.8%→81.4%），故保留 s1。

## 4. 严格评估：原版（快） vs 慢速变体

评估协议完全相同：4 地形 × 6 姿态 = 24 场景，每场景 384 个新随机机器人、8 s、固定种子 2026；稳定成功=最后 1 s 直立、四足着地、高度合适、线速度≤0.30 m/s、角速度≤0.60 rad/s、关节速度 RMS≤2.0 rad/s。gentle 口径仍是 **峰值机身角速度≤5 rad/s、峰值关节速度≤20 rad/s、动作变化 RMS≤0.25**。

| 指标 | 原最终（s4b/1800） | 慢速变体（slow_2149） | 变化 |
|---|---:|---:|---:|
| 最终稳定成功率 | **94.5%** | **90.9%** | −3.6 个百分点 |
| 曾稳定 0.5 s | 96.4% | 93.9% | −2.5 |
| gentle 成功率（5/20/0.25） | 13.0% | **54.3%** | **+41.3** |
| 最差场景成功率 | 76.0% | 72.9% | −3.1 |
| 首次稳定中位用时（场景平均） | 1.08 s | 1.53 s | +42% |
| 各场景中位用时范围 | 0.56–1.60 s | 0.58–2.40 s | 上界明显变慢 |
| 各场景峰值机身角速度 P50 范围 | 3.12–9.30 rad/s | 2.26–6.79 rad/s | 尾部降低 |
| 峰值机身角速度 P95 最大值 | 16.31 rad/s | 12.56 rad/s | −23% |
| 峰值关节速度 P95 最大值 | 36.1 rad/s | 34.6 rad/s | −4% |
| 动作变化 RMS P50 范围 | 0.21–0.30 | 0.185–0.288 | 略降 |

按地形：

| 地形 | 原版成功率 | 慢速成功率 | 原版 gentle | 慢速 gentle |
|---|---:|---:|---:|---:|
| flat | 95.5% | 94.3% | 15.4% | **70.5%** |
| rough | 98.9% | 98.0% | 14.5% | **66.4%** |
| boxes | 91.1% | 86.5% | 12.3% | **56.0%** |
| stairs | 92.4% | 84.8% | 9.7% | **24.1%** |
| **总体** | **94.5%** | **90.9%** | **13.0%** | **54.3%** |

按初始姿态（四地形平均，慢速变体）：

| 姿态 | 原版成功率→慢速 | 原版 gentle→慢速 | 中位稳定用时 原版→慢速 |
|---|---:|---:|---:|
| prone | 88.7%→86.7% | 43.6%→63.3% | 0.61→0.64 s |
| side_left | 96.5%→93.4% | 8.1%→66.7% | 0.97→1.48 s |
| side_right | 94.5%→91.1% | 10.1%→68.2% | 0.99→1.39 s |
| back | 95.8%→89.9% | 0.1%→43.0% | 1.38→**2.25 s** |
| arbitrary | 95.1%→90.8% | 11.7%→58.3% | 1.19→1.63 s |
| falling | 96.3%→93.7% | 4.2%→26.2% | 1.34→1.79 s |

### 结论（如实）

- 慢速变体确实更慢：典型峰值机身角速度降约 23–28%，仰躺中位起身时间 1.38→2.25 s，侧躺约 1.4–1.5 s；gentle 成功率从 13.0% 提到 **54.3%**。
- 代价是总成功率从 94.5% 降到 **90.9%**，最差场景 72.9%，楼梯成功率 84.8%；**楼梯与带初速度跌落仍不够慢（gentle 24.1% / 按姿态 falling 26.2%）**。
- 因此现在有两个可选检查点：**优先成功率选 `go2_getup_final.pt`；优先更缓慢的动作选 `go2_getup_slow_2149.pt`**。慢速变体不是完美的最终解，但比原版明显更慢，且独立评估口径与成功率都保留了可核对的数据。

结果文件：[slow_2149/results.json](../artifacts/evaluation/slow_2149/results.json)、[slow_2149/summary.md](../artifacts/evaluation/slow_2149/summary.md)；训练日志：`artifacts/logs/train_slow_s1.log`、`artifacts/logs/train_slow_s2.log`。

## 5. 文件与命令

- 慢速检查点：[go2_getup_slow_2149.pt](../artifacts/checkpoints/slow_variant/go2_getup_slow_2149.pt)
- 导出的部署模型：`artifacts/checkpoints/slow_variant/exported/policy.pt`、`policy.onnx`
- 慢速演示视频：[go2_getup_slow_demo.mp4](../artifacts/video/go2_getup_slow_demo.mp4)（seed 7，1600×900，50 fps，8 s，同一 8 台/四地形 Showcase）
- 快 vs 慢对比动图：[go2_getup_fast_vs_slow_preview.gif](../artifacts/video/go2_getup_fast_vs_slow_preview.gif)（同 seed 7、同初始姿态）
- 原版演示：[go2_getup_demo.mp4](../artifacts/video/go2_getup_demo.mp4)

复现慢速微调：

```powershell
$ps = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
  -Task Go2-GetUp-Slow -NumEnvs 4096 -MaxIterations 350 -Seed 71 -RunName slow_s1 `
  -Checkpoint "artifacts\checkpoints\go2_getup_final.pt" `
  -ExtraArgs '--no-resume_optimizer_state'

& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\evaluate.ps1 `
  -Task Go2-GetUp-Mixed -Checkpoint "artifacts\checkpoints\slow_variant\go2_getup_slow_2149.pt" `
  -OutputDir "artifacts\evaluation\slow_2149" -NumEnvs 384 -DurationS 8.0 -TailS 1.0
```

播放慢速版：

```powershell
& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\play.ps1 `
  -Task Go2-GetUp-Mixed -Checkpoint "artifacts\checkpoints\slow_variant\go2_getup_slow_2149.pt" -NumEnvs 12
```
