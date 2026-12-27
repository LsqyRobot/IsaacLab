# Go2 任意姿态自起身训练（Isaac Lab 3.1.0）

本目录是集成到 `LsqyRobot/IsaacLab` 的 **自起身功能**，位于分支
`go2-getup-isaaclab31`，基于官方 **Isaac Lab v3.1.0**
（commit `ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278`，Newton MJWarp）。

本分支**只包含翻身站立**相关的代码、检查点、评估与演示；盲走实验没有纳入这个分支。

## 结果

最终检查点：[go2_getup_final.pt](artifacts/checkpoints/go2_getup_final.pt)
（原训练 `mixed_s4b/model_1800.pt`，约 4.16 MB）。同目录 `exported/` 有 `policy.pt`、`policy.onnx`。

严格评估：24 场景（4 地形 ×6 初始姿态），每场景 384 个新随机 Go2、8 s、seed 2026；
关闭观测噪声、推力和课程，最后 1 s 满足直立/四足接触/高度/低速度阈值：

| 地形 | 最终稳定成功率 | 曾稳定 0.5 s | gentle 成功率* | 最差场景 |
|---|---:|---:|---:|---:|
| flat | 95.5% | 95.5% | 15.4% | 76.0% (prone) |
| rough（随机凹凸） | 98.9% | 98.9% | 14.5% | 94.3% |
| boxes（方块错层） | 91.1% | 95.2% | 12.3% | 88.8% |
| stairs（楼梯） | 92.4% | 96.1% | 9.7% | 87.8% |
| **总体** | **94.5%** | **96.4%** | **13.0%** | **76.0%** |

\*gentle 口径：最终稳定成功且峰值机身角速度≤5 rad/s、峰值关节速度≤20 rad/s、动作变化 RMS≤0.25。
按初始姿态（四地形平均）：趴倒 88.7%、左侧躺 96.5%、右侧躺 94.5%、仰躺 95.8%、
均匀 SO(3)+随机关节 95.1%、带初速度跌落 96.3%。详细数据与图表见
[评估摘要](artifacts/evaluation/final/summary.md)、[results.json](artifacts/evaluation/final/results.json)。

### 慢速起身变体（可选）

[go2_getup_slow_2149.pt](artifacts/checkpoints/slow_variant/go2_getup_slow_2149.pt)：
在最终检查点上用硬速度上限失败终止（复位 3 步后 base 角速度>4.5 rad/s 或关节速度>22 rad/s
则终止）加 4096 环境微调 350 次迭代所得。严格评估总成功率 90.9%、gentle **54.3%**、
最坏场景 72.9%；髋/腿峰值更低、仰躺中位起身约 2.25 s（原版 1.38 s）。
详见 [docs/SLOW_RECOVERY.md](docs/SLOW_RECOVERY.md) 和
[慢速评估摘要](artifacts/evaluation/slow_2149/summary.md)。

**平缓性限制**：动作较原最终版本明显更慢，但楼梯/跌落等场景仍偏快；本工程是仿真训练，
未做真机验证。详细原始遥测、P95 峰值与限制见评估报告和实验记录。

## 任务

| 任务 ID | 用途 |
|---|---|
| `Go2-GetUp-Flat` | 平路易到难课程，4096 环境，较轻平滑代价，α=1.0 |
| `Go2-GetUp-Mixed` | 四类地形+易到难课程（默认 4096 环境，α=0.6，强平滑代价） |
| `Go2-GetUp-Mixed-Full` | 固定 difficulty=1.0、关闭课程的满难度微调 |
| `Go2-GetUp-Slow` | 满难度+硬速度上限失败终止+加强平滑奖励的慢速微调 |
| `Go2-GetUp-Showcase` | 仅展示录制：1×4 紧凑四地形场景，8 个 Go2 |

观测/动作：Actor 210 维（IMU 角速度、重力投影、关节位置/速度、上一步动作的 5 步历史）；
Critic 355 维（含高度扫描、线速度、接触等训练特权信息）；部署只使用 Actor 的本体观测。
动作 12 维关节位置偏移×0.5 rad，EMA 低通 α=0.6；PPO MLP `[256,256,128]` ELU。

## 快速使用

从本目录运行；`scripts/_env.ps1` 会把父仓库识别为 `ISAACLAB_ROOT`（需已有
Isaac Lab 3.1.0 的 `.venv`；否则设置 `ISAACLAB_ROOT`/`ISAACLAB_PYTHON`）。

```powershell
cd <fork>\go2_getup_training
$ps = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"

# 严格评估最终检查点
& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\evaluate.ps1 `
  -Checkpoint "artifacts\checkpoints\go2_getup_final.pt" `
  -OutputDir "artifacts\evaluation\final_repro" -NumEnvs 384 -DurationS 8 -TailS 1

# 视频演示（Newton GL；需要 moviepy，见原始环境说明）
& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\play.ps1 `
  -Task Go2-GetUp-Showcase -Checkpoint "artifacts\checkpoints\go2_getup_final.pt" `
  -NumEnvs 8 -Seed 321 -Video -VideoLength 300

# 4096 环境平路课程从零训练示例（需较长时间）
& $ps -NoProfile -ExecutionPolicy Bypass -File .\scripts\train.ps1 `
  -Task Go2-GetUp-Flat -NumEnvs 4096 -MaxIterations 3000 -Seed 61 -RunName flat_curriculum
```

更多训练/评估口径与设计说明见：
[EXPERIMENTS_GETUP.md](docs/EXPERIMENTS_GETUP.md)、
[SLOW_RECOVERY.md](docs/SLOW_RECOVERY.md)、
[CURRICULUM_4096.md](docs/CURRICULUM_4096.md)。

## 目录

- `go2_getup/`：任务配置、MDP（奖励/复位/终止/课程）、Go2 资产配置
- `assets/unitree_go2/`：官方 Go2 USD 本地依赖
- `scripts/`：训练/评估/播放脚本与结果报告工具
- `artifacts/checkpoints/`：最终、慢速和候选检查点及导出模型
- `artifacts/evaluation/`：最终与慢速严格评估
- `artifacts/video/`：自起身演示视频/GIF
- `docs/`：实验记录、课程和慢速方案说明、同步说明

演示：[快速版视频](artifacts/video/go2_getup_demo.mp4)、
[慢速版视频](artifacts/video/go2_getup_slow_demo.mp4)、
[快慢对比动图](artifacts/video/go2_getup_fast_vs_slow_preview.gif)。

> 本目录由原工作区的自起身部分整理而来；未将盲走实验纳入此分支。盲走实验曾保存在
> 分支 `go2-locomotion-isaaclab31`，目前不作为推荐交付；原 fork 的
> `release/3.0.0-beta2` 分支也未改动。同步细节见 [SYNC.md](SYNC.md)。
