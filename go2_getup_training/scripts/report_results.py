"""Render charts and a Markdown summary from an evaluate.py results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TERRAINS = ("flat", "rough", "boxes", "stairs")
MODES = ("prone", "side_left", "side_right", "back", "arbitrary", "falling")
MODE_LABEL = {
    "prone": "prone",
    "side_left": "left side",
    "side_right": "right side",
    "back": "on back",
    "arbitrary": "SO(3)+joints",
    "falling": "mid-air",
}


def _matrix(scenarios: list[dict], key: str) -> np.ndarray:
    lookup = {(s["terrain"], s["mode"]): s for s in scenarios}
    out = np.full((len(TERRAINS), len(MODES)), np.nan)
    for i, terrain in enumerate(TERRAINS):
        for j, mode in enumerate(MODES):
            row = lookup.get((terrain, mode))
            if row is not None and row["metrics"].get(key) is not None:
                out[i, j] = row["metrics"][key]
    return out


def _bar_chart(path: Path, mat: np.ndarray, title: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=170)
    width = 0.2
    x = np.arange(len(MODES))
    for i, terrain in enumerate(TERRAINS):
        vals = mat[i]
        if np.all(np.isnan(vals)):
            continue
        ax.bar(x + (i - 1.5) * width, np.nan_to_num(vals), width, label=terrain)
    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABEL[m] for m in MODES])
    ax.set_ylim(0, 105)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _heatmap(path: Path, mat: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 3.5), dpi=170)
    im = ax.imshow(mat, vmin=0, vmax=100, cmap="YlGn")
    ax.set_xticks(np.arange(len(MODES)), [MODE_LABEL[m] for m in MODES], rotation=0)
    ax.set_yticks(np.arange(len(TERRAINS)), list(TERRAINS))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isnan(mat[i, j]):
                continue
            ax.text(j, i, f"{mat[i, j]:.0f}%", ha="center", va="center",
                    color="white" if mat[i, j] > 60 else "#193321", fontsize=9, fontweight="bold")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="%")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _trace_plot(out_dir: Path, selected: list[tuple[str, str]]) -> list[str]:
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 10), dpi=160, sharex=True)
    saved = []
    for terrain, mode in selected:
        p = out_dir / "traces" / f"{terrain}__{mode}.npz"
        if not p.exists():
            continue
        tr = np.load(p)
        saved.append(f"{terrain} / {MODE_LABEL.get(mode, mode)}")
        label = f"{terrain} / {MODE_LABEL.get(mode, mode)}"
        axes[0].plot(tr["t"], tr["up_z"], label=label, lw=1.5)
        axes[1].plot(tr["t"], tr["height_m"], label=label, lw=1.5)
        axes[2].plot(tr["t"], tr["feet_contact"], label=label, lw=1.5)
        axes[3].plot(tr["t"], tr["ang_speed"], label=label, lw=1.5)
    axes[0].axhline(0.94, color="0.35", ls="--", lw=0.9)
    axes[0].set_ylabel("upright up_z (1 = upright)")
    axes[1].axhspan(0.26, 0.44, color="tab:green", alpha=0.08)
    axes[1].set_ylabel("base height above local ground (m)")
    axes[2].set_ylim(0, 4.3)
    axes[2].set_yticks([0, 1, 2, 3, 4])
    axes[2].set_ylabel("feet in contact")
    axes[3].set_ylabel("base angular speed (rad/s)")
    axes[3].set_xlabel("time from reset (s)")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8, ncol=2)
    fig.suptitle("Representative single-robot rollouts (env 0, stochastic reset sample)")
    fig.tight_layout()
    fig.savefig(out_dir / "trace_plot.png")
    plt.close(fig)
    return saved


def _md_table(scenarios: list[dict]) -> str:
    header = (
        "| 地形 | 初始姿态 | 最终稳定成功率 | 3足站立率 | 曾稳定0.5s | 平稳成功率 | 稳定中位耗时 s | "
        "峰值角速度 P50/P95 rad/s | 峰值关节速度 P95 rad/s | 动作变化 RMS P50 | 峰值力矩 P95 N·m |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for s in scenarios:
        m = s["metrics"]
        t = "N/A" if m["time_to_stable_median_s"] is None else f"{m['time_to_stable_median_s']:.2f}"
        rows.append(
            f"| {s['terrain']} | {MODE_LABEL.get(s['mode'], s['mode'])} | {m['final_success_pct']:.1f}% | "
            f"{m['final_success_3feet_pct']:.1f}% | {m['held_half_second_pct']:.1f}% | "
            f"{m['gentle_final_success_pct']:.1f}% | {t} | "
            f"{m['peak_ang_vel_p50']:.2f}/{m['peak_ang_vel_p95']:.2f} | {m['peak_joint_vel_p95']:.1f} | "
            f"{m['action_delta_rms_p50']:.3f} | {m['peak_torque_p95']:.1f} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--title", default="Go2 盲感知平稳自起身：分场景评估")
    parser.add_argument(
        "--traces",
        nargs="+",
        default=["flat:back", "flat:arbitrary", "stairs:back", "stairs:arbitrary"],
        help="terrain:mode pairs for the representative trace plot.",
    )
    args = parser.parse_args()
    results_path = Path(args.results).resolve()
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve() if args.out_dir else results_path.parent
    scenarios = payload["scenarios"]
    success = _matrix(scenarios, "final_success_pct")
    gentle = _matrix(scenarios, "gentle_final_success_pct")

    _bar_chart(out_dir / "final_success_by_scenario.png", success, "Final 1 s standing success by terrain and initial pose", "% success")
    _bar_chart(out_dir / "gentle_success_by_scenario.png", gentle, "Gentle final standing success by terrain and initial pose", "% success")
    _heatmap(out_dir / "final_success_heatmap.png", success, "Final 1 s standing success (%)")
    _trace_plot(out_dir, [tuple(t.split(":", 1)) for t in args.traces])

    lines = [
        f"# {args.title}",
        "",
        f"- 检查点：`{payload.get('label') or Path(payload['checkpoint']).name}`",
        f"- 每个场景机器人数量：{payload['num_envs_per_scenario']}；评测时长：{payload['duration_s']} s；"
        f"判定末尾窗口：{payload['tail_s']} s",
        f"- 固定随机种子：{payload['seed']}",
        "",
        "![按地形与初始姿态的最终稳定成功率](final_success_by_scenario.png)",
        "",
        "![最终稳定成功率热图](final_success_heatmap.png)",
        "",
        "## 汇总",
        "",
        "| 分组 | 最终稳定成功率 | 曾稳定0.5s | 平稳成功率 | 最差场景成功率 | 角速度P95最大值 rad/s | 关节速度P95最大值 rad/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in payload["aggregates"]:
        lines.append(
            f"| {a['group']} | {a['final_success_pct']:.1f}% | {a['held_half_second_pct']:.1f}% | "
            f"{a['gentle_final_success_pct']:.1f}% | {a['worst_final_success_pct']:.1f}% | "
            f"{a['peak_ang_vel_p95_max']:.2f} | {a['peak_joint_vel_p95_max']:.1f} |"
        )
    lines += ["", "## 全部分场景结果", "", _md_table(scenarios), "",
              "![代表性单机器人曲线](trace_plot.png)", ""]
    thresholds = payload["thresholds"]
    lines += [
        "## 判定口径",
        "",
        "- **最终稳定成功率**：最后 1 s 的每一步都满足：机身倾角≤约 20°（`g_z ≤ -0.94`）、机身高度 "
        "0.26–0.44 m（相对局部地面）、四足接触力均 >1 N、机体系线速度 ≤0.30 m/s、角速度 ≤0.60 rad/s、"
        "关节速度 RMS ≤2.0 rad/s。",
        "- **3足站立率**：同上，但允许楼梯等场景有一只脚不受力。",
        "- **曾稳定 0.5 s**：一次 rollout 内曾经连续 0.5 s 满足四足稳定条件（不要求最后仍站稳）。",
        f"- **平稳成功率**：最终稳定成功且峰值机身角速度 ≤{thresholds['gentle_ang_vel']:.1f} rad/s、"
        f"峰值关节速度 ≤{thresholds['gentle_joint_vel']:.1f} rad/s、逐控制步动作变化 RMS ≤{thresholds['gentle_action_rms']:.2f}。"
        "该阈值是工程上用于区分“轻缓恢复”和“猛烈甩身”的口径，原始峰值分位数已同时给出，便于重新判定。",
        "- **P50/P95**：先在每个机器人整个 rollout 上取峰值，再在环境之间取 50/95 分位数；反映典型机器人和较激进尾部。",
        "- 训练时的提前结束采用**结构性恢复门**：机身直立、高度正常、至少三足支撑并持续 0.30 s（不含角速度阈值，避免 PPO 探索噪声让成功门永不触发）；"
        "平缓度由奖励项持续约束。评估关闭提前结束、观测噪声、推力和课程。",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_dir / 'summary.md'} and charts")
    print("\n".join(lines[:36]))


if __name__ == "__main__":
    main()
