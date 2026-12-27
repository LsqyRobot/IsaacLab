"""Summarize difficulty promotions/regressions from an RSL-RL training log."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or raw[1:2] == b"\x00":
        return raw.decode("utf-16", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--out_json", default="")
    args = parser.parse_args()
    text = _read_text(Path(args.log))
    rows: list[dict] = []
    current_iter: int | None = None
    difficulty: float | None = None
    rate: float | None = None
    success: float | None = None
    for line in text.splitlines():
        m = re.search(r"Learning iteration\s+(\d+)/\d+", line)
        if m:
            if current_iter is not None and difficulty is not None:
                rows.append({"iter": current_iter, "difficulty": difficulty, "success_rate": rate, "recovered_stable": success})
            current_iter = int(m.group(1))
            difficulty = rate = success = None
        m = re.search(r"Curriculum/reset_difficulty/difficulty:\s*([0-9.]+)", line)
        if m:
            difficulty = float(m.group(1))
        m = re.search(r"Curriculum/reset_difficulty/success_rate:\s*([0-9.]+)", line)
        if m:
            rate = float(m.group(1))
        m = re.search(r"Episode_Termination/recovered_stable:\s*([0-9.]+)", line)
        if m:
            success = float(m.group(1))
    if current_iter is not None and difficulty is not None:
        rows.append({"iter": current_iter, "difficulty": difficulty, "success_rate": rate, "recovered_stable": success})

    # Keep the last complete record per iteration (RSL prints difficulty/rate once per iteration).
    by_iter = {r["iter"]: r for r in rows}
    rows = [by_iter[k] for k in sorted(by_iter)]
    changes: list[dict] = []
    prev_level = None
    for r in rows:
        # RSL's per-iteration curriculum log is a mean over the 24 steps, so the
        # iteration in which a promotion happens reports an intermediate value.
        # Keep the first iteration that reached each clean 0.05 difficulty level.
        level = round(r["difficulty"] / 0.05) * 0.05
        if abs(r["difficulty"] - level) < 0.006 and level != prev_level:
            changes.append({**r, "difficulty": level})
            prev_level = level
    print(f"iterations={len(rows)} first_iter={rows[0]['iter'] if rows else None} last_iter={rows[-1]['iter'] if rows else None}")
    print("| 迭代 | difficulty | 窗口成功率 | 最近 recovered_stable 日志值 |")
    print("|---:|---:|---:|---:|")
    for r in changes:
        rate = "N/A" if r["success_rate"] is None else f"{r['success_rate']:.3f}"
        succ = "N/A" if r["recovered_stable"] is None else f"{r['recovered_stable']:.3f}"
        print(f"| {r['iter']} | {r['difficulty']:.2f} | {rate} | {succ} |")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"changes": changes, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
