"""一键运行脚本：批量训练 → 汇总 → 自动画图。

常用命令（在 code/ 目录下执行）：
    python run_all.py --smoke    # 冒烟测试，1~2 分钟，验证整条链路
    python run_all.py --all      # 正式实验，四组对照，GPU 约 1 小时
    python run_all.py --quick    # 降级档，轮数减半
    python run_all.py --all --only resnet18   # 只重跑某一组

每组实验独立 try/except：某一组崩了不影响后续，
失败原因会写进 results/summary.json，便于排查。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import torch

# 允许直接 `python run_all.py` 运行（把 code/ 加入模块搜索路径）
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_ROOT,
    MAIN_TAG,
    MAIN_TAG_SMOKE,
    RESULTS_ROOT,
    build_plan,
)
from src.engine import run_experiment  # noqa: E402
from src.utils import (  # noqa: E402
    describe_device,
    format_seconds,
    pick_device,
    write_json,
)

SUMMARY_JSON = "summary.json"
SUMMARY_MD = "summary.md"


def _table(metrics_list: List[Dict[str, Any]]) -> str:
    """生成控制台/ Markdown 用的结果汇总表。"""
    header = (
        f"{'实验':<18s}{'模型':<10s}{'增强':<6s}{'轮数':>5s}"
        f"{'参数量(M)':>11s}{'验证%':>9s}{'测试%':>9s}{'每轮(s)':>9s}{'总耗时':>11s}"
    )
    lines = [header, "-" * len(header)]
    for m in metrics_list:
        aug = "是" if m["config"]["augment"] else "否"
        lines.append(
            f"{m['tag']:<18s}{m['model']:<10s}{aug:<6s}{m['config']['epochs']:>5d}"
            f"{m['sizes']['params'] / 1e6:>11.2f}"
            f"{m['best_val_acc'] * 100:>9.2f}{m['test_top1'] * 100:>9.2f}"
            f"{m['avg_epoch_time_s']:>9.1f}{format_seconds(m['total_time_s']):>11s}"
        )
    return "\n".join(lines)


def _markdown(metrics_list: List[Dict[str, Any]]) -> str:
    lines = [
        "| 实验 | 模型 | 数据增强 | 轮数 | 参数量(M) | 最优验证精度 | 测试集 top-1 | 平均每轮 | 总耗时 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in metrics_list:
        lines.append(
            f"| {m['tag']} | {m['model']} | {'是' if m['config']['augment'] else '否'} "
            f"| {m['config']['epochs']} | {m['sizes']['params'] / 1e6:.2f} "
            f"| {m['best_val_acc'] * 100:.2f}% | {m['test_top1'] * 100:.2f}% "
            f"| {m['avg_epoch_time_s']:.1f}s | {format_seconds(m['total_time_s'])} |"
        )
    return "\n".join(lines)


def _cleanup_smoke_runs(results_root: Path) -> List[str]:
    """正式训练前清掉上次冒烟测试留下的 runs/smoke_* 目录。

    冒烟测试每组只跑 2 轮 × 25 个 batch，产物（权重、曲线）没有任何分析价值，
    留着既占空间又容易和正式结果混在一起。只删以 smoke_ 开头的目录，不动正式实验。
    """
    runs_dir = results_root / "runs"
    if not runs_dir.is_dir():
        return []
    removed: List[str] = []
    for p in sorted(runs_dir.glob("smoke_*")):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p.name)
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description="CIFAR-10 卷积网络实验：批量训练 + 汇总 + 画图")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="冒烟测试（约 1~2 分钟）")
    mode.add_argument("--quick", action="store_true", help="降级档（轮数减半）")
    mode.add_argument("--all", action="store_true", help="正式实验（默认）")
    parser.add_argument("--epochs", type=int, default=None, help="统一覆盖训练轮数")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None, help="DataLoader 子进程数，Windows 报错时可设 0")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--only", default=None, help="只跑指定 tag")
    parser.add_argument("--skip-figures", action="store_true", help="跳过画图")
    args = parser.parse_args()

    # 让重定向到文件时也用 UTF-8，避免 Windows 控制台编码报错
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover
            pass

    plan_mode = "smoke" if args.smoke else ("quick" if args.quick else "full")
    plan = build_plan(
        mode=plan_mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        workers=args.workers,
        device=args.device,
        only=args.only,
    )

    device = pick_device(args.device)

    # 冒烟测试的汇总与图表写到独立位置，绝不覆盖正式实验的 summary.json / figures。
    # 否则"先跑正式实验、后跑冒烟测试"会把报告要用的数字和图片冲掉。
    is_smoke = plan_mode == "smoke"
    summary_name = "summary_smoke.json" if is_smoke else SUMMARY_JSON
    summary_md_name = "summary_smoke.md" if is_smoke else SUMMARY_MD
    figures_dir = RESULTS_ROOT / ("figures_smoke" if is_smoke else "figures")

    print("=" * 78)
    print(f"运行模式 : {plan_mode}    实验组数 : {len(plan)}")
    print(f"计算设备 : {describe_device(device)}")
    print(f"数据目录 : {DATA_ROOT}")
    print(f"输出目录 : {RESULTS_ROOT}")
    if is_smoke:
        print("说明：冒烟测试产物写入 summary_smoke.json 与 figures_smoke/，不影响正式结果。")
    print("=" * 78)
    if plan_mode == "full":
        print("说明：正式实验共 140 个 epoch，RTX 4060 级别显卡约 1 小时。")
        print("      脚本会打印每轮耗时与预计剩余时间，可随时 Ctrl+C 中断，已完成部分会保留。\n")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    # 正式训练前，清掉上次冒烟测试的产物，避免它们混进图表
    if plan_mode != "smoke":
        removed = _cleanup_smoke_runs(RESULTS_ROOT)
        if removed:
            print(f"已清理上次冒烟测试产物：{len(removed)} 个目录（{', '.join(removed)}）\n")

    started = time.time()
    finished: List[Dict[str, Any]] = []
    failed: List[Dict[str, str]] = []

    for i, cfg in enumerate(plan, 1):
        print(f"\n>>> [{i}/{len(plan)}] 开始实验 {cfg.tag}（{cfg.note}）")
        t0 = time.time()
        try:
            metrics = run_experiment(cfg, DATA_ROOT, RESULTS_ROOT)
            finished.append(metrics)
        except KeyboardInterrupt:
            print("\n[中断] 用户按下 Ctrl+C，停止后续实验。")
            failed.append({"tag": cfg.tag, "error": "KeyboardInterrupt"})
            break
        except Exception as exc:  # noqa: BLE001 - 一组失败不阻断其余实验
            print(f"[失败] {cfg.tag}: {exc}")
            traceback.print_exc()
            failed.append({"tag": cfg.tag, "error": repr(exc)})
        print(f"<<< [{i}/{len(plan)}] 结束 {cfg.tag}，用时 {format_seconds(time.time() - t0)}")

    total = time.time() - started
    summary: Dict[str, Any] = {
        "mode": plan_mode,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": describe_device(device),
        "torch_version": torch.__version__,
        "total_time_s": round(total, 1),
        "total_time_human": format_seconds(total),
        "experiments": finished,
        "failed": failed,
    }

    # ---- 画图 ----
    figures_info: Dict[str, Any] = {"figures": {}, "failures": []}
    if not args.skip_figures and finished:
        try:
            from src.visualize import build_all_figures

            main_tag = MAIN_TAG_SMOKE if plan_mode == "smoke" else MAIN_TAG
            figures_info = build_all_figures(
                RESULTS_ROOT, DATA_ROOT, main_tag,
                figures_dir=figures_dir,
                include_smoke=(plan_mode == "smoke"),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[画图] 整体失败：{exc}")
            traceback.print_exc()
            figures_info["failures"].append(repr(exc))
    summary["figures"] = figures_info

    write_json(RESULTS_ROOT / summary_name, summary)
    if finished:
        (RESULTS_ROOT / summary_md_name).write_text(
            "# 实验结果汇总\n\n"
            f"- 运行模式：{plan_mode}\n"
            f"- 设备：{summary['device']}\n"
            f"- 总耗时：{summary['total_time_human']}\n\n"
            + _markdown(finished)
            + "\n",
            encoding="utf-8",
        )

    print("\n" + "=" * 78)
    print("实验结果汇总")
    print("=" * 78)
    if finished:
        print(_table(finished))
    else:
        print("没有任何实验成功完成。")
    if failed:
        print("\n失败的实验：")
        for f in failed:
            print(f"  - {f['tag']}: {f['error']}")
    if figures_info.get("failures"):
        print("\n生成失败的图片：")
        for f in figures_info["failures"]:
            print(f"  - {f}")
    print("-" * 78)
    print(f"总耗时：{format_seconds(total)}")
    print(f"结果目录：{RESULTS_ROOT}")
    print(f"   每组实验的日志/权重/曲线：{RESULTS_ROOT / 'runs' / '<实验名>'}")
    print(f"   报告用图片：{figures_dir}")
    print(f"   汇总数据：{RESULTS_ROOT / summary_name}")
    print("=" * 78)
    return 0 if finished else 1


if __name__ == "__main__":
    sys.exit(main())
