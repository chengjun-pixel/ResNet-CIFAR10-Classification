"""CIFAR-10 数据集离线下载器（多线程分块 + 断点续传 + MD5 校验）。

为什么需要它：
    官方服务器 www.cs.toronto.edu 在国内访问经常只有几十 KB/s，甚至连接中途断掉，
    torchvision 自带的单线程下载会一直卡住（表现为 data/cifar-10-python.tar.gz 只有几 MB）。
    本脚本用多个 HTTP Range 连接并行下载，速度通常能提升数倍，且中断后再次运行可以续传。

用法：
    python fetch_cifar.py                 # 默认 8 线程，下载到 data/cifar-10-python.tar.gz
    python fetch_cifar.py --threads 12    # 线程多一点
    python fetch_cifar.py --resume        # 复用上次的分块文件继续下

下载完成并校验通过后，直接运行 run_all.py --smoke 即可：
torchvision 看到 data/cifar-10-python.tar.gz 已存在且 MD5 正确，会跳过联网直接解压。

校验值取自 torchvision.datasets.CIFAR10 内部使用的 md5：
    c58f30108f718f92721af3b95e74349a
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
MD5 = "c58f30108f718f92721af3b95e74349a"
TOTAL_HINT = 170498071  # 官方文件大小，仅用于展示；以服务器返回为准

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "data" / "cifar-10-python.tar.gz"


def head_total(url: str, timeout: int = 30) -> int:
    """用 HEAD 请求取文件总字节数。"""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        n = int(r.headers.get("Content-Length", 0))
    if n <= 0:
        raise RuntimeError("服务器没有返回 Content-Length，无法分块下载")
    return n


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class PartDownloader:
    """负责下载一个字节区间，写到独立的 part 文件，支持从已有长度续传。"""

    def __init__(self, url: str, start: int, end: int, path: Path) -> None:
        self.url = url
        self.start = start
        self.end = end
        self.path = path
        self.error: str = ""

    @property
    def need(self) -> int:
        return self.end - self.start + 1

    def run(self) -> None:
        for attempt in range(1, 9):
            have = self.path.stat().st_size if self.path.exists() else 0
            if have >= self.need:
                return
            begin = self.start + have
            try:
                req = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={begin}-{self.end}"}
                )
                with urllib.request.urlopen(req, timeout=60) as resp, self.path.open("ab") as f:
                    while True:
                        block = resp.read(65536)
                        if not block:
                            break
                        f.write(block)
                        if f.tell() >= self.need:
                            break
                if self.path.stat().st_size >= self.need:
                    return
            except Exception as exc:  # noqa: BLE001 - 网络异常一律重试
                self.error = f"{type(exc).__name__}: {exc}"
                time.sleep(min(2 * attempt, 8))
        raise RuntimeError(f"分块 {self.start}-{self.end} 下载失败：{self.error}")


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def download(url: str, out: Path, threads: int, parts_dir: Path, resume: bool) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    total = head_total(url)
    print(f"文件总大小 : {fmt_bytes(total)} ({total} 字节)", flush=True)
    print(f"目标文件   : {out}", flush=True)
    print(f"分块目录   : {parts_dir}", flush=True)

    if resume and parts_dir.exists():
        pass
    else:
        shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    # 把 [0, total) 切成 threads 段，尽量均分
    base = total // threads
    ranges = []
    for i in range(threads):
        s = i * base
        e = total - 1 if i == threads - 1 else (i + 1) * base - 1
        ranges.append((s, e))

    jobs = []
    for i, (s, e) in enumerate(ranges):
        p = parts_dir / f"part_{i:02d}.bin"
        jobs.append(PartDownloader(url, s, e, p))

    done_bytes = sum(min(j.path.stat().st_size, j.need) if j.path.exists() else 0 for j in jobs)
    if done_bytes:
        print(f"检测到已有分块数据：{fmt_bytes(done_bytes)}，将续传", flush=True)

    errors: list = []

    def worker(job: PartDownloader) -> None:
        try:
            job.run()
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))

    threads_list = [threading.Thread(target=worker, args=(j,), daemon=True) for j in jobs]
    t0 = time.time()
    last_done = done_bytes
    last_t = t0
    for t in threads_list:
        t.start()

    try:
        while any(t.is_alive() for t in threads_list):
            time.sleep(2)
            done = sum(j.path.stat().st_size if j.path.exists() else 0 for j in jobs)
            now = time.time()
            speed = (done - last_done) / max(now - last_t, 1e-6)
            last_done, last_t = done, now
            pct = done / total * 100
            eta = (total - done) / speed if speed > 1 else float("inf")
            eta_txt = "未知" if eta == float("inf") else f"{eta / 60:.1f} 分钟"
            print(
                f"\r进度 {pct:5.1f}%  {fmt_bytes(done)} / {fmt_bytes(total)}  "
                f"速度 {fmt_bytes(speed)}/s  剩余 {eta_txt}   ",
                end="", flush=True,
            )
    except KeyboardInterrupt:
        print("\n\n已中断。分块文件保留在 " + str(parts_dir) + "，重新运行可续传。")
        raise
    print()

    for t in threads_list:
        t.join()
    if errors:
        raise RuntimeError("部分分块下载失败：\n" + "\n".join(errors))

    # 合并
    all_done = sum(j.path.stat().st_size for j in jobs)
    if all_done != total:
        raise RuntimeError(f"分块总大小 {all_done} 与服务器 {total} 不一致")
    print("正在合并分块 ...", flush=True)
    with out.open("wb") as dst:
        for j in jobs:
            with j.path.open("rb") as src:
                shutil.copyfileobj(src, dst, 1 << 20)
    shutil.rmtree(parts_dir, ignore_errors=True)

    print("正在校验 MD5 ...", flush=True)
    digest = md5_of(out)
    if digest != MD5:
        out.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 校验失败：期望 {MD5}，实际 {digest}。文件已删除，请重新下载。")
    print(f"MD5 校验通过：{digest}")
    print(f"下载完成，用时 {(time.time() - t0) / 60:.1f} 分钟，文件大小 {fmt_bytes(out.stat().st_size)}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="多线程下载 CIFAR-10（支持断点续传）")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--resume", action="store_true", default=True,
                        help="复用已有分块（默认开启）")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    args = parser.parse_args()

    socket.setdefaulttimeout(60)
    out = Path(args.out)
    parts_dir = out.parent / ".cifar_parts"

    try:
        path = download(args.url, out, max(1, args.threads), parts_dir, args.resume)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"\n[失败] {exc}")
        return 1

    print("\n接下来直接运行：")
    print("    .\\.venv\\Scripts\\python.exe run_all.py --smoke")
    return 0


if __name__ == "__main__":
    sys.exit(main())
