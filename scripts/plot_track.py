"""把 eval.py 导出的逐控制步轨迹画成 PNG —— 纯标准库，不需要 matplotlib。

训练用的 conda 环境里通常没装 matplotlib（也不需要），所以这里自己写 PNG：
zlib 压缩 + 逐行 filter 0，再手绘折线。够用就行，不做抗锯齿。

    python scripts/eval.py --model runs/.../*.cleanrl_model --traj traj.csv
    python scripts/plot_track.py traj.csv --out track.png
    python scripts/plot_track.py traj.csv --out track.png --ep 0   # 只画第 0 回合
"""
from __future__ import annotations

import argparse
import csv
import struct
import zlib

BG = (13, 17, 23)
REF = (88, 166, 255)
AUV = [(63, 185, 80), (210, 168, 255), (255, 166, 87), (86, 208, 220), (240, 113, 133)]


class Canvas:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.buf = bytearray(bytes(BG) * (w * h))

    def pixel(self, x: int, y: int, color):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = 3 * (y * self.w + x)
            self.buf[i:i + 3] = bytes(color)

    def line(self, p0, p1, color, thick: int = 2):
        x0, y0 = p0
        x1, y1 = p1
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for k in range(n + 1):
            t = k / n
            x = int(round(x0 + (x1 - x0) * t))
            y = int(round(y0 + (y1 - y0) * t))
            for dx in range(-thick // 2, thick // 2 + 1):
                for dy in range(-thick // 2, thick // 2 + 1):
                    self.pixel(x + dx, y + dy, color)

    def polyline(self, pts, color, thick: int = 2):
        for a, b in zip(pts, pts[1:]):
            self.line(a, b, color, thick)

    def save(self, path: str):
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)                       # filter type 0
            raw += self.buf[3 * y * self.w: 3 * (y + 1) * self.w]
        chunks = [b"\x89PNG\r\n\x1a\n"]

        def chunk(tag: bytes, data: bytes):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        chunks.append(chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)))
        chunks.append(chunk(b"IDAT", zlib.compress(bytes(raw), 6)))
        chunks.append(chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(b"".join(chunks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="eval.py --traj 产出的轨迹 CSV")
    ap.add_argument("--out", default="track.png")
    ap.add_argument("--ep", type=int, default=None, help="只画某一回合")
    ap.add_argument("--w", type=int, default=900)
    ap.add_argument("--h", type=int, default=560)
    ap.add_argument("--margin", type=int, default=32)
    args = ap.parse_args()

    eps: dict[int, list] = {}
    with open(args.csv) as f:
        for row in csv.DictReader(f):
            k = int(row["ep"])
            if args.ep is not None and k != args.ep:
                continue
            eps.setdefault(k, []).append(
                (float(row["x"]), float(row["y"]),
                 float(row["px"]), float(row["py"])))
    if not eps:
        raise SystemExit("CSV 里没有轨迹")

    xs = [p[0] for ep in eps.values() for p in ep] + [p[2] for ep in eps.values() for p in ep]
    ys = [p[1] for ep in eps.values() for p in ep] + [p[3] for ep in eps.values() for p in ep]
    lo_x, hi_x = min(xs), max(xs)
    lo_y, hi_y = min(ys), max(ys)
    m = args.margin
    sc = min((args.w - 2 * m) / max(hi_x - lo_x, 1e-6),
             (args.h - 2 * m) / max(hi_y - lo_y, 1e-6))

    def to_px(x, y):
        return (int((x - lo_x) * sc) + m, args.h - (int((y - lo_y) * sc) + m))

    cv = Canvas(args.w, args.h)
    for i, ep in enumerate(eps.values()):
        cv.polyline([to_px(p[2], p[3]) for p in ep], REF, thick=1)       # 参考航线
        cv.polyline([to_px(p[0], p[1]) for p in ep], AUV[i % len(AUV)], 2)
    cv.save(args.out)
    print(f"{len(eps)} 回合 -> {args.out}  ({args.w}×{args.h}, "
          f"蓝=参考航线, 彩=实走轨迹)")


if __name__ == "__main__":
    main()
