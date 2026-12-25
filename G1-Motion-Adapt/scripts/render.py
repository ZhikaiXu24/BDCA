"""Render silent comparisons from pack_view.py caches. The stage never performs simulation."""

import argparse
import os
import shutil
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from render_stage import Actor, Studio

BG = "#101D30"
FG = "#F4F8FE"
DIM = "#A0B4CC"
INK = "#112338"
RULE = "#33485F"
AMBER = "#FFB344"
TEAL = "#48E2C2"
BLUE = "#91BCFF"
IRIS = "#B1A6FF"
DARK = {AMBER: "#A35403", TEAL: "#007969", BLUE: "#2653A0", IRIS: "#6142B3"}


@lru_cache(maxsize=96)
def font(size, style="regular"):
    home = Path(os.environ.get("G1_FONT_DIR", Path(__file__).resolve().parents[1] / "third_party" / "fonts"))
    names = {
        "regular": "msyh.ttc",
        "bold": "msyhbd.ttc",
        "digit": "DINNextLTPro-Medium.ttf",
        "strong": "DINNextLTPro-Bold.ttf",
    }
    file = home / names[style]
    if not file.is_file():
        if style in ("digit", "strong"):
            file = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
        else:
            file = Path(
                "/usr/share/fonts/opentype/noto/NotoSansCJK-"
                + ("Bold" if style == "bold" else "Regular")
                + ".ttc"
            )
    if not file.is_file() and style in ("regular", "bold"):
        name = "NotoSansCJKsc-" + ("Bold" if style == "bold" else "Regular") + ".otf"
        file = Path(__file__).resolve().parents[1] / "third_party" / "fonts" / name
    if not file.is_file() and style in ("digit", "strong") and (home / "arialbd.ttf").is_file():
        file = home / "arialbd.ttf"
    if not file.is_file():
        raise FileNotFoundError(
            "Install Noto Sans CJK + DejaVu, or set G1_FONT_DIR to Windows Fonts"
        )
    return ImageFont.truetype(str(file), size)


def text(draw, x, y, s, size, color=FG, style="regular", anchor="lm"):
    draw.text((x, y), s, font=font(size, style), anchor=anchor, fill=color)


def movie(path, width, height, fps):
    ff = os.getenv("FFMPEG") or shutil.which("ffmpeg")
    if not ff:
        import imageio_ffmpeg

        ff = imageio_ffmpeg.get_ffmpeg_exe()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    return subprocess.Popen(
        [
            ff,
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-color_primaries",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-vf",
            "scale=out_color_matrix=bt709",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )


def stamp_time(second):
    return f"{second:05.2f}"


# Each named panel uses either the aligned reference ('ref') or recorded state ('q').
PANELS = {
    "raw": ("原始动作", AMBER),
    "medium": ("中等优化", TEAL),
    "light": ("轻度优化", BLUE),
    "strong": ("高强度优化", IRIS),
    "strong_keep": ("高强度 · 保留转身", IRIS),
    "half_turn": ("中等 · 减少转身", BLUE),
    "no_turn": ("中等 · 替换转身", TEAL),
    "no_jump": ("中等 · 改为踏步", TEAL),
    "low_kick": ("中等 · 改为低抬腿", TEAL),
    "no_squat": ("中等 · 改为浅蹲", TEAL),
    "grounded": ("高强度 · 去转身与跳跃", TEAL),
}


def section(
    names,
    title,
    hint,
    channel="q",
    start=None,
    stop=None,
    speed=1.0,
    angle=-12.0,
    metric="default",
    labels=(),
    note=None,
):
    return dict(
        names=names,
        title=title,
        hint=hint,
        channel=channel,
        start=start,
        stop=stop,
        speed=speed,
        angle=angle,
        metric=metric,
        labels=labels,
        note=note,
    )


def scenes(kind):
    pair = ["raw", "medium"]
    if kind == "actual":
        return [section(pair, "闭环执行对比", "GRIT + MuJoCo 仿真    /    含准备与收势")]
    if kind == "reference":
        return [
            section(
                pair,
                "参考动作对比",
                "G1 关节参考    /    运动学展示    /    未经过控制器",
                "ref",
                0.0,
                "motion",
                labels=["重定向原始参考", "Refine 中等参考"],
            )
        ]
    if kind == "strength":
        return [
            section(
                ["light", "medium", "strong"],
                "三档强度对比",
                "GRIT + MuJoCo 仿真    /    相同跟踪器与物理参数",
                start=0.0,
                stop="motion",
            )
        ]
    raise KeyError(kind)


class Display:
    def __init__(self, root, count, packs):
        self.tree = dict(np.load(root / "g1_mesh.npz"))
        self.data = {}
        for f in packs:
            self.data.update(dict(np.load(f, allow_pickle=False)))
        self.w = 1600 if count == 2 else 1800
        self.h = 900
        self.pw = self.w // count
        self.ystart = 92
        self.yend = 740
        self.stage = Studio(self.tree, self.pw, self.yend - self.ystart)
        self.actors = {}
        self.count = count

    def actor(self, name, channel):
        key = name + "__" + channel
        if key not in self.actors:
            a = Actor(
                self.data[key], self.tree, self.data[name + "__ref"], self.data[name + "__contact"]
            )
            a.pre = int(self.data[name + "__prefix"])
            a.n = int(self.data[name + "__n"])
            self.actors[key] = a
        return self.actors[key]

    def setup(self, spec):
        self.spec = spec
        names = spec["names"]
        channel = spec["channel"]
        self.aa = [self.actor(k, channel) for k in names]
        assert len(self.aa) == self.count
        a = self.aa[0]
        assert all((b.pre, b.n, len(b.q)) == (a.pre, a.n, len(a.q)) for b in self.aa)
        self.reference = channel == "ref"
        self.colors = [PANELS[k][1] for k in names]
        if self.count == 2 and self.colors[0] == self.colors[1]:
            self.colors[0] = BLUE
        self.labels = spec["labels"] or [PANELS[k][0] for k in names]
        self.start = 0 if spec["start"] is None else round(spec["start"] * 50) + a.pre
        self.stop = (
            len(a.q)
            if spec["stop"] is None
            else a.pre + (a.n if spec["stop"] == "motion" else round(spec["stop"] * 50))
        )
        if self.start < 0 or self.stop > len(a.q) or self.start >= self.stop:
            raise ValueError("Invalid frame window")
        self.static = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(self.static)
        d.rounded_rectangle((35, 23, 106, 69), 9, fill=TEAL)
        text(d, 70, 48, "G1", 34, BG, "strong", "mm")
        text(d, 127, 44, spec["title"], 32, FG, "bold")
        title_end = d.textbbox((127, 44), spec["title"], font=font(32, "bold"), anchor="lm")[2]
        d.line((title_end + 27, 30, title_end + 27, 62), RULE, width=2)
        text(d, title_end + 52, 45, spec["hint"], 21, DIM)
        text(d, self.w - 430, 46, f"{spec['speed']:g}×", 27, TEAL, "digit")
        text(d, self.w - 341, 44, "舞蹈时间", 19, DIM)
        note = spec["note"]
        if note is None:
            note = (
                "角度与速度取自目标轨迹    ·    画面为跟随镜头，网格固定在地面"
                if self.reference
                else "画面跟随骨盆平移    ·    水平偏差相对各自参考轨迹，关节误差取同帧 29 个关节均方根"
            )
        text(d, 38, 870, note, 18, DIM)
        text(
            d,
            self.w - 38,
            871,
            "MOTION ADAPT     /     G1   29 DOF     /     50 Hz",
            19,
            DIM,
            "digit",
            "rm",
        )
        for n in range(1, self.count):
            d.line((n * self.pw, 754, n * self.pw, 837), RULE, 2)
        for j, b in enumerate(self.aa):
            b.markers = {}
            for k in ("tilt", "rmse", "drift", "gap", "joint_speed", "heading"):
                b.markers[k] = getattr(b, k)
            if spec["metric"] == "turn":
                b.markers["heading"] = b.heading - b.heading[self.start]
        self.metrics = (
            (
                ("tilt", "骨盆倾角", "°", 1, 1.0),
                ("gap", "双踝高度差", "cm", 1, 100.0),
                ("joint_speed", "最大关节速度", "rad/s", 1, 1.0),
            )
            if self.reference
            else (
                ("tilt", "骨盆倾角", "°", 1, 1.0),
                ("rmse", "关节误差", "rad", 3, 1.0),
                ("drift", "水平偏差", "m", 2, 1.0),
            )
        )
        if spec["metric"] == "turn":
            self.metrics = (
                ("heading", "累计朝向变化", "°", 0, 1.0),
                self.metrics[0],
                self.metrics[-1],
            )
        if spec["metric"] == "gap":
            self.metrics = (
                ("gap", "双踝高度差", "cm", 1, 100.0),
                self.metrics[0],
                self.metrics[-1],
            )
        if spec["metric"] == "z":
            for b in self.aa:
                b.markers["z"] = b.q[:, 2]
            self.metrics = (("z", "骨盆高度", "cm", 1, 100), self.metrics[0], self.metrics[-1])
        if spec["metric"] == "jump":
            for b in self.aa:
                # Rolling exposure from the actual 200 Hz signal over the past second.
                air = (b.contacts[:, :, :2].sum(2) == 0).sum(1)
                b.markers["air"] = np.convolve(air, np.ones(50))[: len(air)] * 5
                b.markers["z"] = b.q[:, 2]
            self.metrics = (
                ("air", "近 1 秒腾空时长", "ms", 0, 1),
                ("z", "骨盆高度", "cm", 1, 100),
                self.metrics[0],
            )
        for j in range(self.count):
            for k, (_, label, _, _, _) in enumerate(self.metrics):
                text(d, j * self.pw + 36 + k * self.pw // 3, 769, label, 20, DIM)
        return self

    def frame(self, i):
        scene = self.static.copy()
        s = self.spec
        for j, a in enumerate(self.aa):
            px = j * self.pw
            scene.paste(
                Image.fromarray(self.stage.render(a, i, angle=s["angle"])), (px, self.ystart)
            )
        d = ImageDraw.Draw(scene)
        a = self.aa[0]
        t = (i - a.pre) / 50
        phase = "准备" if t < 0 else ("收势" if t >= a.n / 50 else None)
        clock = stamp_time(t) if phase is None else phase
        text(
            d,
            self.w - 136,
            47,
            clock,
            32 if phase is None else 24,
            FG,
            "digit" if phase is None else "bold",
            "rm",
        )
        text(d, self.w - 122, 47, "/ " + stamp_time(a.n / 50) + " s", 21, DIM, "digit")
        for j, a in enumerate(self.aa):
            left = j * self.pw
            color = self.colors[j]
            label = self.labels[j]
            if j:
                d.line((left, self.ystart, left, self.yend), "#C0CCDA", 2)
            d.rounded_rectangle((left + 36, 119, left + 43, 151), 3, fill=DARK[color])
            text(d, left + 59, 133, label, 28, DARK[color], "bold")
            if not self.reference:
                near = a.contacts[i, :, :2].sum(0) > 0
                for n, foot in enumerate(("左", "右")):
                    xx = left + self.pw - 119 + 43 * n
                    d.rounded_rectangle(
                        (xx, 119, xx + 34, 151), 8, fill=DARK[color] if near[n] else "#DDE4EB"
                    )
                    text(
                        d, xx + 17, 134, foot, 18, "white" if near[n] else "#788796", "bold", "mm"
                    )
                text(d, left + self.pw - 130, 134, "触地", 18, "#607080", anchor="rm")
            for k, (key, lbl, unit, dec, mul) in enumerate(self.metrics):
                x = left + 36 + k * self.pw // 3
                value = float(a.markers[key][i]) * mul
                num = f"{value:.{dec}f}"
                text(d, x, 816, num, 41, color, "digit")
                dx = round(d.textlength(num, font=font(41, "digit")))
                text(d, x + dx + 6, 819, unit, 20, FG, "digit")
        d.rectangle((0, self.yend - 5, self.w, self.yend - 1), fill="#BDCBDA")
        full = round((i - self.start + 1) / (self.stop - self.start) * self.w)
        d.rectangle((0, self.yend - 5, full, self.yend - 1), fill="#009E92")
        return scene


def make(root, packs, kind, out, fps=50, thumbnail=None, labels=None, angle=None):
    blocks = scenes(kind)
    if labels:
        blocks[0]["labels"] = labels
    if angle is not None:
        blocks[0]["angle"] = angle
    stage = Display(root, len(blocks[0]["names"]), packs)
    writer = None
    count = 0
    ts = time.monotonic()
    if thumbnail is None:
        writer = movie(out, stage.w, stage.h, fps)
    try:
        for ix, block in enumerate(blocks):
            stage.setup(block)
            if thumbnail is not None:
                idx = (
                    stage.aa[0].pre + int(round(thumbnail * 50))
                    if thumbnail >= 0
                    else (stage.start + stage.stop) // 2
                )
                if not 0 <= idx < len(stage.aa[0].q):
                    raise ValueError("Thumbnail lies outside the available trajectory")
                stage.frame(idx).save(out.with_name(out.stem + str(ix) + ".png"))
                continue
            rate = block["speed"] * 50 / fps
            num = round((stage.stop - stage.start) / rate)
            for frame in range(num):
                i = stage.start + int(frame * rate)
                canvas = stage.frame(i)
                writer.stdin.write(canvas.tobytes())
                count += 1
                if count % 500 == 0:
                    print(kind, ix, count, round(time.monotonic() - ts, 2), "seconds", flush=True)
    finally:
        if writer:
            writer.stdin.close()
            if writer.wait() != 0:
                raise RuntimeError("Video encoder failed")
    print("Done", out, count, round(time.monotonic() - ts, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path, help="Directory containing the generated g1_mesh.npz")
    p.add_argument(
        "kind",
        choices=[
            "actual",
            "reference",
            "strength",
        ],
    )
    p.add_argument("out", type=Path)
    p.add_argument("packs", type=Path, nargs="+")
    p.add_argument("--fps", type=int, choices=[25, 50], default=50)
    p.add_argument("--thumbnail", type=float)
    make(**vars(p.parse_args()))
