"""Verify motions and videos and summarize the held-out music clips."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
import wave

import numpy as np
from scipy.signal import correlate

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("audio_decode", "audio_reopen", "music55", "muq_load", "muq_features",
          "retrieval_load", "retrieval_search", "generator_load", "autoregressive",
          "vq_decode", "quality_metrics", "render_and_mux")


def average(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return statistics.mean(values) if values else None


def number(value, ndigits=2):
    return "—" if value is None else f"{value:.{ndigits}f}"


def compare_mux_audio(source, video, duration):
    rate = 8000
    width = rate // 10

    def read(path, start):
        pcm = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-ss", str(start), "-i", str(path),
            "-t", "2", "-map", "0:a:0", "-ar", str(rate), "-ac", "1", "-f", "f32le", "pipe:1",
        ])
        signal = np.frombuffer(pcm, dtype="<f4")
        return signal - signal.mean()

    lags, coefficients = [], []
    for start in (1, round(duration / 2, 3), duration - 3):
        x, y = read(source, start), read(video, start)
        length = min(len(x), len(y))
        x, y = x[:length], y[:length]
        corr = correlate(y, x, method="fft")
        mid = length - 1
        lag = int(np.argmax(corr[mid - width:mid + width + 1])) - width
        coefficient = float(corr[mid + lag] / (np.linalg.norm(x) * np.linalg.norm(y)))
        if not np.isfinite(coefficient) or coefficient < .95 or abs(lag) > rate / 30:
            raise ValueError(f"Audio track failed waveform synchronization: {video}, {start}s")
        lags.append(lag * 1000 / rate)
        coefficients.append(coefficient)
    return max(map(abs, lags)), min(coefficients)


def verify(run, row, decode):
    sample = run / "samples" / row["sample"]
    metric = json.loads((sample / "metrics.json").read_text())
    quality = json.loads((sample / "quality.json").read_text())
    if metric["status"] != "complete":
        raise ValueError(f"Incomplete: {sample}")
    joints = np.load(sample / "motion/joints.npy", mmap_mode="r", allow_pickle=False)
    features = np.load(sample / "motion/features_264.npy", mmap_mode="r", allow_pickle=False)
    codes = np.load(sample / "motion/tokens.npy", mmap_mode="r", allow_pickle=False)
    target = row["input_s"] * 30
    if joints.shape != (target, 22, 3) or features.shape != (target, 264):
        raise ValueError(f"Motion shape mismatch: {sample}")
    if not np.isfinite(joints).all() or not np.isfinite(features).all():
        raise ValueError(f"Nonfinite motion: {sample}")
    if codes.shape != ((target + 3) // 4, 3) or codes.min() < 0 or codes.max() > 511:
        raise ValueError(f"Invalid VQ token array: {sample}")
    video = sample / "video/dance.mp4"
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video),
    ], text=True))
    v, a = [next(s for s in probe["streams"] if s["codec_type"] == kind)
            for kind in ("video", "audio")]
    if int(v["nb_frames"]) != target or v["avg_frame_rate"] != "30/1":
        raise ValueError(f"Video frame timing mismatch: {sample}")
    if any(abs(float(s["duration"]) - row["input_s"]) > 0.035 or
           abs(float(s["start_time"])) > 0.035 for s in (v, a)):
        raise ValueError(f"Audio/video timing mismatch: {sample}")
    if decode:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2",
                        "-i", str(video), "-f", "null", "-"], check=True)
    audio_lag, audio_similarity = compare_mux_audio(ROOT / row["audio"], video, row["input_s"])
    feet = joints[:, [10, 11], :]
    step = np.diff(feet, axis=0) * 30
    ground = np.quantile(feet[:, :, 1], .10)
    low = (feet[:-1, :, 1] <= ground + .06) & (feet[1:, :, 1] <= ground + .06)
    candidate_contact = low & (np.abs(step[:, :, 1]) < .10)
    lateral = np.linalg.norm(step[..., [0, 2]], axis=2)
    foot_slide_pct = float((lateral[candidate_contact] > .20).mean() * 100) if candidate_contact.any() else None
    summaries = quality["beat_by_30s"]
    return dict(
        sample=row["sample"], title=row["title"], genre=row["genre"],
        clip_start_s=row["start_s"], clip_end_s=row["end_s"], input_s=metric["input_s"],
        motion_s=metric["motion_s"], motion_delta_s=metric["motion_minus_input_s"],
        video_s=float(v["duration"]), muxed_audio_s=float(a["duration"]), frames=target,
        audio_track_max_abs_lag_ms=audio_lag, audio_track_min_correlation=audio_similarity,
        generation_windows=metric["generation_windows"], total_s=metric["measured_process_s"],
        stages_total_s=metric["total_s"], peak_gpu_used_mib=metric["peak_gpu_used_mib"],
        peak_torch_allocated_mib=metric["peak_torch_allocated_mib"],
        peak_torch_reserved_mib=metric["peak_torch_reserved_mib"],
        candidate_foot_slide_pct=foot_slide_pct,
        **{name + "_s": metric["stages"].get(name, {}).get("elapsed_s", 0) for name in STAGES},
        beat_alignment=quality["beat_alignment"], music_beats=quality["music_beats"],
        motion_beats=quality["motion_beats"], median_abs_beat_error_ms=quality["median_abs_beat_error_ms"],
        first_30s_ba=summaries[0]["score"] if summaries else None,
        last_30s_ba=summaries[-1]["score"] if summaries else None,
        first_30s_signed_ms=summaries[0]["median_signed_ms"] if summaries else None,
        last_30s_signed_ms=summaries[-1]["median_signed_ms"] if summaries else None,
        median_joint_speed_mps=quality["median_joint_speed_mps"],
        p95_joint_speed_mps=quality["p95_joint_speed_mps"],
        p95_relative_bone_length_deviation=quality["p95_relative_bone_length_deviation"],
        seams=len(quality["seams"]), fast_seams=sum(s["exceeds_clip_p95"] for s in quality["seams"]),
        max_static_s=quality["max_static_s"], long_static_s=quality["long_static_s"],
        near_repeat_pct=quality["near_repeat_pct"], token0_unique=quality["token0_unique"],
        token0_perplexity=quality["token0_perplexity"], root_path_m=quality["root_path_m"],
        input=row["audio"], motion=str((sample / "motion/joints.npy").relative_to(run)),
        video=str(video.relative_to(run)),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--decode-video", action="store_true")
    ap.add_argument("--observations", type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    manifest = json.loads((ROOT / "inputs/clips_manifest.json").read_text())
    assert len(manifest) == 20 and len({r["source"] for r in manifest}) == 4
    for row in manifest:
        with wave.open(str(ROOT / row["audio"])) as wav:
            assert wav.getnframes() == wav.getframerate() * row["input_s"]
        assert 0 < row["start_s"] < row["end_s"] < row["source_seconds"]
    rows = []
    for row in manifest:
        if row["selected"]:
            rows.append(verify(run, row, args.decode_video))
            print(f"Verified {row['sample']}", flush=True)
    assert len(rows) == 10
    with (run / "results.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    peak = max(rows, key=lambda row: row["peak_gpu_used_mib"])
    report = [
        "# InfiniteDance 推理复现报告", "",
        "使用公开预训练权重。每首参考曲目裁剪 5 个内部片段，每种时长选 2 个推理。"
        "结构化关节、动作特征和 RVQ token、带原片段音频的 MP4 均已保存。", "",
        f"10 个样本全部严格达到目标时长，共 {sum(r['frames'] for r in rows):,} 帧。"
        f"最大采样显存为 {peak['peak_gpu_used_mib']:,} MiB（{peak['sample']}）。"
        f"各样本端到端计时合计 {sum(r['total_s'] for r in rows):.1f} 秒。"
        "端到端计时计入阶段间开销、模型加载和渲染，分两次执行时只累加实际进程时间。"
        "NVML 通过 nvidia-smi 每 100 ms 采样设备显存，CSV 同时保留 PyTorch 分配及缓存峰值。", "",
        "## 样本与用时", "",
        "| 样本 | 原曲区间（秒） | 音乐 / 动作（秒） | 窗口 | 总耗时（秒） | 自回归（秒） | 显存峰值（MiB） | BA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        report.append(f"| {row['title']} | {row['clip_start_s']}–{row['clip_end_s']} | "
                      f"{row['input_s']:.0f} / {row['motion_s']:.2f} | {row['generation_windows']} | "
                      f"{row['total_s']:.1f} | {row['autoregressive_s']:.1f} | "
                      f"{row['peak_gpu_used_mib']} | {number(row['beat_alignment'],3)} |")
    report += ["", "各阶段细项、对应文件和源音频记录见 `results.csv`。视频同步以每个 MP4 的"
               f"流起点、时长和 30 fps 帧数核对。在每个视频首部、中段和尾部各取 2 秒原声交叉相关，"
               f"最大偏移 {max(r['audio_track_max_abs_lag_ms'] for r in rows):.3f} 毫秒。"
               "这项检查验证封装的音轨，动作卡点见 BA。" +
               ("所有 MP4 另做了完整解码验证。" if args.decode_video else ""), "",
               "## 风格与时长观察", "",
               "| 风格 | 样本数 | 平均 BA | 平均中位关节速度（m/s） | 平均疑似重复比例 |",
               "| --- | ---: | ---: | ---: | ---: |"]
    for genre in dict.fromkeys(row["genre"] for row in rows):
        items = [r for r in rows if r["genre"] == genre]
        report.append(f"| {genre} | {len(items)} | {number(average(items,'beat_alignment'),3)} | "
                      f"{number(average(items,'median_joint_speed_mps'))} | {number(average(items,'near_repeat_pct'),1)}% |")
    report += ["", "| 时长（秒） | 平均总耗时（秒） | 平均 BA | 最长低速（秒） | 接缝速度超本片 P95 |",
               "| ---: | ---: | ---: | ---: | ---: |"]
    for seconds in (15, 30, 60, 120, 180):
        items = [r for r in rows if r["input_s"] == seconds]
        report.append(f"| {seconds} | {number(average(items,'total_s'),1)} | "
                      f"{number(average(items,'beat_alignment'),3)} | {max(r['max_static_s'] for r in items):.2f} | "
                      f"{sum(r['fast_seams'] for r in items)} / {sum(r['seams'] for r in items)} |")
    report += ["", "### 长片段节奏", "",
               "| 曲目 | 时长（秒） | 首 30 秒 BA | 末 30 秒 BA | 首段中位偏移（毫秒） | 末段中位偏移（毫秒） |",
               "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in [r for r in rows if r["input_s"] >= 120]:
        report.append(f"| {row['title']} | {row['input_s']:.0f} | {number(row['first_30s_ba'],3)} | "
                      f"{number(row['last_30s_ba'],3)} | {number(row['first_30s_signed_ms'],0)} | "
                      f"{number(row['last_30s_signed_ms'],0)} |")
    if args.observations:
        report += ["", args.observations.read_text(encoding="utf-8").strip()]
    report += [
        "", "## 指标口径与适用范围", "",
        "- BA 沿用发布版定义。比较 Music55 中的音乐节拍和原始关节平均速度经高斯平滑后的局部低点。"
        "偏移是最近速度低点的时刻减去音乐节拍，可能在不同拍之间跳转。每 30 秒的明细见各样本的 `quality.json`。",
        "- 疑似重复比例衡量 1 秒根相对姿势窗口在至少 4 秒以前能否找到 RMS 坐标距离小于 5.5 cm 的片段。"
        "低速定义为全关节平均速度低于 0.10 m/s，接缝速度超本片 P95 仅标记需抽查的位置。"
        "疑似脚滑是在低高度、低垂直速度的脚尖样本中，水平速度大于 0.20 m/s 的比例。",
        "- 每风格只选用一首歌，时长之间的风格也有差异。此处结果用于描述本轮样本。"
        "动作自然度、丰富度与音乐段落变化仍需结合视频判断。",
        "", "## 曲目", "",
        "完整音频使用创作者可下载版本。每段均从曲中连续截取，保留片段所在时间轴上的原声。",
    ]
    for row in {r["title"]: r for r in manifest}.values():
        report.append(f"- {row['title']} — {row['artist']}，{row['genre']}，裁剪用于本次测试。"
                      f" [曲目来源]({row['source_url']}) · [CC BY 4.0]({row['license']})")
    report += ["", "环境、单文件入口和生成流程调整见项目根目录的 `README.md`。", ""]
    (run / "REPORT.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
