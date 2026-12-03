"""Generate one continuous InfiniteDance performance from an audio file."""
import argparse
import contextlib
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "All_LargeDanceAR"
DATA = ROOT / "InfiniteDanceData"
MUQ = ROOT / "weights/MuQ-large-msd-iter"
sys.path.insert(0, str(UPSTREAM))

import numpy as np
import torch

FPS = 30
MUQ_FPS = 25
MUSIC_WINDOW = 320
DANCE_WINDOW = 288
OVERLAP = 96
TOKEN_STEP = DANCE_WINDOW - OVERLAP
RETRIEVAL_STRIDE = 192
DEFAULT_STYLE = "Popular"
DANCE_STYLES = ("Ballet", "Popular", "Latin", "Modern", "Folk", "Classic")
SEED = 42
SAMPLE_RATE = 48000
TRIPLET = 3
VQ_FRAMES = 4
DEVICE = torch.device("cuda:0")


def save_json(path, data):
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


class Sample:
    def __init__(self, audio, output, resume, style):
        self.audio = audio
        self.output = output
        self.features = output / "features"
        self.motion = output / "motion"
        self.video = output / "video"
        for path in (self.features, self.motion, self.video):
            path.mkdir(parents=True, exist_ok=True)
        self.metrics_path = output / "metrics.json"
        if resume:
            self.metrics = json.loads(self.metrics_path.read_text())
            if self.metrics["style"] != style:
                raise ValueError("Dance style changed after feature preparation")
        else:
            self.metrics = {"sample": audio.stem, "audio_file": str(audio), "fps": FPS,
                            "muq_fps": MUQ_FPS, "style": style, "seed": SEED,
                            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                            "stages": {}}
        self.metrics["status"] = "running"
        self.write()

    def write(self):
        stages = self.metrics["stages"].values()
        self.metrics["total_s"] = sum(item["elapsed_s"] for item in stages)
        self.metrics["peak_torch_allocated_mib"] = max(
            (item["peak_torch_allocated_mib"] for item in stages), default=0)
        self.metrics["peak_torch_reserved_mib"] = max(
            (item["peak_torch_reserved_mib"] for item in stages), default=0)
        save_json(self.metrics_path, self.metrics)

    @contextlib.contextmanager
    def stage(self, name):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        print(f"[{self.audio.stem}] {name}", flush=True)
        yield
        torch.cuda.synchronize()
        stats = dict(
            elapsed_s=round(time.perf_counter() - started, 4),
            peak_torch_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 3),
            peak_torch_reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20, 3),
        )
        self.metrics["stages"][name] = stats
        self.write()
        print(f"[{self.audio.stem}] {name}: {stats['elapsed_s']:.2f}s", flush=True)


def decode_audio(source, wav):
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y", "-i", str(source),
        "-map", "0:a:0", "-ar", str(SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(wav),
    ], check=True)
    with wave.open(str(wav)) as handle:
        samples = handle.getnframes()
    if samples <= 0:
        raise ValueError("No samples in input audio")
    return samples


def available_references(names, styles, embeddings):
    # The released index also lists windows whose source motions were omitted.
    motion_dir = DATA / "dance/alldata_new_joint_vecs264_ft_balanced"
    lengths = {}
    keep = []
    for i, name in enumerate(names):
        clip, span = name.rsplit("@", 1)
        if clip not in lengths:
            source = motion_dir / (clip + ".npy")
            lengths[clip] = len(np.load(source, mmap_mode="r")) if source.is_file() else 0
        start, end = map(int, span.split("_"))
        if 0 <= start < end <= lengths[clip]:
            keep.append(i)
    return [names[i] for i in keep], [styles[i] for i in keep], embeddings[keep]


def prepare(sample, audio, audio_samples):
    from utils.extract_muq import MuQ, extract_one
    from RetrievalNet.extract_music55 import extract_music55
    from RetrievalNet import retrieve

    feature_audio = audio
    if audio_samples < SAMPLE_RATE:
        feature_audio = audio.with_name("padded_analysis.wav")
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(audio),
            "-af", "apad=whole_dur=1", str(feature_audio),
        ], check=True)
    with sample.stage("music55"):
        music55 = extract_music55(feature_audio)
        if not np.isfinite(music55).all():
            raise ValueError("Nonfinite Music55 features")
        np.save(sample.features / "music55.npy", music55)
        sample.metrics["music55_frames"] = len(music55)
    with sample.stage("muq_load"):
        muq = MuQ.from_pretrained(str(MUQ), local_files_only=True).to(DEVICE).eval()
    with sample.stage("muq_features"):
        music = extract_one(muq, str(feature_audio), DEVICE)
        expected = MUQ_FPS * max(1, audio_samples / SAMPLE_RATE)
        if music.ndim != 2 or music.shape[1] != 1024 or abs(len(music) - expected) > 2:
            raise ValueError(f"Unexpected MuQ timeline: {music.shape} vs ~{expected:.2f} frames")
        if not np.isfinite(music).all():
            raise ValueError("Nonfinite MuQ features")
        np.save(sample.features / "muq.npy", music)
        sample.metrics["muq_frames"] = len(music)
    del muq
    torch.cuda.empty_cache()

    with sample.stage("retrieval_load"):
        style_map = json.loads((DATA / "styles/all_style_map.json").read_text())
        names, styles, bank = retrieve._load_motion_embeddings(
            DATA / "dance/retrievalnet_motion_embeddings.npz", style_map)
        names, styles, bank = available_references(names, styles, bank)
        net = retrieve._load_model(
            UPSTREAM / "RetrievalNet/configs/largedance/musicbody/InterCLIP.yaml",
            UPSTREAM / "models/retrievalnet/retrievalnet_audio55_motion264.ckpt", DEVICE)
    with sample.stage("retrieval_search"):
        cache = retrieve.retrieve(music55, net, names, styles, bank, DEVICE, top_k=20)
        save_json(sample.features / "retrieval.json", cache)
        sample.metrics["retrieval_windows"] = len(cache)
    del net, names, styles, bank
    torch.cuda.empty_cache()


def load_dance_models():
    import infer_llama_infinitedance as upstream
    from models.motion import load_vqvae_model

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    vq, codebooks, options = load_vqvae_model(
        checkpoint_path=UPSTREAM / "models/checkpoints/dance_vqvae.pth", device=DEVICE)
    if len(codebooks) != TRIPLET or options.stride_t ** options.down_t != VQ_FRAMES:
        raise ValueError("Unexpected VQ-VAE stride or quantizer count")
    vq.use_velocity_decoder = bool(options.vel_decoder)
    vq.use_rotation_decoder = bool(options.rot_decoder)
    model = upstream.Music2DanceLlamaModel(
        pretrained_model_name=str(UPSTREAM / "models/Llama3.2-1B"),
        vocab_size=upstream.TOTAL_VOCAB_SIZE,
        dance_token_start=upstream.DANCE_TOKEN_START,
        dance_token_increment=upstream.DANCE_TOKEN_INCREMENT,
        dance_ranges_count=upstream.DANCE_RANGES_COUNT,
        num_styles=len(upstream.GENRES), style_embedding_dim=64,
        music_enc_dim=1024, dance_enc_dim=1024, llama_hidden_dim=2048,
        bridge_hidden_dim=2048, bridge_num_heads=8, dance_retrieval_cond_dim=264,
        music_len=MUSIC_WINDOW, retrieval_dance_len=384, codebooks=codebooks,
    )
    weights = torch.load(
        UPSTREAM / "output/exp_m2d_infinitedance/best_model_stage2.pt", map_location="cpu")
    model.load_state_dict(weights, strict=True)
    model.to(DEVICE).eval()
    return model, vq, codebooks


def generate(sample, model, target_frames):
    from infer_llama_infinitedance import GENRE_TO_IDX, generate_dance_sequence
    from utils.get_top10_mofea264 import get_top_mofea_specific_style

    style = sample.metrics["style"]
    music = np.load(sample.features / "muq.npy")
    windows = json.loads((sample.features / "retrieval.json").read_text())
    target_tokens = math.ceil(target_frames / VQ_FRAMES) * TRIPLET
    tokens, trace = [], []
    window_count = 1 + max(0, math.ceil((target_tokens - DANCE_WINDOW) / TOKEN_STEP))
    for index in range(window_count):
        token_start = index * TOKEN_STEP
        action_start = token_start * VQ_FRAMES // TRIPLET
        music_start = action_start * MUQ_FPS // FPS
        music_window = music[music_start:music_start + MUSIC_WINDOW]
        if not len(music_window):
            raise ValueError(f"No MuQ features at frame {music_start}")
        if len(music_window) < MUSIC_WINDOW:
            music_window = np.pad(music_window, ((0, MUSIC_WINDOW - len(music_window)), (0, 0)), mode="edge")

        # Retrieval windows use the 30 fps Music55 timeline and start every 192 frames.
        retrieval_index = min((action_start + RETRIEVAL_STRIDE // 2) // RETRIEVAL_STRIDE,
                              len(windows) - 1)
        result = get_top_mofea_specific_style(
            name="retrieval", idx=retrieval_index, style=style, infertype="infinitedance",
            retrieval_path=str(sample.features), top_k=10)
        if len(result) != 6 or result[0] is None:
            raise ValueError(f"Missing public retrieval motions for window {index + 1}")
        condition, _, _, _, neighbors, token_segments = result
        if index:
            prefix = np.array(tokens[-OVERLAP:-OVERLAP + 60], dtype=np.int64)
        else:
            prefix = np.array(token_segments[0]["tokens"][:60], dtype=np.int64) if token_segments else None
        generate_tokens = min(DANCE_WINDOW, target_tokens - token_start)
        window_tokens = generate_dance_sequence(
            model, music_window, GENRE_TO_IDX[style], condition, prev_dance_tokens=prefix,
            max_dance_length=generate_tokens, temperature=0.8, top_k=15, top_p=0.95,
            device=DEVICE, disable_tqdm=True)
        if len(window_tokens) != generate_tokens:
            raise ValueError(f"Autoregressive output stopped at {len(window_tokens)}/{generate_tokens} tokens")
        retained = window_tokens[OVERLAP:] if index else window_tokens
        trace.append(dict(window=index + 1, music_muq_start=music_start,
                          retrieval_index=retrieval_index, token_start=token_start,
                          retained_start_frame=len(tokens) * VQ_FRAMES // TRIPLET,
                          generated=len(window_tokens), retained=len(retained),
                          retrieval_neighbors=len(neighbors)))
        tokens.extend(retained.tolist())
        print(f"[{sample.audio.stem}] window {index + 1}/{window_count}, tokens {len(tokens)}/{target_tokens}",
              flush=True)
    save_json(sample.features / "windows.json", trace)
    sample.metrics["generation_windows"] = len(trace)
    return np.asarray(tokens, dtype=np.int64), trace


@torch.no_grad()
def decode_motion(sample, vq, codebooks, tokens, target_frames):
    from utils.tokens2smpl import motion_detokenizer, motion_embedding, recover_from_ric264
    from render_quality import JOINT_NAMES, PARENTS

    codes = tokens.reshape(-1, TRIPLET) - np.array([4096, 4608, 5120])
    if codes.min() < 0 or codes.max() > 511:
        raise ValueError("Out-of-range residual VQ tokens")
    meta = DATA / "dance/vqvae_train_20260522/meta"
    mean, std = np.load(meta / "Mean.npy"), np.load(meta / "Std.npy")
    latent = motion_embedding(torch.from_numpy(codes).to(DEVICE).unsqueeze(0), codebooks, DEVICE)
    decoded = motion_detokenizer(latent, vq, mean, std)
    if len(decoded) < target_frames:
        raise ValueError(f"VQ-VAE decoded only {len(decoded)} of {target_frames} frames")
    features = np.asarray(decoded[:target_frames], dtype=np.float32)
    joints = recover_from_ric264(features)
    if joints.shape != (target_frames, 22, 3) or not np.isfinite(joints).all() or not np.isfinite(features).all():
        raise ValueError(f"Invalid decoded motion: {joints.shape}")
    np.save(sample.motion / "joints.npy", joints)
    np.save(sample.motion / "features_264.npy", features)
    np.save(sample.motion / "tokens.npy", codes.astype(np.int16))
    save_json(sample.motion / "format.json", {
        "joints": {"shape": list(joints.shape), "dtype": "float32", "fps": FPS,
                   "coordinates": "upstream world-space XYZ, Y-up, meters", "start_time_s": 0,
                   "joint_names": JOINT_NAMES, "parents": PARENTS},
        "features_264": "Original decoded 264D motion before optional pose editing",
        "tokens": "Indices 0..511 for each of the three residual codebooks; each row decodes to 4 frames",
        "decoded_before_trim": len(decoded), "trimmed_motion_frames": len(decoded) - len(joints),
    })
    return joints, codes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--style", choices=DANCE_STYLES, default=DEFAULT_STYLE, help="target dance style (default: %(default)s)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--continue-prepared", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    audio = args.audio.expanduser().resolve(strict=True)
    output = (args.output or ROOT / "outputs" /
              (audio.stem + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if output.exists() and not args.continue_prepared:
        raise FileExistsError(f"Output already exists: {output}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU must be visible")
    started = time.perf_counter()
    os.chdir(UPSTREAM)
    torch.set_num_threads(4)
    sample = Sample(audio, output, args.continue_prepared, args.style)
    try:
        with tempfile.TemporaryDirectory(prefix="audio-", dir=output) as directory:
            wav = Path(directory) / "audio.wav"
            with sample.stage("audio_reopen" if args.continue_prepared else "audio_decode"):
                audio_samples = decode_audio(audio, wav)
                if args.prepare_only or args.continue_prepared:
                    with audio.open("rb") as handle:
                        digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    if args.continue_prepared and sample.metrics["audio_sha256"] != digest:
                        raise ValueError("Audio changed after feature preparation")
                    sample.metrics["audio_sha256"] = digest
                sample.metrics["input_s"] = audio_samples / SAMPLE_RATE
            if not args.continue_prepared:
                prepare(sample, wav, audio_samples)
            if args.prepare_only:
                sample.metrics["status"] = "prepared"
                return
            target_frames = (audio_samples * FPS + SAMPLE_RATE - 1) // SAMPLE_RATE
            with sample.stage("generator_load"):
                model, vq, codebooks = load_dance_models()
            with sample.stage("autoregressive"):
                tokens, windows = generate(sample, model, target_frames)
            del model
            torch.cuda.empty_cache()
            with sample.stage("vq_decode"):
                joints, codes = decode_motion(
                    sample, vq, codebooks, tokens, target_frames)
                sample.metrics.update(frames=len(joints), motion_s=len(joints) / FPS,
                                      motion_minus_input_s=len(joints) / FPS - sample.metrics["input_s"])
            del vq, codebooks
            torch.cuda.empty_cache()
            from render_quality import analyze, render
            with sample.stage("quality_metrics"):
                quality = analyze(joints, codes, np.load(sample.features / "music55.npy"), windows, FPS)
                save_json(sample.output / "quality.json", quality)
            with sample.stage("render_and_mux"):
                video = render(joints, wav, sample.video / "dance.mp4", FPS, sample.audio.stem)
                sample.metrics["video"] = video
            sample.metrics["status"] = "complete"
    except Exception as error:
        sample.metrics.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        sample.metrics["measured_process_s"] = round(
            sample.metrics.get("measured_process_s", 0) + time.perf_counter() - started, 3)
        sample.write()
    print(output)


if __name__ == "__main__":
    main()
