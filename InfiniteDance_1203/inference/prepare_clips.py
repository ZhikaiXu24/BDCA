"""Create the 20 documented continuous excerpts and the 10-case benchmark list."""
import hashlib
import json
from pathlib import Path
import subprocess
import wave

ROOT = Path(__file__).resolve().parents[1]
DURATIONS = (15, 30, 60, 120, 180)
TRACKS = [
    ("hiphop_griphop", "Griphop", "Kevin MacLeod", "Hip-hop instrumental", ".mp3",
     "https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1100413",
     (53, 44, 43, 23, 12)),
    ("pop_my_favorite_regret", "My Favorite Regret", "Josh Woodward feat. Katie Pederson",
     "Acoustic pop ballad", ".mp3",
     "https://commons.wikimedia.org/wiki/File:Josh_Woodward_-_07_-_My_Favorite_Regret.ogg",
     (67, 57, 52, 44, 35)),
    ("funk_just_nasty", "Just Nasty", "Kevin MacLeod", "Funk", ".mp3",
     "https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1100518",
     (69, 54, 45, 34, 24)),
    ("edm_detection_mode", "EDM Detection Mode", "Kevin MacLeod", "EDM", ".mp3",
     "https://incompetech.com/music/royalty-free/index.html?isrc=USUAN1500026",
     (122, 109, 101, 74, 48)),
]
CHOSEN = {
    15: (0, 1),
    30: (2, 3),
    60: (0, 2),
    120: (1, 3),
    180: (0, 3),
}


def main():
    rows = []
    for track_index, (slug, title, artist, genre, suffix, url, starts) in enumerate(TRACKS):
        src = ROOT / "inputs/source" / (slug + suffix)
        source_seconds = float(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(src),
        ], text=True).strip())
        source_sha = hashlib.file_digest(src.open("rb"), "sha256").hexdigest()
        for duration, start in zip(DURATIONS, starts):
            if not (0 < start < start + duration < source_seconds):
                raise ValueError(f"Excerpt touches track boundary: {slug}, {duration}s")
            sample = f"{slug}_{duration:03d}s"
            clip = ROOT / f"inputs/clips/{slug}/{sample}.wav"
            clip.parent.mkdir(parents=True, exist_ok=True)
            temporary = clip.with_suffix(".partial.wav")
            try:
                subprocess.run([
                    "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-y",
                    "-ss", str(start), "-i", str(src), "-t", str(duration), "-map", "0:a:0",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(temporary),
                ], check=True)
                with wave.open(str(temporary)) as wav:
                    assert wav.getnframes() == duration * wav.getframerate(), sample
                temporary.replace(clip)
            finally:
                temporary.unlink(missing_ok=True)
            rows.append(dict(
                sample=sample, title=title, artist=artist, genre=genre, source_url=url,
                license="https://creativecommons.org/licenses/by/4.0/",
                source=str(src.relative_to(ROOT)), source_seconds=source_seconds,
                source_sha256=source_sha, start_s=start, end_s=start + duration,
                input_s=duration, audio=str(clip.relative_to(ROOT)),
                selected=track_index in CHOSEN[duration],
            ))
    rows.sort(key=lambda row: (row["input_s"], row["sample"]))
    (ROOT / "inputs/clips_manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Verified {len(rows)} excerpts, selected {sum(r['selected'] for r in rows)}.")


if __name__ == "__main__":
    main()

