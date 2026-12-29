"""Install per-avatar idle clips for the Talk page as seamless loops.

Finds every .mp4 under --src whose path names an avatar (avatar<N>, from the file or folder name), and writes
bench/idle/avatar<N>.mp4: a loop with no jump at the seam. The source clip's frames 25..end are kept, and its last
--xfade seconds are crossfaded into its first --xfade seconds, so the loop's last frame runs on into its first.
Audio is dropped; the result is H.264 yuv420p with faststart, for a plain <video loop>.

  python bench/tools/idle_assets.py --src idleClips/perAvatar                 # Mac
  python bench/tools/idle_assets.py --src bench/outputs/idle_test/per         # server (per/avatarN/feed_400ms_c5.mp4)
"""
import argparse
import re
import subprocess
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]


def frames(p: Path) -> tuple[int, float]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-count_packets", "-show_entries",
                          "stream=nb_read_packets,r_frame_rate", "-of", "csv=p=0", str(p)],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    num, den = out[0].split("/")
    return int(out[1]), int(num) / int(den)


def make_loop(src: Path, dst: Path, xfade_s: float):
    n, fps = frames(src)
    k = round(xfade_s * fps)
    if n < 4 * k:
        raise SystemExit(f"{src}: {n} frames is too short for a {xfade_s}s crossfade")
    # A = frames k..n-k-1 (plain), B = last k frames, C = first k frames; loop = A + fade(B -> C)
    f = (f"[0:v]split=3[a][b][c];"
         f"[a]trim=start_frame={k}:end_frame={n - k},setpts=PTS-STARTPTS[A];"
         f"[b]trim=start_frame={n - k}:end_frame={n},setpts=PTS-STARTPTS[B];"
         f"[c]trim=start_frame=0:end_frame={k},setpts=PTS-STARTPTS[C];"
         f"[B][C]blend=all_expr='A*(1-N/{k - 1})+B*(N/{k - 1})'[D];"
         f"[A][D]concat=n=2:v=1:a=0,format=yuv420p[v]")
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-filter_complex", f, "-map", "[v]", "-an",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", f"{fps:g}",
                    "-movflags", "+faststart", str(dst)], check=True)
    return n - k, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=BENCH / "idle")
    ap.add_argument("--xfade", type=float, default=1.0, help="seam crossfade, seconds")
    a = ap.parse_args()
    found = {}
    for p in sorted(a.src.rglob("*.mp4")):
        m = re.search(r"(avatar\d+)", str(p.relative_to(a.src)))
        if m:
            found.setdefault(m.group(1), p)
    if not found:
        raise SystemExit(f"no avatar<N> clips under {a.src}")
    for name, p in sorted(found.items(), key=lambda kv: int(kv[0][6:])):
        n, fps = make_loop(p, a.out / f"{name}.mp4", a.xfade)
        print(f"{name}: {p.relative_to(a.src)} -> {a.out / (name + '.mp4')} ({n} frames, {n / fps:.1f}s loop)")


if __name__ == "__main__":
    main()
