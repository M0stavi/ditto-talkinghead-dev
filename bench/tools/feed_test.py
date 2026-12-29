"""Feed-size test: does feeding audio in small pieces (e.g. 20 ms, like a streaming TTS or a phone call) change
Ditto's output, latency or cost, compared with the 0.4 s pieces we feed now?

Audio goes into ditto_core.ThreadedTurn (Ditto's own threaded pipeline, as on the UI) in pieces of --feeds
milliseconds, at real-time speed (--realtime, default) or as fast as possible (--no-realtime). A second thread takes
frames out and stamps them. Per feed size it reports:
  ttfa_s        first frame minus first audio
  lat_med/max   frame appeared minus when its audio had arrived (median, max)
  stalls        gaps between frames > 80 ms after the first frame (only meaningful where Ditto keeps up: 4090)
  wall_rtf      last frame time / audio length (<= ~1 means it keeps up with real time)
  feed_ms_tot   time spent inside feed() calls (HuBERT + liveliness blink schedule), feed_ms_max = slowest call
  diff_vs_ref   mean |pixel difference| against the first feed size (0 = identical frames). With liveliness off
                this should be 0: HuBERT sees the same windows whatever the piece size. With liveliness on the blink
                schedule is recomputed from the audio received so far, so it can differ slightly.
Videos (one per feed size) go to --out, plus results.json.

Mac (reference only: Ditto runs ~12x slower than real time there, so latency numbers mean little, but frame equality,
feed cost and the videos are valid):
  python bench/tools/feed_test.py --audio clip.wav --feeds 400,20 --liveliness off --size 512
4090:
  python bench/tools/feed_test.py --backend trt --audio clip.wav --feeds 400,100,20 --liveliness c5 --head_amount 1.3
--audio also takes "tts:<Bangla text>" (made with the REVE TTS).
Packet delays (TTS or network late): --gap 1.5:0.6 stops delivery 1.5 s into the speech for 0.6 s, --jitter_ms adds
random per-packet delay; --policy wait,fill compares waiting for the late audio with feeding silence after
--fill_after_ms (see make_schedule). late_s = how far behind real time the stream ended up; fill_ms = silence fed.
  python bench/tools/feed_test.py --audio clip.wav --feeds 20 --policy wait,fill --gap 1.5:0.6 --liveliness c5
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import devutil  # noqa: E402,F401  (before torch)
import ditto_core  # noqa: E402
import numpy as np  # noqa: E402
from ditto_core import BENCH, HOP, DittoRunner, ThreadedTurn  # noqa: E402


def load_audio(spec: str, r: DittoRunner, out: Path) -> np.ndarray:
    if spec.startswith("tts:"):  # REVE TTS -> 16 kHz
        import httpx
        import soundfile as sf
        from scipy.signal import resample_poly
        with httpx.Client(timeout=60) as c:
            u = c.post("https://sttsapi.revesoft.com:8072/tts/audio-url", data={"text": spec[4:]}).json()["audio_url"]
            x, sr = sf.read(io.BytesIO(c.get(u).content), dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        if sr != r.sr:
            g = np.gcd(sr, r.sr)
            x = resample_poly(x, r.sr // g, sr // g).astype(np.float32)
        sf.write(out / "input.wav", x, r.sr)
        return x
    return r.load_audio(spec)


def make_schedule(audio: np.ndarray, sr: int, feed_ms: float, gaps=(), jitter_ms: float = 0.0,
                  policy: str = "wait", fill_after_ms: float = 100.0, seed: int = 0):
    """Packets as a TTS / phone stream would deliver them, and what we feed Ditto.

    Packet k (feed_ms of audio) arrives at its real-time position + any gap that starts before it (gaps: (at_s, len_s)
    of audio time: delivery stops at_s into the speech for len_s) + random jitter 0..jitter_ms (order kept).
    policy "wait": feed each packet when it arrives; Ditto just waits during a gap (video freezes once the player's
                   buffer runs out, and everything after the gap stays late by the gap length).
    policy "fill": the stream is due at real-time pace; if nothing has arrived fill_after_ms after it was due, feed
                   feed_ms of silence and repeat. The avatar keeps moving (mouth closes) and nothing after the gap
                   ends up late; a packet arriving after the fill is fed right after it.
    Returns [(time_s, samples, is_fill)] in feed order."""
    n = max(1, int(round(sr * feed_ms / 1000)))
    pieces = [audio[i:i + n] for i in range(0, len(audio), n)] or [audio[:0]]
    rng = np.random.default_rng(seed)
    arr, t_prev, pos = [], 0.0, 0
    for p in pieces:
        pos += len(p)
        t = pos / sr + sum(g_len for g_at, g_len in gaps if g_at < pos / sr)
        t = max(t + (rng.uniform(0, jitter_ms) / 1000 if jitter_ms else 0.0), t_prev)
        arr.append(t)
        t_prev = t
    if policy == "wait":
        return [(t, p, False) for t, p in zip(arr, pieces)]
    out, fed_s, fa = [], 0.0, fill_after_ms / 1000
    for t, p in zip(arr, pieces):
        while t > fed_s + len(p) / sr + fa:  # due time of this packet passed by more than fill_after: fill silence
            out.append((fed_s + n / sr + fa, np.zeros(n, np.float32), True))
            fed_s += n / sr
        out.append((t, p, False))
        fed_s += len(p) / sr
    return out


def run_once(r: DittoRunner, image, size, sched, realtime: bool, seed_key: str):
    """Feed the schedule into ThreadedTurn (at its times if realtime) and take frames in this thread."""
    turn = ThreadedTurn(r, image, size, live_seed=seed_key)  # same seed key for every run
    fed = np.concatenate([p for _, p, _ in sched]) if sched else np.zeros(0, np.float32)
    arrived_at = np.zeros(len(fed) + 1)  # time each fed sample had arrived (seconds after t0)
    feed_times, err = [], []
    t0 = time.perf_counter()

    def feeder():
        try:
            got = 0
            for k, (t, p, _) in enumerate(sched):
                if realtime:
                    wait = t0 + t - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                arrived_at[got:got + len(p) + 1] = time.perf_counter() - t0
                got += len(p)
                tf = time.perf_counter()
                turn.feed(p, last=k == len(sched) - 1)
                feed_times.append(time.perf_counter() - tf)
        except Exception as e:  # noqa: BLE001
            err.append(e)
            turn.abort()

    th = threading.Thread(target=feeder, daemon=True)
    th.start()
    frames, ftimes = [], []
    while True:
        f, _, times = turn.take(r.slice_frames, timeout=1.0)
        if f is not None:
            frames.append(f)
            ftimes += [t - t0 for t in times]
            continue
        if turn.done or (turn.ended and turn.emitted >= turn.n_frames):
            break
        if err:
            raise err[0]
    th.join()
    turn.finish()
    if err:
        raise err[0]
    frames = np.concatenate(frames) if frames else np.zeros((0,), np.uint8)
    ft = np.asarray(ftimes)
    avail = np.array([arrived_at[min((i + 1) * HOP, len(fed))] for i in range(len(ft))])
    lat = ft - avail
    gaps = np.diff(ft)
    dur = len(fed) / r.sr
    m = {"packets": sum(not f for _, _, f in sched), "fill_ms": 1000 * sum(len(p) for _, p, f in sched if f) / r.sr,
         "late_s": float(max(0.0, max((t - (c / r.sr) for t, c in zip([x[0] for x in sched], np.cumsum([len(x[1]) for x in sched]))), default=0.0))), "frames": int(len(ft)), "audio_s": dur,
         "ttfa_s": float(ft[0]) if len(ft) else None,
         "lat_med_s": float(np.median(lat)) if len(lat) else None, "lat_max_s": float(lat.max()) if len(lat) else None,
         "stalls": int((gaps > 0.08).sum()), "max_gap_s": float(gaps.max()) if len(gaps) else 0.0,
         "wall_rtf": float(ft[-1] / dur) if len(ft) else None,
         "feed_ms_tot": 1000 * float(sum(feed_times)), "feed_ms_max": 1000 * float(max(feed_times or [0]))}
    return frames, fed, m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True, help='16 kHz-convertible audio file, or "tts:<text>"')
    ap.add_argument("--feeds", default="400,20", help="piece sizes in ms; the first is the reference")
    ap.add_argument("--realtime", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--backend", default="pytorch", choices=list(ditto_core.BACKENDS))
    ap.add_argument("--device", default=None)
    ap.add_argument("--image", default=str(ditto_core.DEFAULT_IMAGE))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--liveliness", default="off", choices=["off", "c3", "c4", "c5"])
    ap.add_argument("--head_amount", type=float, default=1.3)
    ap.add_argument("--head_smooth", type=float, default=0.0, help="c4/c5 head one-euro cut-off in Hz (0 = off)")
    ap.add_argument("--smo_k_d", type=int, default=3, help="Ditto's head-pose moving average in frames (1 = off)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--gap", action="append", default=[], metavar="AT:LEN",
                    help="delivery stops AT s into the speech for LEN s (repeatable), e.g. --gap 1.0:0.5")
    ap.add_argument("--jitter_ms", type=float, default=0.0, help="random extra delay per packet, 0..J ms (order kept)")
    ap.add_argument("--policy", default="wait", help="gap policy, comma list: wait, fill (see make_schedule)")
    ap.add_argument("--fill_after_ms", type=float, default=100.0)
    ap.add_argument("--out", default=str(BENCH / "outputs" / "feed_test"))
    ap.add_argument("--save_videos", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    live = None
    if args.liveliness != "off":
        live = {"eyes": True, "head": True, "scale": 0.5, "lip": 1.0, "relax": 0.0, "preset": args.liveliness,
                "head_amount": args.head_amount, "head_smooth": args.head_smooth}
    r = DittoRunner(backend=args.backend, device=args.device, max_size=args.size, liveliness=live, smo_k_d=args.smo_k_d)
    audio = load_audio(args.audio, r, out)
    feeds = [float(x) for x in args.feeds.split(",")]
    print(f"{r.device} {args.backend} | audio {len(audio) / r.sr:.2f} s | feeds {feeds} ms | realtime {args.realtime} | "
          f"liveliness {args.liveliness}", flush=True)
    warm = audio[: r.sr]  # first calls are slow (MPS / cuDNN / TRT); not measured
    run_once(r, args.image, args.size, make_schedule(warm, r.sr, 400), False, "warm")
    gaps = [tuple(float(v) for v in g.split(":")) for g in args.gap]
    policies = args.policy.split(",")
    results, ref = [], None
    for fm in feeds:
        for pol in policies:
            sched = make_schedule(audio, r.sr, fm, gaps, args.jitter_ms, pol, args.fill_after_ms)
            for rep in range(args.repeats):
                frames, fed, m = run_once(r, args.image, args.size, sched, args.realtime, "feedtest")
                if ref is None:
                    ref = frames
                m = {"feed_ms": fm, "policy": pol, "repeat": rep, **m}
                m["diff_vs_ref"] = (float(np.abs(frames.astype(np.int16) - ref.astype(np.int16)).mean())
                                    if frames.shape == ref.shape else f"shape {frames.shape[:1]} vs {ref.shape[:1]}")
                results.append(m)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
                if args.save_videos and rep == 0 and len(frames):
                    tag = f"feed_{int(fm) if fm == int(fm) else fm}ms_{args.liveliness}"
                    tag += f"_gap_{pol}" if gaps or args.jitter_ms else ""
                    r.save_mp4(frames, fed[: len(frames) * HOP], out / f"{tag}.mp4")
    (out / "results.json").write_text(json.dumps({"args": vars(args), "device": r.device, "results": results}, indent=1))
    hdr = f"{'feed':>7} {'policy':>6} {'fill':>6} {'late':>5} {'ttfa':>6} {'lat_med':>7} {'lat_max':>7} {'stalls':>6} {'rtf':>6} {'feed_tot':>9} {'feed_max':>8} {'diff':>7}"
    print("\n" + hdr)
    for m in results:
        d = m["diff_vs_ref"]
        print(f"{m['feed_ms']:>5.0f}ms {m['policy']:>6} {m['fill_ms']:4.0f}ms {m['late_s']:5.2f} {m['ttfa_s']:6.2f} {m['lat_med_s']:7.2f} {m['lat_max_s']:7.2f} {m['stalls']:6d} "
              f"{m['wall_rtf']:6.2f} {m['feed_ms_tot']:7.0f}ms {m['feed_ms_max']:6.1f}ms "
              f"{(f'{d:7.3f}' if isinstance(d, float) else d)}")
    print(f"\nvideos and results.json in {out}", flush=True)
    os._exit(0)  # Ditto's threads can keep the interpreter alive after the last turn


if __name__ == "__main__":
    main()
