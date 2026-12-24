"""Ditto benchmark (same structure, metrics and JSON schema as leapTalkGit/bench/bench.py where they apply).

Modes measured per audio clip (after warmup):
  * nonstream       : stream_pipeline_offline semantics: whole-clip HuBERT, LMDM over the whole clip (default 50 DDIM
                      steps, overlap 10, as released), then render every frame
  * stream          : stream_pipeline_online semantics (default 10 steps, overlap 70 -> 1 chunk = 10 frames = 0.4 s),
                      chunks back to back as fast as possible -> RTF / FPS / per-chunk compute / stage breakdown
  * stream_threaded : Ditto's own 6-thread online StreamSDK fed as fast as possible (stages overlap) -> RTF / first frame
  * realtime        : stream path with audio arriving at 1x wall-clock speed (like a live TTS feed); each chunk is
                      encoded to fMP4 on a CPU thread while the next chunk computes -> TTFA, chunk latency, stalls
  * realtime_serial : same, compute then encode in one thread
  * realtime_threaded: Ditto's own threaded StreamSDK fed at 1x speed, frames grouped per chunk and encoded -> the
                      fastest real-time path (what a deployment would use)

Ditto's frames lag the audio: the first LMDM window only sets the reference motion (d0), and HuBERT looks 2 frames
ahead, so the first chunk with frames needs ~2 chunks of audio. TTFA includes that.

Usage (Mac):  python bench/bench.py --tag mac_s10_o70
              python bench/bench.py --tag mac_s5_o70 --steps 5 --repeats 1
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import devutil  # noqa: E402  (before torch)
import ditto_core  # noqa: E402
import numpy as np  # noqa: E402
from ditto_core import BENCH, HOP, STAGES, DittoRunner  # noqa: E402


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def read_list(p):
    p = Path(p)
    return [str((p.parent / l.strip()).resolve()) for l in p.read_text().splitlines() if l.strip()]


def run_stream(r: DittoRunner, image, audio, size=None, save=None):
    turn, prep = r.prepare(image, size)
    slices = r.split_slices(audio)
    stages, frames, auds = [], [], []
    for k, sl in enumerate(slices):
        f, a, d = r.stream_chunk(turn, sl, last=k == len(slices) - 1)
        d["frames"] = int(f.shape[0])
        stages.append(d)
        if save is not None and len(f):
            frames.append(f)
    if save is not None:
        r.save_mp4(np.concatenate(frames), audio, save)
    nfr = sum(d["frames"] for d in stages)
    return prep, stages, nfr, turn


def run_nonstream(r: DittoRunner, image, audio, size=None):
    n_f = math.ceil(len(audio) / r.sr * r.fps)
    turn, prep = r.prepare(image, size, online=False, n_frames=n_f)
    frames, d = r.generate_full(turn, audio)
    return prep, frames, d


def run_threaded(r: DittoRunner, image, audio, size=None, realtime=False, tmpdir: Path | None = None):
    """Ditto's own 6-thread online StreamSDK (ditto_core.ThreadedTurn): all stages run concurrently.

    realtime=False: audio fed as fast as possible -> throughput (RTF) and first-frame time.
    realtime=True : audio fed at 1x speed; frames grouped into chunks of slice_frames and encoded to fMP4 on a CPU
                    thread -> same TTFA / latency / stall metrics as run_realtime()."""
    import threading
    from ditto_core import ThreadedTurn
    turn = ThreadedTurn(r, image, size)
    slices = r.split_slices(audio)
    pool = cf.ThreadPoolExecutor(max_workers=1) if tmpdir is not None else None
    fed = []  # (samples received, time)

    def feeder():
        arrived = 0
        for k, sl in enumerate(slices):
            arrived += len(sl)
            if realtime:
                wait = t0 + arrived / r.sr - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            turn.feed(sl, last=k == len(slices) - 1)
            fed.append((arrived, time.perf_counter() - t0))

    def enc_job(f, a, k):
        e = r.encode_fmp4_chunk(f, a, tmpdir / f"t{k:04d}.mp4", fast=True)
        return time.perf_counter() - t0, e

    t0 = time.perf_counter()
    th = threading.Thread(target=feeder, daemon=True)
    th.start()
    futs, frames_ready, starts, counts, first_frame = [], [], [], [], None
    k = 0
    while True:
        f, a, times = turn.take(r.slice_frames)
        if f is None:
            break
        if first_frame is None:
            first_frame = times[0] - t0
        frames_ready.append(time.perf_counter() - t0)
        starts.append(turn.emitted - len(f))
        counts.append(len(f))
        if pool:
            futs.append(pool.submit(enc_job, f, a, k))
        k += 1
    th.join()
    turn.finish()
    wall = time.perf_counter() - t0
    out = {"prepare_s": turn.prepare_s, "wall_s": wall, "frames": int(sum(counts)), "first_frame_s": first_frame}
    if not pool:
        return out
    done = [x.result() for x in futs]
    pool.shutdown()
    ready = [x[0] for x in done]
    encode = [x[1] for x in done]
    play_start, stall_total, stalls = ready[0], 0.0, 0
    for i in range(1, len(ready)):
        due = play_start + starts[i] / r.fps + stall_total
        if ready[i] > due + 1e-3:
            stalls += 1
            stall_total += ready[i] - due
    lat = [ready[i] - min((starts[i] + counts[i]) * HOP, len(audio)) / r.sr for i in range(len(ready))]
    out.update({"chunks": len(slices), "chunks_with_frames": len(ready), "ttfa_s": ready[0], "ttfa_frames_s": frames_ready[0],
                "first_chunk_latency_s": lat[0], "chunk_latency_p50_s": pct(lat, 0.5), "chunk_latency_p95_s": pct(lat, 0.95),
                "chunk_latency_max_s": max(lat), "compute_p50_s": None, "encode_p50_s": pct(encode, 0.5),
                "stalls": stalls, "stall_total_s": stall_total})
    return out


def run_realtime(r: DittoRunner, image, audio, tmpdir: Path, pipelined: bool, size=None):
    """Audio slice k becomes available when its last sample has 'arrived' at 1x speed. Player starts at the first
    chunk with frames; a chunk is late (stall) if it is ready after the player needs its first frame.

    pipelined=False: compute then fMP4 encode serially in one thread.
    pipelined=True : fMP4 encode (x264 ultrafast) on a CPU worker while the next chunk computes.
    """
    turn, prep = r.prepare(image, size)
    slices = r.split_slices(audio)
    pool = cf.ThreadPoolExecutor(max_workers=1) if pipelined else None
    futs, compute, frames_ready, starts, counts = [], [], [], [], []
    arrived = 0

    def enc_job(f, a, k):
        e = r.encode_fmp4_chunk(f, a, tmpdir / f"c{k:04d}.mp4", fast=True)
        return time.perf_counter() - t0, e

    t0 = time.perf_counter()
    for k, sl in enumerate(slices):
        arrived += len(sl)
        avail = t0 + arrived / r.sr
        now = time.perf_counter()
        if now < avail:
            time.sleep(avail - now)
        f, a, st_ = r.stream_chunk(turn, sl, last=k == len(slices) - 1)
        compute.append(st_["total"])
        if not len(f):
            continue
        frames_ready.append(time.perf_counter() - t0)
        starts.append(turn.emitted - len(f))
        counts.append(len(f))
        if pipelined:
            futs.append(pool.submit(enc_job, f, a, k))
        else:
            e = r.encode_fmp4_chunk(f, a, tmpdir / f"c{k:04d}.mp4", fast=True)
            futs.append((time.perf_counter() - t0, e))
    done = [x.result() for x in futs] if pipelined else futs
    if pool:
        pool.shutdown()
    ready = [x[0] for x in done]
    encode = [x[1] for x in done]
    play_start = ready[0]
    stall_total, stalls = 0.0, 0
    for k in range(1, len(ready)):
        due = play_start + starts[k] / r.fps + stall_total
        if ready[k] > due + 1e-3:
            stalls += 1
            stall_total += ready[k] - due
    # latency: audio of the chunk's last frame has arrived -> chunk playable
    lat = [ready[k] - min((starts[k] + counts[k]) * HOP, len(audio)) / r.sr for k in range(len(ready))]
    return {
        "prepare_s": prep,
        "chunks": len(slices),
        "chunks_with_frames": len(ready),
        "ttfa_s": ready[0],
        "ttfa_frames_s": frames_ready[0],
        "first_chunk_latency_s": lat[0],
        "chunk_latency_p50_s": pct(lat, 0.5),
        "chunk_latency_p95_s": pct(lat, 0.95),
        "chunk_latency_max_s": max(lat),
        "compute_p50_s": pct(compute, 0.5),
        "encode_p50_s": pct(encode, 0.5),
        "stalls": stalls,
        "stall_total_s": stall_total,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--backend", default="pytorch", choices=list(ditto_core.BACKENDS))
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--steps", type=int, default=10, help="online LMDM DDIM steps (released online cfg: 10)")
    ap.add_argument("--overlap", type=int, default=70, help="online LMDM overlap; chunk = 80 - overlap frames")
    ap.add_argument("--ns_steps", type=int, default=50, help="non-stream DDIM steps (released offline cfg: 50)")
    ap.add_argument("--size", type=int, default=1920, help="max output side (Ditto max_size); 1920 = photo size")
    ap.add_argument("--liveliness", default="off", choices=["off", "c3", "c4", "c5"],
                    help="c3 = our blinks + head multipliers; c4 = calmer blinks per photo + head auto-gain; "
                         "c5 = c4 blinks + livelier head that keeps turns")
    ap.add_argument("--smo_k_d", type=int, default=3,
                    help="Ditto head-pose smoothing window in frames (released cfg 3, 1 = off); combines with --liveliness")
    ap.add_argument("--head_amount", type=float, default=1.0, help="liveliness head motion scale (1 = as tuned)")
    ap.add_argument("--eye_scale", type=float, default=0.5)
    ap.add_argument("--lip", type=float, default=1.0)
    ap.add_argument("--relax", type=float, default=0.0)
    ap.add_argument("--image", default=str(ditto_core.DEFAULT_IMAGE))
    ap.add_argument("--audios", default=str(BENCH / "audios.txt"))
    ap.add_argument("--warmup", default=str(BENCH / "warmup_audios.txt"))
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max_clips", type=int, default=0, help="0 = all clips in --audios")
    ap.add_argument("--save_videos", type=int, default=1)
    ap.add_argument("--skip_realtime", action="store_true")
    ap.add_argument("--skip_nonstream", action="store_true")
    ap.add_argument("--skip_threaded", action="store_true")
    args = ap.parse_args()

    out_dir = BENCH / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = BENCH / "outputs" / args.tag
    tmpdir = BENCH / "runtime" / "rt" / args.tag
    tmpdir.mkdir(parents=True, exist_ok=True)

    live = None
    if args.liveliness in ("c3", "c4", "c5"):
        live = {"eyes": True, "head": True, "scale": args.eye_scale, "lip": args.lip, "relax": args.relax,
                "preset": args.liveliness, "head_amount": args.head_amount}
    elif args.lip != 1.0 or args.relax:
        live = {"eyes": False, "head": False, "lip": args.lip, "relax": args.relax}
    idle_before = devutil.Monitor(devutil.pick_device(args.device)).snapshot()  # GPU memory before loading
    r = DittoRunner(backend=args.backend, device=args.device, steps=args.steps, overlap=args.overlap,
                    ns_steps=args.ns_steps, max_size=args.size, liveliness=live, smo_k_d=args.smo_k_d)
    dev = r.device
    mon = devutil.Monitor(dev)
    idle = idle_before
    print(f"[{args.tag}] loaded in {r.load_seconds:.1f}s on {devutil.device_name(dev)} | chunk {r.slice_frames} frames "
          f"= {r.slice_seconds:.2f}s", flush=True)

    audios = read_list(args.audios)
    if args.max_clips:
        audios = audios[: args.max_clips]
    wavs = {p: r.load_audio(p) for p in audios}
    warm = [r.load_audio(p)[: 4 * r.sr] for p in read_list(args.warmup)]
    threaded = not args.skip_threaded

    # ---------------- warmup: every path once
    t = time.perf_counter()
    warm_chunk_times = []
    for w in warm:
        _, stg, _, _ = run_stream(r, args.image, w, args.size)
        warm_chunk_times += [x["total"] for x in stg]
        if not args.skip_nonstream:
            run_nonstream(r, args.image, w[: 2 * r.sr], args.size)
        if threaded:
            run_threaded(r, args.image, w[: 2 * r.sr], args.size)
    tw = tmpdir / "warm"
    tw.mkdir(exist_ok=True)
    tr, _ = r.prepare(args.image, args.size)
    for sl in r.split_slices(warm[0])[:3]:
        f, a, _ = r.stream_chunk(tr, sl)
        if len(f):
            r.encode_fmp4_chunk(f, a, tw / "w.mp4")
    warmup_s = time.perf_counter() - t
    print(f"[{args.tag}] warmup {warmup_s:.1f}s, first/last warm chunk {warm_chunk_times[0]:.3f}/{warm_chunk_times[-1]:.3f}s",
          flush=True)
    devutil.reset_peak(dev)

    rows = []
    mon.start()
    for i, p in enumerate(audios):
        a = wavs[p]
        dur = len(a) / r.sr
        row = {"audio": Path(p).name, "path": os.path.relpath(p, BENCH), "duration_s": dur}

        if not args.skip_nonstream:
            ns = []
            for _ in range(args.repeats):
                prep, frames, d = run_nonstream(r, args.image, a, args.size)
                ns.append(d)
            tot = [d["total"] for d in ns]
            row["nonstream"] = {
                "total_s": st.median(tot), "rtf": st.median(tot) / dur, "fps": frames.shape[0] / st.median(tot),
                "frames": int(frames.shape[0]), "prepare_s": prep,
                "stages_s": {k: st.median(d[k] for d in ns) for k in STAGES},
            }
            if args.save_videos:
                r.save_mp4(frames, a, vid_dir / f"nonstream_{i:02d}.mp4")

        per = []
        for rep in range(args.repeats):
            save = vid_dir / f"stream_{i:02d}.mp4" if (args.save_videos and rep == 0) else None
            prep, stg, nfr, _ = run_stream(r, args.image, a, args.size, save)
            per.append((prep, stg, nfr))
        all_tot = [x["total"] for _, stg, _ in per for x in stg]
        gen = st.median(sum(x["total"] for x in stg) for _, stg, _ in per)
        nfr = per[0][2]

        def first_frames(stg):  # compute until the first chunk that returns frames
            s = 0.0
            for x in stg:
                s += x["total"]
                if x["frames"]:
                    return s
            return s

        row["stream"] = {
            "gen_s": gen, "rtf": gen / dur, "fps": nfr / gen, "frames": nfr, "chunks": len(per[0][1]),
            "prepare_s": st.median(p for p, _, _ in per),
            "first_chunk_s": st.median(stg[0]["total"] for _, stg, _ in per),
            "first_frames_compute_s": st.median(first_frames(stg) for _, stg, _ in per),
            "chunk_p50_s": pct(all_tot, 0.5), "chunk_p95_s": pct(all_tot, 0.95), "chunk_max_s": max(all_tot),
            "stages_p50_s": {k: pct([x[k] for _, stg, _ in per for x in stg if x["frames"]], 0.5) for k in STAGES},
            "stages_total_s": {k: st.median(sum(x[k] for x in stg) for _, stg, _ in per) for k in STAGES},
        }
        if threaded:
            th = [run_threaded(r, args.image, a, args.size) for _ in range(args.repeats)]
            w = st.median(x["wall_s"] for x in th)
            row["stream_threaded"] = {"wall_s": w, "rtf": w / dur, "fps": th[0]["frames"] / w,
                                      "frames": th[0]["frames"], "first_frame_s": st.median(x["first_frame_s"] for x in th)}

        if not args.skip_realtime:
            row["realtime"] = run_realtime(r, args.image, a, tmpdir, pipelined=True, size=args.size)
            row["realtime_serial"] = run_realtime(r, args.image, a, tmpdir, pipelined=False, size=args.size)
            if threaded:
                row["realtime_threaded"] = run_threaded(r, args.image, a, args.size, realtime=True, tmpdir=tmpdir)
        rows.append(row)
        rt, ns_ = row.get("realtime", {}), row.get("nonstream", {})
        print(f"[{args.tag}] {i+1}/{len(audios)} {row['audio']} {dur:.1f}s | nonstream RTF {ns_.get('rtf', float('nan')):.3f} | "
              f"stream RTF {row['stream']['rtf']:.3f} chunk p50 {row['stream']['chunk_p50_s']*1000:.0f}ms | "
              f"threaded RTF {row.get('stream_threaded', {}).get('rtf', float('nan')):.3f} | "
              f"RT TTFA {rt.get('ttfa_s', float('nan')):.3f}s stalls {rt.get('stalls', '-')} | "
              f"RT threaded TTFA {row.get('realtime_threaded', {}).get('ttfa_s', float('nan')):.3f}s "
              f"stalls {row.get('realtime_threaded', {}).get('stalls', '-')}", flush=True)
    mon_res = mon.stop()

    total_dur = sum(x["duration_s"] for x in rows)

    def agg(mode, key):
        return sum(x[mode][key] for x in rows)

    summary = {
        "audio_total_s": total_dur,
        "stream": {
            "rtf": agg("stream", "gen_s") / total_dur,
            "fps": agg("stream", "frames") / agg("stream", "gen_s"),
            "first_chunk_p50_s": st.median(x["stream"]["first_chunk_s"] for x in rows),
            "first_frames_compute_p50_s": st.median(x["stream"]["first_frames_compute_s"] for x in rows),
            "chunk_p50_s": st.median(x["stream"]["chunk_p50_s"] for x in rows),
            "chunk_p95_s": max(x["stream"]["chunk_p95_s"] for x in rows),
            "prepare_p50_s": st.median(x["stream"]["prepare_s"] for x in rows),
            "stages_p50_s": {k: st.median(x["stream"]["stages_p50_s"][k] for x in rows) for k in STAGES},
            "stages_share": {k: sum(x["stream"]["stages_total_s"][k] for x in rows) / agg("stream", "gen_s") for k in STAGES},
        },
    }
    if not args.skip_nonstream:
        summary["nonstream"] = {
            "rtf": agg("nonstream", "total_s") / total_dur,
            "fps": agg("nonstream", "frames") / agg("nonstream", "total_s"),
            "latency_mean_s": agg("nonstream", "total_s") / len(rows),
            "stages_share": {k: sum(x["nonstream"]["stages_s"][k] for x in rows) / agg("nonstream", "total_s") for k in STAGES},
        }
    if threaded:
        summary["stream_threaded"] = {"rtf": agg("stream_threaded", "wall_s") / total_dur,
                                      "fps": agg("stream_threaded", "frames") / agg("stream_threaded", "wall_s"),
                                      "first_frame_p50_s": st.median(x["stream_threaded"]["first_frame_s"] for x in rows)}
    for key in ([] if args.skip_realtime else ["realtime", "realtime_serial"] + (["realtime_threaded"] if threaded else [])):
        R = [x[key] for x in rows]
        summary[key] = {
            "ttfa_p50_s": st.median(x["ttfa_s"] for x in R),
            "ttfa_max_s": max(x["ttfa_s"] for x in R),
            "ttfa_frames_p50_s": st.median(x["ttfa_frames_s"] for x in R),
            "first_chunk_latency_p50_s": st.median(x["first_chunk_latency_s"] for x in R),
            "chunk_latency_p50_s": st.median(x["chunk_latency_p50_s"] for x in R),
            "chunk_latency_p95_s": max(x["chunk_latency_p95_s"] for x in R),
            "encode_p50_s": st.median(x["encode_p50_s"] for x in R),
            "stalls": sum(x["stalls"] for x in R),
            "stall_total_s": sum(x["stall_total_s"] for x in R),
        }

    mem = devutil.torch_mem_gb(dev)
    result = {
        "tag": args.tag,
        "config": {**r.config(), "resolution": "photo" if args.size >= 1920 else f"max {args.size}",
                   "image": os.path.relpath(args.image, BENCH), "repeats": args.repeats,
                   "dtype": "fp16 autocast" if dev.startswith("cuda") else "fp32"},
        "env": {**devutil.env_info(dev), "idle_before": idle},
        "load_s": r.load_seconds,
        "warmup_s": warmup_s,
        "warmup_chunk_times_s": warm_chunk_times,
        # cuda: whole-GPU memory from NVML minus what was used before loading (covers TensorRT, not only torch)
        "peak_mem_reserved_gb": (mon_res["gpu_mem_gb_max"] - idle.get("gpu_mem_gb", 0)) if "gpu_mem_gb_max" in mon_res
        else mem.get("peak_reserved_gb") or mon_res.get("mps_driver_gb_max") or float("nan"),
        "mem": {**mem, **mon_res},
        "cpu_loadavg_1m_end": os.getloadavg()[0],
        "summary": summary,
        "rows": rows,
    }
    (out_dir / f"{args.tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
