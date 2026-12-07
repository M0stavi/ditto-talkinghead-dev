"""Markdown tables from bench/results/*.json (pasted into BENCHMARK.md).   python bench/make_report.py [tag]"""
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
STAGES = ["hubert", "lmdm", "stitch", "warp", "decode", "putback"]


def label(r):
    c = r["config"]
    live = "" if not c.get("liveliness") else " + c3" if c["liveliness"].get("eyes") else " + lip"
    return (f"{c['backend']}/{c['device']} · {c['steps']} steps · chunk {c['chunk_frames']}f "
            f"({c['chunk_seconds']:.2f}s) · {c.get('resolution', 'photo')}{live}")


def ms(x):
    return "–" if x is None or x != x else f"{x * 1000:.0f} ms"


def f3(x):
    return "–" if x is None or x != x else f"{x:.3f}"


def main():
    rs = sorted((json.loads(f.read_text()) for f in RES.glob("*.json")), key=lambda r: r["tag"])
    if not rs:
        sys.exit("no results")
    out = ["| Tag | Config | Device | Stream RTF | Stream FPS | Threaded RTF | Non-stream RTF | Peak mem | Load | Warmup |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rs:
        s = r["summary"]
        out.append(f"| {r['tag']} | {label(r)} | {r['env']['gpu']} | {f3(s['stream']['rtf'])} | {s['stream']['fps']:.1f} | "
                   f"{f3(s.get('stream_threaded', {}).get('rtf'))} | {f3(s.get('nonstream', {}).get('rtf'))} | "
                   f"{r['peak_mem_reserved_gb']:.1f} GB | {r['load_s']:.0f} s | {r['warmup_s']:.0f} s |")
    out += ["", "Real-time feed (audio at 1x). Threaded = Ditto's own pipeline; stepwise = DittoRunner stage by stage.", "",
            "| Tag | Engine | TTFA frames | TTFA A/V | Chunk latency p50 / p95 | Stalls (total wait) | fMP4 encode |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for r in rs:
        for key, name in (("realtime_threaded", "threaded"), ("realtime", "stepwise, pipelined encode"),
                          ("realtime_serial", "stepwise, serial encode")):
            rt = r["summary"].get(key)
            if rt:
                out.append(f"| {r['tag']} | {name} | {rt['ttfa_frames_p50_s']:.2f} s | {rt['ttfa_p50_s']:.2f} s | "
                           f"{ms(rt['chunk_latency_p50_s'])} / {ms(rt['chunk_latency_p95_s'])} | {rt['stalls']} ({rt['stall_total_s']:.1f} s) | "
                           f"{ms(rt['encode_p50_s'])} |")
    out += ["", "Stream compute per chunk with frames (median) and share of total stream time:", "",
            "| Tag | " + " | ".join(STAGES) + " | Chunk total |", "|---|" + "---:|" * (len(STAGES) + 1)]
    for r in rs:
        s = r["summary"]["stream"]
        sh = s.get("stages_share", {})
        out.append(f"| {r['tag']} | " + " | ".join(f"{ms(s['stages_p50_s'][k])} ({sh.get(k, 0)*100:.0f}%)" for k in STAGES)
                   + f" | {ms(s['chunk_p50_s'])} |")
    tag = sys.argv[1] if len(sys.argv) > 1 else None
    best = next((r for r in rs if r["tag"] == tag), None) or min(rs, key=lambda r: r["summary"]["stream"]["rtf"])
    out += ["", f"Per clip, {best['tag']} ({label(best)}):", "",
            "| # | Audio | Length | Stream RTF | 1st frames (compute) | Chunk p95 | TTFA frames (RT) | Stalls (RT) | Non-stream RTF |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i, x in enumerate(best["rows"], 1):
        rt, ns = x.get("realtime", {}), x.get("nonstream", {})
        out.append(f"| {i} | {x['audio']} | {x['duration_s']:.1f} s | {f3(x['stream']['rtf'])} | "
                   f"{ms(x['stream']['first_frames_compute_s'])} | {ms(x['stream']['chunk_p95_s'])} | "
                   f"{f3(rt.get('ttfa_frames_s'))} s | {rt.get('stalls', '–')} | {f3(ns.get('rtf'))} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
