#!/usr/bin/env python3
"""Draws the README figures as SVG (no dependencies). The benchmark chart reads its
numbers from a result file in bench/results/, so it can be regenerated:
    python3 docs/make_figures.py bench/results/<file>.json
"""
import json, pathlib, sys
from xml.sax.saxutils import escape

HERE = pathlib.Path(__file__).resolve().parent
INK, INK2, GRID, SURF = "#191919", "#666666", "#e3e3e3", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"  # GGUFC, llama.cpp
FONT = "font-family='-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif'"


def text(x, y, s, size=13, fill=INK, anchor="start", weight="normal"):
    return f"<text x='{x}' y='{y}' font-size='{size}' fill='{fill}' text-anchor='{anchor}' font-weight='{weight}' {FONT}>{escape(s)}</text>"


def box(x, y, w, h, title, lines, accent=False, fill="#f6f8fb"):
    stroke = BLUE if accent else "#c9d1dc"
    out = [f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='10' fill='{fill}' stroke='{stroke}' stroke-width='{2 if accent else 1.5}'/>",
           text(x + w / 2, y + 24, title, 14, INK, "middle", "600")]
    for i, l in enumerate(lines):
        out.append(text(x + w / 2, y + 46 + i * 18, l, 12, INK2, "middle"))
    return out


def arrow(x1, y1, x2, y2, label=""):
    out = [f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{INK2}' stroke-width='2' marker-end='url(#a)'/>"]
    if label:
        out.append(text((x1 + x2) / 2, (y1 + y2) / 2 - 7, label, 11, INK2, "middle"))
    return out


def svg(w, h, body, title):
    defs = (f"<defs><marker id='a' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{INK2}'/></marker></defs>")
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' role='img' aria-label='{escape(title)}'>"
            f"<title>{escape(title)}</title>{defs}<rect width='{w}' height='{h}' rx='12' fill='{SURF}'/>" + "".join(body) + "</svg>\n")


def pipeline():
    b = []
    b += box(20, 40, 180, 80, "model.gguf", ["weights, metadata,", "tokenizer, chat template"])
    b += box(20, 170, 180, 80, "targets/<cpu>.toml", ["ISA, cores, batch,", "hosted or image"])
    b += box(250, 45, 260, 190, "ggufc convert", ["architecture template", "shape and constant passes", "kernel choice per op and type",
                                                  "memory plan: one static block", "core split of every matmul",
                                                  "tokenizer tables, weight layout", "C99 emitter (prints only)"], accent=True)
    b += box(560, 75, 170, 140, "out/<model>/", ["model.c  model.h", "kernels_*.c", "tokenizer.c", "weights.bin  weights.S"])
    b += box(785, 15, 195, 78, "hosted library", ["link into any program", "make"])
    b += box(785, 106, 195, 78, "freestanding library", ["no libc, no libm, no malloc", "make FREESTANDING=1"])
    b += box(785, 197, 195, 78, "arm64 kernel Image", ["boots instead of Linux", "ggufc image"], accent=True)
    b += arrow(200, 80, 248, 110) + arrow(200, 210, 248, 180)
    b += arrow(510, 145, 558, 145)
    b += arrow(730, 120, 783, 54) + arrow(730, 145, 783, 145) + arrow(730, 170, 783, 236)
    b.append(text(500, 300, "Every decision is made at compile time. The output has fixed shapes, fixed buffers and the exact RAM printed by the compiler.", 12, INK2, "middle"))
    return svg(1000, 320, b, "GGUFC pipeline: a GGUF file and a target profile compile to a C99 project, which builds a hosted library, a freestanding library or a bootable arm64 kernel image")


def bootpath():
    b = [text(20, 30, "Power on to the first answer: what runs in between", 15, INK, "start", "600")]
    lanes = [("Usual stack", ["firmware", "U-Boot", "Linux kernel", "init + userspace", "llama.cpp loads", "model ready"], "#f6f8fb", "#c9d1dc"),
             ("GGUFC image", ["firmware", "U-Boot", "model.img: MMU on, cores up", "model ready"], "#eef5fd", BLUE)]
    for li, (name, steps, fill, stroke) in enumerate(lanes):
        y = 60 + li * 90
        b.append(text(20, y + 32, name, 13, INK, "start", "600"))
        x = 120
        for s in steps:
            w = 7 * len(s) + 24
            b.append(f"<rect x='{x}' y='{y + 10}' width='{w}' height='38' rx='8' fill='{fill}' stroke='{stroke}' stroke-width='1.5'/>")
            b.append(text(x + w / 2, y + 34, s, 12, INK, "middle"))
            if s != steps[-1]:
                b += arrow(x + w + 2, y + 29, x + w + 22, y + 29)
            x += w + 24
    b.append(text(20, 250, "The image holds the model, its kernels, a console driver and page tables: no OS, no libc, no allocator, no file parsing.", 12, INK2))
    return svg(1000, 270, b, "Boot path comparison: Linux plus llama.cpp against the GGUFC kernel image booted directly by U-Boot")


def bench(path):
    d = json.load(open(path))
    m, g = d["median"]["llama.cpp"], d["median"]["ggufc"]
    panels = [
        ("Decode, tokens/s", "higher is better", m["decode_tok_s"], g["decode_tok_s"], "{:.0f}"),
        ("Prefill, tokens/s", "higher is better", m["prefill_tok_s"], g["prefill_tok_s"], "{:.0f}"),
        ("Time to first token, ms", "lower is better", m["ttft_ms"], g["ttft_ms"], "{:.0f} ms"),
        ("Peak RAM (RSS), MB", "lower is better", m["peak_rss_bytes"] / 1e6, g["peak_rss_bytes"] / 1e6, "{:.0f} MB"),
        ("Program code, KB", "lower is better", m["code_text_bytes"] / 1e3, g["code_text_bytes"] / 1e3, "{:,.0f} KB"),
    ]
    W, PW, PH = 1000, 300, 120
    b = [text(20, 32, f"SmolLM2-135M {d['quant'].upper()}, {d['threads']} threads, ctx {d['ctx']}: GGUFC against llama.cpp", 15, INK, "start", "600"),
         text(20, 52, f"{d['machine']['chip']} (development host, not a target board). Median of 3 runs, same prompt ({d['n_prompt']} tokens) and {d['n_gen']} generated tokens.", 12, INK2)]
    for i, (title, better, lv, gv, fmt) in enumerate(panels):
        px, py = 20 + (i % 3) * (PW + 25), 80 + (i // 3) * (PH + 30)
        b.append(text(px, py + 14, title, 13, INK, "start", "600"))
        b.append(text(px + PW, py + 14, better, 11, INK2, "end"))
        mx = max(lv, gv)
        for j, (name, v, c) in enumerate([("llama.cpp", lv, ORANGE), ("GGUFC", gv, BLUE)]):
            y = py + 30 + j * 38
            bw = max(3, (PW - 150) * v / mx)
            b.append(text(px, y + 19, name, 12, INK2))
            b.append(f"<rect x='{px + 70}' y='{y + 4}' width='{bw:.1f}' height='22' rx='4' fill='{c}'/>")
            b.append(text(px + 70 + bw + 6, y + 20, fmt.format(v), 12, INK))
        b.append(f"<line x1='{px + 70}' y1='{py + 28}' x2='{px + 70}' y2='{py + 102}' stroke='{GRID}' stroke-width='1'/>")
    lx, ly = 20 + 2 * (PW + 25), 80 + PH + 30
    b.append(text(lx, ly + 14, "Legend", 13, INK, "start", "600"))
    for j, (name, c) in enumerate([("GGUFC (compiled C)", BLUE), ("llama.cpp " + d["llama_cpp"]["tag"], ORANGE)]):
        b.append(f"<rect x='{lx}' y='{ly + 30 + j * 26}' width='16' height='16' rx='3' fill='{c}'/>")
        b.append(text(lx + 24, ly + 43 + j * 26, name, 12, INK))
    b.append(text(lx, ly + 100, "Source: bench/results/" + pathlib.Path(path).name[:16] + "…", 11, INK2))
    return svg(W, 80 + 2 * (PH + 30) + 10, b, f"Benchmark: GGUFC against llama.cpp, SmolLM2-135M {d['quant']}, {d['threads']} threads")


if __name__ == "__main__":
    (HERE / "pipeline.svg").write_text(pipeline())
    (HERE / "boot-path.svg").write_text(bootpath())
    if len(sys.argv) > 1:
        (HERE / "bench-smollm2-q4_k_m-t4.svg").write_text(bench(sys.argv[1]))
