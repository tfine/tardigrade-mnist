#!/usr/bin/env python3
"""Zero-dependency SVG generator for tardigrade-mnist v2.0 latency, size, and small-landscape Pareto charts."""
from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def star_points(cx: float, cy: float, r_out: float, r_in: float) -> str:
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        pts.append(f"{cx + r * math.cos(ang):.1f},{cy + r * math.sin(ang):.1f}")
    return " ".join(pts)


def make_latency_svg() -> Path:
    W, H = 1280, 720
    ML, MR, MT, MB = 104, 48, 42, 108
    PW, PH = W - ML - MR, H - MT - MB
    XMIN, XMAX = 85.0, 3900.0
    YMIN, YMAX = 99.61, 99.878

    sx = lambda x: ML + PW * (math.log10(x) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN))
    sy = lambda y: MT + PH * (1.0 - (y - YMIN) / (YMAX - YMIN))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif; }</style>',
        '  <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#ea580c"/></marker>',
        '  <marker id="arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0f8a5f"/></marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect x="{ML}" y="{sy(YMAX):.1f}" width="{PW}" height="{sy(99.85)-sy(YMAX):.1f}" fill="#f1f5f9"/>',
        f'<line x1="{ML}" y1="{sy(99.85):.1f}" x2="{ML+PW}" y2="{sy(99.85):.1f}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,5"/>',
        f'<text x="{ML+14}" y="{sy(99.85)-9:.1f}" font-size="14" font-weight="700" fill="#475569">MNIST label-noise ceiling (~15 mislabeled test digits)</text>',
    ]

    for xv, lbl in [(100, "100 µs"), (150, "150 µs"), (200, "200 µs"), (300, "300 µs"), (500, "500 µs"), (1000, "1 ms"), (2000, "2 ms"), (3000, "3 ms")]:
        px = sx(xv)
        lines.append(f'<line x1="{px:.1f}" y1="{MT}" x2="{px:.1f}" y2="{MT+PH}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{MT+PH+26}" font-size="14" font-weight="600" fill="#334155" text-anchor="middle">{lbl}</text>')

    for yv in [99.63, 99.68, 99.72, 99.76, 99.80, 99.84]:
        py = sy(yv)
        lines.append(f'<line x1="{ML}" y1="{py:.1f}" x2="{ML+PW}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ML-14}" y="{py+5:.1f}" font-size="14" font-weight="600" fill="#334155" text-anchor="end">{yv:.2f}%</text>')

    lines += [
        f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<line x1="{ML}" y1="{MT+PH}" x2="{ML+PW}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<text x="{ML+PW/2:.1f}" y="{MT+PH+60}" font-size="16" font-weight="700" fill="#1e293b" text-anchor="middle">Single-Core Apple M2 Latency per Glyph (log scale, B=1, Pure C99 for Tardigrade v2.0)</text>',
        f'<text x="34" y="{MT+PH/2:.1f}" font-size="16" font-weight="700" fill="#1e293b" text-anchor="middle" transform="rotate(-90 34 {MT+PH/2:.1f})">MNIST Test Accuracy (%)</text>',
    ]

    sota = [(914.4, 99.68), (1122.7, 99.79), (2661.7, 99.83)]
    zebra = [(330.1, 99.69), (526.0, 99.82)]
    tardi_pure = (123.2, 99.63)
    tardi_s1 = (115.7, 99.68)
    tardi_cas = (135.3, 99.71)  # mean B=1 latency (117.7 us median)

    lines.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y in sota)}" fill="none" stroke="#c8372d" stroke-width="3" stroke-dasharray="10,7"/>')
    for x, y in sota:
        lines.append(f'<rect x="{sx(x)-6.5:.1f}" y="{sy(y)-6.5:.1f}" width="13" height="13" fill="#c8372d" stroke="#ffffff" stroke-width="1.6" rx="1.5"/>')

    lines.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y in zebra)}" fill="none" stroke="#0f8a5f" stroke-width="3.4"/>')
    lines.append(f'<circle cx="{sx(330.1):.1f}" cy="{sy(99.69):.1f}" r="8" fill="#0f8a5f" stroke="#ffffff" stroke-width="1.8"/>')
    lines.append(f'<circle cx="{sx(526.0):.1f}" cy="{sy(99.82):.1f}" r="18" fill="#6ee7b7" opacity="0.45"/>')
    lines.append(f'<polygon points="{star_points(sx(526.0), sy(99.82), 14, 6)}" fill="#0f8a5f" stroke="#ffffff" stroke-width="1.6"/>')

    # Tardigrade family line: Pure -> S1 -> Cascade-23K
    lines.append(f'<polyline points="{sx(tardi_pure[0]):.1f},{sy(tardi_pure[1]):.1f} {sx(tardi_s1[0]):.1f},{sy(tardi_s1[1]):.1f} {sx(tardi_cas[0]):.1f},{sy(tardi_cas[1]):.1f}" fill="none" stroke="#ea580c" stroke-width="2.8"/>')

    # Pure diamond
    px_p, py_p = sx(tardi_pure[0]), sy(tardi_pure[1])
    lines.append(f'<polygon points="{px_p:.1f},{py_p-10:.1f} {px_p+10:.1f},{py_p:.1f} {px_p:.1f},{py_p+10:.1f} {px_p-10:.1f},{py_p:.1f}" fill="#2563eb" stroke="#ffffff" stroke-width="1.8"/>')

    # S1 circle
    sx1, sy1 = sx(tardi_s1[0]), sy(tardi_s1[1])
    lines.append(f'<circle cx="{sx1:.1f}" cy="{sy1:.1f}" r="8.5" fill="#ea580c" stroke="#ffffff" stroke-width="1.8"/>')

    # Cascade-23K star
    cx_c, cy_c = sx(tardi_cas[0]), sy(tardi_cas[1])
    lines += [
        f'<circle cx="{cx_c:.1f}" cy="{cy_c:.1f}" r="22" fill="#fdba74" opacity="0.45"/>',
        f'<polygon points="{star_points(cx_c, cy_c, 16, 6.8)}" fill="#ea580c" stroke="#ffffff" stroke-width="2"/>',
    ]

    # Speedup arrow S1 vs Efficient-CapsNet
    ax1, ax2, ay = sx1, sx(914.4), sy(99.654)
    lines += [
        f'<line x1="{sx1:.1f}" y1="{sy1+10:.1f}" x2="{sx1:.1f}" y2="{ay:.1f}" stroke="#ea580c" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.55"/>',
        f'<line x1="{sx(914.4):.1f}" y1="{sy(99.68)+8:.1f}" x2="{sx(914.4):.1f}" y2="{ay:.1f}" stroke="#ea580c" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.55"/>',
        f'<line x1="{ax1+4:.1f}" y1="{ay:.1f}" x2="{ax2-4:.1f}" y2="{ay:.1f}" stroke="#ea580c" stroke-width="2.4" marker-start="url(#arr-orange)" marker-end="url(#arr-orange)"/>',
        f'<rect x="{(ax1+ax2)/2-116:.1f}" y="{ay-14:.1f}" width="232" height="26" rx="6" fill="#fff7ed" stroke="#fdba74" stroke-width="1.2"/>',
        f'<text x="{(ax1+ax2)/2:.1f}" y="{ay+4:.1f}" font-size="13.5" font-weight="800" fill="#c2410c" text-anchor="middle">7.9× faster · 88× smaller</text>',
    ]

    # Speedup arrow Cascade-23K vs Zebra-v3
    bx1, bx2, by = cx_c + 18, sx(330.1) - 12, sy(99.71)
    lines += [
        f'<line x1="{bx1:.1f}" y1="{by:.1f}" x2="{bx2:.1f}" y2="{by:.1f}" stroke="#0f8a5f" stroke-width="1.8" stroke-dasharray="4,3" marker-start="url(#arr-green)" marker-end="url(#arr-green)"/>',
        f'<text x="{(bx1+bx2)/2:.1f}" y="{by-8:.1f}" font-size="12.5" font-weight="700" fill="#0f8a5f" text-anchor="middle">2.4× faster · 2.5× smaller</text>',
    ]

    # Labels
    lines += [
        f'<line x1="{cx_c:.1f}" y1="{cy_c-20:.1f}" x2="{cx_c+24:.1f}" y2="{sy(99.756):.1f}" stroke="#ea580c" stroke-width="1.4" opacity="0.75"/>',
        f'<text x="{cx_c+30:.1f}" y="{sy(99.792):.1f}" font-size="15.2" font-weight="800" fill="#c2410c">Tardigrade Cascade-23K (Pure C99)</text>',
        f'<text x="{cx_c+30:.1f}" y="{sy(99.775):.1f}" font-size="13.8" font-weight="700" fill="#c2410c">99.71% (29 err) · 118 µs med / 135 µs mean</text>',
        f'<text x="{cx_c+30:.1f}" y="{sy(99.759):.1f}" font-size="12.8" font-weight="600" fill="#9a3412">23.1 KB weights (+ 52.1 KB C99 engine)</text>',
        f'<text x="{sx1+14:.1f}" y="{sy1-4:.1f}" font-size="13.2" font-weight="800" fill="#c2410c">Tardigrade-S1: 99.68% · 116 µs · 7.4 KB</text>',
        f'<text x="{px_p+14:.1f}" y="{py_p+5:.1f}" font-size="13" font-weight="800" fill="#1d4ed8">Tardigrade-Pure (0 B frontend): 99.63% · 123 µs · 7.0 KB</text>',
        f'<text x="{sx(330.1)+14:.1f}" y="{sy(99.69)+4:.1f}" font-size="14" font-weight="800" fill="#0f8a5f">Zebra-v3</text>',
        f'<text x="{sx(330.1)+14:.1f}" y="{sy(99.69)+21:.1f}" font-size="13" font-weight="600" fill="#0f8a5f">99.69% · 330 µs · 58 KB</text>',
        f'<text x="{sx(526.0)-26:.1f}" y="{sy(99.82)-4:.1f}" font-size="14.5" font-weight="800" fill="#0f8a5f" text-anchor="end">Zebra-v5 (8-view)</text>',
        f'<text x="{sx(526.0)-26:.1f}" y="{sy(99.82)+15:.1f}" font-size="13" font-weight="600" fill="#0f8a5f" text-anchor="end">99.82% · 526 µs · 3.05 MB</text>',
        f'<text x="{sx(914.4):.1f}" y="{sy(99.68)-28:.1f}" font-size="13.5" font-weight="800" fill="#b91c1c" text-anchor="middle">Efficient-CapsNet</text>',
        f'<text x="{sx(914.4):.1f}" y="{sy(99.68)-11:.1f}" font-size="12.5" font-weight="600" fill="#b91c1c" text-anchor="middle">99.68% · 914 µs · 647 KB</text>',
        f'<text x="{sx(1122.7)+14:.1f}" y="{sy(99.79)+12:.1f}" font-size="13.5" font-weight="800" fill="#b91c1c">An et al. (M5)</text>',
        f'<text x="{sx(1122.7)+14:.1f}" y="{sy(99.79)+30:.1f}" font-size="12.5" font-weight="600" fill="#b91c1c">99.79%* · 1.12 ms · 2.24 MB</text>',
        f'<text x="{sx(2661.7):.1f}" y="{sy(99.83)+26:.1f}" font-size="13.5" font-weight="800" fill="#b91c1c" text-anchor="middle">Byerly HVC</text>',
        f'<text x="{sx(2661.7):.1f}" y="{sy(99.83)+44:.1f}" font-size="12.5" font-weight="600" fill="#b91c1c" text-anchor="middle">99.83%* · 2.66 ms · 3.35 MB</text>',
    ]

    lx, ly, lw, lh = ML + PW - 395, MT + PH - 114, 380, 100
    lines += [
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>',
        f'<polygon points="{star_points(lx+24, ly+24, 9, 4)}" fill="#ea580c"/>',
        f'<text x="{lx+44}" y="{ly+29}" font-size="13.0" font-weight="700" fill="#1e293b">Tardigrade-MNIST v2.0 (Pure C99+NEON)</text>',
        f'<line x1="{lx+12}" y1="{ly+51}" x2="{lx+36}" y2="{ly+51}" stroke="#0f8a5f" stroke-width="3.2"/>',
        f'<text x="{lx+44}" y="{ly+56}" font-size="13.0" font-weight="600" fill="#1e293b">Zebra-MNIST (FP32, M2 replay)</text>',
        f'<line x1="{lx+12}" y1="{ly+78}" x2="{lx+36}" y2="{ly+78}" stroke="#c8372d" stroke-width="2.8" stroke-dasharray="7,5"/>',
        f'<text x="{lx+44}" y="{ly+83}" font-size="13.0" font-weight="600" fill="#1e293b">Published baselines (M2 timing)</text>',
        f'<text x="{ML}" y="{H-14}" font-size="11.5" fill="#64748b">All latencies measured on the same Apple M2 (1 CPU core, B=1). Decimal units (1 KB = 1,000 B). Standalone C99 engine is 52.1 KB (26.7 KB .text, 0 B __DATA). *Published accuracy.</text>',
        '</svg>',
    ]
    out = OUT_DIR / "tardigrade_mnist_latency.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def make_size_svg() -> Path:
    W, H = 1280, 720
    ML, MR, MT, MB = 104, 48, 42, 108
    PW, PH = W - ML - MR, H - MT - MB
    XMIN, XMAX = 3.5, 9500.0
    YMIN, YMAX = 99.38, 99.875

    sx = lambda kb: ML + PW * (math.log10(kb) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN))
    sy = lambda y: MT + PH * (1.0 - (y - YMIN) / (YMAX - YMIN))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif; }</style>',
        '  <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#ea580c"/></marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect x="{ML}" y="{sy(YMAX):.1f}" width="{PW}" height="{sy(99.85)-sy(YMAX):.1f}" fill="#f1f5f9"/>',
        f'<line x1="{ML}" y1="{sy(99.85):.1f}" x2="{ML+PW}" y2="{sy(99.85):.1f}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,5"/>',
        f'<text x="{ML+14}" y="{sy(99.85)-9:.1f}" font-size="14" font-weight="700" fill="#475569">MNIST label-noise ceiling (~15 mislabeled test digits)</text>',
    ]

    for xv, lbl in [(4, "4 KB"), (8, "8 KB"), (16, "16 KB"), (64, "64 KB"), (256, "256 KB"), (1000, "1 MB"), (4000, "4 MB")]:
        px = sx(xv)
        lines.append(f'<line x1="{px:.1f}" y1="{MT}" x2="{px:.1f}" y2="{MT+PH}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{MT+PH+26}" font-size="14" font-weight="600" fill="#334155" text-anchor="middle">{lbl}</text>')

    for yv in [99.40, 99.50, 99.60, 99.68, 99.76, 99.84]:
        py = sy(yv)
        lines.append(f'<line x1="{ML}" y1="{py:.1f}" x2="{ML+PW}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ML-14}" y="{py+5:.1f}" font-size="14" font-weight="600" fill="#334155" text-anchor="end">{yv:.2f}%</text>')

    lines += [
        f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<line x1="{ML}" y1="{MT+PH}" x2="{ML+PW}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<text x="{ML+PW/2:.1f}" y="{MT+PH+60}" font-size="16" font-weight="700" fill="#1e293b" text-anchor="middle">Model Size in Bytes (log scale — learned weights)</text>',
        f'<text x="34" y="{MT+PH/2:.1f}" font-size="16" font-weight="700" fill="#1e293b" text-anchor="middle" transform="rotate(-90 34 {MT+PH/2:.1f})">MNIST Test Accuracy (%)</text>',
    ]

    tardi_pure = (6986 / 1000.0, 99.63)
    tardi_s1 = (7368 / 1000.0, 99.68)
    tardi_cas = (23116 / 1000.0, 99.71)
    tardi_jury = (30102 / 1000.0, 99.72)
    tardi_total = ((7368 + 52056) / 1000.0, 99.68)  # 59.4 KB incl. 52.1 KB C99 dylib
    micro_cnn = (8.0, 99.45)
    zebra_v3 = (58024 / 1000.0, 99.69)
    ecaps = (647296 / 1000.0, 99.68)
    an_m5 = (2238080 / 1000.0, 99.79)
    zebra_v5 = (3050584 / 1000.0, 99.82)
    byerly = (3348288 / 1000.0, 99.83)

    lines += [
        f'<line x1="{sx(tardi_s1[0]):.1f}" y1="{sy(99.68):.1f}" x2="{sx(tardi_total[0]):.1f}" y2="{sy(99.68):.1f}" stroke="#fb923c" stroke-width="2.4" stroke-dasharray="6,4"/>',
        f'<circle cx="{sx(tardi_total[0]):.1f}" cy="{sy(99.68):.1f}" r="6.0" fill="#fff7ed" stroke="#ea580c" stroke-width="2.2"/>',
        f'<polyline points="{sx(tardi_s1[0]):.1f},{sy(tardi_s1[1]):.1f} {sx(tardi_cas[0]):.1f},{sy(tardi_cas[1]):.1f} {sx(tardi_jury[0]):.1f},{sy(tardi_jury[1]):.1f}" fill="none" stroke="#ea580c" stroke-width="2.6"/>',
    ]

    lines.append(f'<polygon points="{sx(micro_cnn[0]):.1f},{sy(micro_cnn[1])-8:.1f} {sx(micro_cnn[0])+8:.1f},{sy(micro_cnn[1]):.1f} {sx(micro_cnn[0]):.1f},{sy(micro_cnn[1])+8:.1f} {sx(micro_cnn[0])-8:.1f},{sy(micro_cnn[1]):.1f}" fill="#64748b" stroke="#ffffff" stroke-width="1.4"/>')

    px_p, py_p = sx(tardi_pure[0]), sy(tardi_pure[1])
    lines.append(f'<polygon points="{px_p:.1f},{py_p-10:.1f} {px_p+10:.1f},{py_p:.1f} {px_p:.1f},{py_p+10:.1f} {px_p-10:.1f},{py_p:.1f}" fill="#2563eb" stroke="#ffffff" stroke-width="1.8"/>')

    sota = [ecaps, an_m5, byerly]
    lines.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y in sota)}" fill="none" stroke="#c8372d" stroke-width="3" stroke-dasharray="10,7"/>')
    for x, y in sota:
        lines.append(f'<rect x="{sx(x)-6.5:.1f}" y="{sy(y)-6.5:.1f}" width="13" height="13" fill="#c8372d" stroke="#ffffff" stroke-width="1.6" rx="1.5"/>')

    zebra = [zebra_v3, zebra_v5]
    lines.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y in zebra)}" fill="none" stroke="#0f8a5f" stroke-width="3.2"/>')
    lines.append(f'<circle cx="{sx(zebra_v3[0]):.1f}" cy="{sy(zebra_v3[1]):.1f}" r="8" fill="#0f8a5f" stroke="#ffffff" stroke-width="1.8"/>')
    lines.append(f'<circle cx="{sx(zebra_v5[0]):.1f}" cy="{sy(zebra_v5[1]):.1f}" r="18" fill="#6ee7b7" opacity="0.45"/>')
    lines.append(f'<polygon points="{star_points(sx(zebra_v5[0]), sy(zebra_v5[1]), 14, 6)}" fill="#0f8a5f" stroke="#ffffff" stroke-width="1.6"/>')

    fx, fy = sx(tardi_s1[0]), sy(tardi_s1[1])
    cx_c, cy_c = sx(tardi_cas[0]), sy(tardi_cas[1])
    jx, jy = sx(tardi_jury[0]), sy(tardi_jury[1])
    lines += [
        f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="8.5" fill="#ea580c" stroke="#ffffff" stroke-width="1.8"/>',
        f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="8.0" fill="#0284c7" stroke="#ffffff" stroke-width="1.8"/>',
        f'<circle cx="{cx_c:.1f}" cy="{cy_c:.1f}" r="20" fill="#fdba74" opacity="0.45"/>',
        f'<polygon points="{star_points(cx_c, cy_c, 15, 6.5)}" fill="#ea580c" stroke="#ffffff" stroke-width="2"/>',
    ]

    ay_s = sy(99.565)
    lines += [
        f'<line x1="{fx:.1f}" y1="{fy+12:.1f}" x2="{fx:.1f}" y2="{ay_s:.1f}" stroke="#ea580c" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.55"/>',
        f'<line x1="{sx(ecaps[0]):.1f}" y1="{sy(ecaps[1])+10:.1f}" x2="{sx(ecaps[0]):.1f}" y2="{ay_s:.1f}" stroke="#ea580c" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.55"/>',
        f'<line x1="{fx+4:.1f}" y1="{ay_s:.1f}" x2="{sx(ecaps[0])-4:.1f}" y2="{ay_s:.1f}" stroke="#ea580c" stroke-width="2.4" marker-start="url(#arr-orange)" marker-end="url(#arr-orange)"/>',
        f'<rect x="{(fx+sx(ecaps[0]))/2-126:.1f}" y="{ay_s-14:.1f}" width="252" height="26" rx="6" fill="#fff7ed" stroke="#fdba74" stroke-width="1.2"/>',
        f'<text x="{(fx+sx(ecaps[0]))/2:.1f}" y="{ay_s+4:.1f}" font-size="13.5" font-weight="800" fill="#c2410c" text-anchor="middle">88× smaller (10.9× incl. C99)</text>',
    ]

    lines += [
        f'<text x="{fx:.1f}" y="{fy-24:.1f}" font-size="13.2" font-weight="800" fill="#c2410c" text-anchor="middle">S1: 7.4 KB · 99.68%</text>',
        f'<text x="{cx_c-18:.1f}" y="{cy_c-22:.1f}" font-size="13.8" font-weight="800" fill="#c2410c" text-anchor="end">Cascade-23K: 23.1 KB · 99.71%</text>',
        f'<text x="{jx+12:.1f}" y="{jy-14:.1f}" font-size="12.8" font-weight="800" fill="#0369a1" text-anchor="start">3-Brain L1 Jury: 30.1 KB · 99.72% (99.88% unan.)</text>',
        f'<text x="{px_p+14:.1f}" y="{py_p+5:.1f}" font-size="13.0" font-weight="800" fill="#1d4ed8">Tardigrade-Pure (0 B frontend): 7.0 KB · 99.63%</text>',
        f'<text x="{sx(tardi_total[0]):.1f}" y="{sy(99.68)+26:.1f}" font-size="12.0" font-weight="700" fill="#9a3412" text-anchor="middle">59.4 KB S1+C99</text>',
        f'<text x="{sx(zebra_v3[0])+14:.1f}" y="{sy(zebra_v3[1])+14:.1f}" font-size="13.2" font-weight="800" fill="#0f8a5f">Zebra-v3 (58 KB · 99.69%)</text>',
        f'<text x="{sx(micro_cnn[0])+14:.1f}" y="{sy(micro_cnn[1])+4:.1f}" font-size="13" font-weight="700" fill="#475569">Typical ~8 KB micro-CNN (no frontend) · ~99.45%</text>',
        f'<text x="{sx(ecaps[0]):.1f}" y="{sy(ecaps[1])+27:.1f}" font-size="13.5" font-weight="800" fill="#b91c1c" text-anchor="middle">Efficient-CapsNet</text>',
        f'<text x="{sx(ecaps[0]):.1f}" y="{sy(ecaps[1])+44:.1f}" font-size="12.5" font-weight="600" fill="#b91c1c" text-anchor="middle">647 KB · 99.68%</text>',
        f'<text x="{sx(an_m5[0])+14:.1f}" y="{sy(an_m5[1])+16:.1f}" font-size="13.2" font-weight="800" fill="#b91c1c">An et al. (M5)</text>',
        f'<text x="{sx(an_m5[0])+14:.1f}" y="{sy(an_m5[1])+33:.1f}" font-size="12.2" font-weight="600" fill="#b91c1c">2.24 MB · 99.79%*</text>',
        f'<text x="{sx(zebra_v5[0])-22:.1f}" y="{sy(zebra_v5[1])-14:.1f}" font-size="13.8" font-weight="800" fill="#0f8a5f" text-anchor="end">Zebra-v5 (8-view)</text>',
        f'<text x="{sx(zebra_v5[0])-22:.1f}" y="{sy(zebra_v5[1])+3:.1f}" font-size="12.2" font-weight="600" fill="#0f8a5f" text-anchor="end">3.05 MB · 99.82%</text>',
        f'<text x="{sx(byerly[0])+14:.1f}" y="{sy(byerly[1])-2:.1f}" font-size="13.2" font-weight="800" fill="#b91c1c">Byerly HVC</text>',
        f'<text x="{sx(byerly[0])+14:.1f}" y="{sy(byerly[1])+15:.1f}" font-size="12.2" font-weight="600" fill="#b91c1c">3.35 MB · 99.83%*</text>',
    ]

    lx, ly, lw, lh = ML + PW - 410, MT + PH - 158, 395, 144
    lines += [
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>',
        f'<polygon points="{star_points(lx+24, ly+24, 9, 4)}" fill="#ea580c"/>',
        f'<text x="{lx+44}" y="{ly+29}" font-size="12.8" font-weight="700" fill="#1e293b">Tardigrade v2.0 S1 / Cascade-23K (Pure C99)</text>',
        f'<circle cx="{lx+24}" cy="{ly+49}" r="5.5" fill="#fff7ed" stroke="#ea580c" stroke-width="2"/>',
        f'<text x="{lx+44}" y="{ly+54}" font-size="12.8" font-weight="600" fill="#1e293b">Tardigrade S1 total (59.4 KB incl. 52.1 KB C99)</text>',
        f'<polygon points="{lx+24},{ly+66} {lx+31},{ly+73} {lx+24},{ly+80} {lx+17},{ly+73}" fill="#2563eb"/>',
        f'<text x="{lx+44}" y="{ly+78}" font-size="12.8" font-weight="700" fill="#1e293b">Tardigrade-Pure (7.0 KB, 0 B frontend, C99)</text>',
        f'<line x1="{lx+12}" y1="{ly+100}" x2="{lx+36}" y2="{ly+100}" stroke="#0f8a5f" stroke-width="3.2"/>',
        f'<text x="{lx+44}" y="{ly+105}" font-size="12.8" font-weight="600" fill="#1e293b">Zebra-MNIST (FP32)</text>',
        f'<line x1="{lx+12}" y1="{ly+125}" x2="{lx+36}" y2="{ly+125}" stroke="#c8372d" stroke-width="2.8" stroke-dasharray="7,5"/>',
        f'<text x="{lx+44}" y="{ly+130}" font-size="12.8" font-weight="600" fill="#1e293b">Published baselines (FP32)</text>',
        f'<text x="{ML}" y="{H-14}" font-size="11.5" fill="#64748b">Log-scale model size (decimal: 1 KB = 1,000 B, 1 MB = 1,000,000 B). Zebra-MNIST learned weights exclude its C99 frontend. *Published single-model accuracy.</text>',
        '</svg>',
    ]
    out = OUT_DIR / "tardigrade_mnist_size.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def make_small_landscape_svg() -> Path:
    W, H = 1280, 720
    ML, MR, MT, MB = 132, 48, 42, 108
    PW, PH = W - ML - MR, H - MT - MB
    XMIN, XMAX = 0.7, 9500.0
    EMIN, EMAX = 0.13, 3.2

    sx = lambda kb: ML + PW * (math.log10(kb) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN))
    sy_err = lambda e: MT + PH * (math.log10(e) - math.log10(EMIN)) / (math.log10(EMAX) - math.log10(EMIN))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs><style>text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif; }</style></defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<rect x="{ML}" y="{MT}" width="{PW}" height="{sy_err(0.15)-MT:.1f}" fill="#f1f5f9"/>',
        f'<line x1="{ML}" y1="{sy_err(0.15):.1f}" x2="{ML+PW}" y2="{sy_err(0.15):.1f}" stroke="#64748b" stroke-width="1.6" stroke-dasharray="5,5"/>',
        f'<text x="{ML+14}" y="{sy_err(0.15)-8:.1f}" font-size="13.5" font-weight="700" fill="#475569">MNIST label-noise ceiling (~99.85% / 15 mislabeled digits)</text>',
    ]

    for xv, lbl in [(1, "1 KB"), (4, "4 KB"), (8, "8 KB"), (32, "32 KB"), (128, "128 KB"), (500, "500 KB"), (2000, "2 MB"), (8000, "8 MB")]:
        px = sx(xv)
        lines.append(f'<line x1="{px:.1f}" y1="{MT}" x2="{px:.1f}" y2="{MT+PH}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{MT+PH+26}" font-size="13.5" font-weight="600" fill="#334155" text-anchor="middle">{lbl}</text>')

    for ev, lbl in [(0.15, "99.85% (15)"), (0.20, "99.80% (20)"), (0.30, "99.70% (30)"), (0.50, "99.50% (50)"), (1.00, "99.00% (100)"), (2.00, "98.00% (200)")]:
        py = sy_err(ev)
        lines.append(f'<line x1="{ML}" y1="{py:.1f}" x2="{ML+PW}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ML-12}" y="{py+5:.1f}" font-size="13" font-weight="600" fill="#334155" text-anchor="end">{lbl}</text>')

    lines += [
        f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<line x1="{ML}" y1="{MT+PH}" x2="{ML+PW}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<text x="{ML+PW/2:.1f}" y="{MT+PH+60}" font-size="16" font-weight="700" fill="#1e293b" text-anchor="middle">Model Size in Bytes (log scale — learned weights)</text>',
        f'<text x="26" y="{MT+PH/2:.1f}" font-size="15.5" font-weight="700" fill="#1e293b" text-anchor="middle" transform="rotate(-90 26 {MT+PH/2:.1f})">MNIST Accuracy % (log error scale, errors / 10k)</text>',
    ]

    sub1k_mlp = (1.5, 1.80)
    tiny_mlp = (8.0, 1.50)
    micro_cnn = (8.0, 0.55)
    small_pts = [sub1k_mlp, tiny_mlp, micro_cnn]
    lines.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy_err(e):.1f}" for x,e in small_pts)}" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5,5"/>')
    for x, e in small_pts:
        px, py = sx(x), sy_err(e)
        lines.append(f'<polygon points="{px:.1f},{py-8:.1f} {px+8:.1f},{py:.1f} {px:.1f},{py+8:.1f} {px-8:.1f},{py:.1f}" fill="#64748b" stroke="#ffffff" stroke-width="1.4"/>')

    tardi_pure = (6986 / 1000.0, 0.37)
    tardi_s1 = (7368 / 1000.0, 0.32)
    tardi_cas = (23116 / 1000.0, 0.29)
    tardi_tot = ((7368 + 52056) / 1000.0, 0.32)
    ecaps = (647296 / 1000.0, 0.32)
    an_m5 = (2238080 / 1000.0, 0.21)
    byerly = (3348288 / 1000.0, 0.17)
    zebra_v3 = (58024 / 1000.0, 0.31)
    zebra_v5 = (3050584 / 1000.0, 0.18)

    lines += [
        f'<line x1="{sx(tardi_s1[0]):.1f}" y1="{sy_err(0.32):.1f}" x2="{sx(tardi_tot[0]):.1f}" y2="{sy_err(0.32):.1f}" stroke="#fb923c" stroke-width="2.2" stroke-dasharray="6,4"/>',
        f'<circle cx="{sx(tardi_tot[0]):.1f}" cy="{sy_err(0.32):.1f}" r="6.0" fill="#fff7ed" stroke="#ea580c" stroke-width="2.0"/>',
        f'<line x1="{sx(tardi_s1[0]):.1f}" y1="{sy_err(0.32):.1f}" x2="{sx(tardi_cas[0]):.1f}" y2="{sy_err(0.29):.1f}" stroke="#ea580c" stroke-width="2.6"/>',
    ]

    px_p, py_p = sx(tardi_pure[0]), sy_err(tardi_pure[1])
    lines.append(f'<polygon points="{px_p:.1f},{py_p-10:.1f} {px_p+10:.1f},{py_p:.1f} {px_p:.1f},{py_p+10:.1f} {px_p-10:.1f},{py_p:.1f}" fill="#2563eb" stroke="#ffffff" stroke-width="1.8"/>')

    sota = [ecaps, an_m5, byerly]
    lines.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy_err(e):.1f}" for x,e in sota)}" fill="none" stroke="#c8372d" stroke-width="2.8" stroke-dasharray="10,7"/>')
    for x, e in sota:
        lines.append(f'<rect x="{sx(x)-6:.1f}" y="{sy_err(e)-6:.1f}" width="12" height="12" fill="#c8372d" stroke="#ffffff" stroke-width="1.5" rx="1.5"/>')

    lines.append(f'<polyline points="{sx(zebra_v3[0]):.1f},{sy_err(zebra_v3[1]):.1f} {sx(zebra_v5[0]):.1f},{sy_err(zebra_v5[1]):.1f}" fill="none" stroke="#0f8a5f" stroke-width="3.0"/>')
    lines.append(f'<circle cx="{sx(zebra_v3[0]):.1f}" cy="{sy_err(zebra_v3[1]):.1f}" r="7.5" fill="#0f8a5f" stroke="#ffffff" stroke-width="1.6"/>')
    lines.append(f'<circle cx="{sx(zebra_v5[0]):.1f}" cy="{sy_err(zebra_v5[1]):.1f}" r="16" fill="#6ee7b7" opacity="0.45"/>')
    lines.append(f'<polygon points="{star_points(sx(zebra_v5[0]), sy_err(zebra_v5[1]), 13, 5.5)}" fill="#0f8a5f" stroke="#ffffff" stroke-width="1.5"/>')

    fx, fy = sx(tardi_s1[0]), sy_err(tardi_s1[1])
    cx_c, cy_c = sx(tardi_cas[0]), sy_err(tardi_cas[1])
    lines += [
        f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="8.0" fill="#ea580c" stroke="#ffffff" stroke-width="1.8"/>',
        f'<circle cx="{cx_c:.1f}" cy="{cy_c:.1f}" r="19" fill="#fdba74" opacity="0.45"/>',
        f'<polygon points="{star_points(cx_c, cy_c, 14.5, 6.2)}" fill="#ea580c" stroke="#ffffff" stroke-width="1.9"/>',
    ]

    lines += [
        f'<text x="{sx(sub1k_mlp[0]):.1f}" y="{sy_err(sub1k_mlp[1])+24:.1f}" font-size="12.5" font-weight="700" fill="#475569">Sub-1K MLP (~1–3 KB) · ~98.2%</text>',
        f'<text x="{sx(tiny_mlp[0])+14:.1f}" y="{sy_err(tiny_mlp[1])+4:.1f}" font-size="12.5" font-weight="700" fill="#475569">TinyML INT8 MLP (~8 KB) · ~98.5%</text>',
        f'<text x="{sx(micro_cnn[0])+14:.1f}" y="{sy_err(micro_cnn[1])+5:.1f}" font-size="12.5" font-weight="700" fill="#475569">Compact Micro-CNN (~8 KB, no frontend) · ~99.45%</text>',
        f'<text x="{px_p+14:.1f}" y="{py_p+13:.1f}" font-size="12.8" font-weight="800" fill="#1d4ed8">Tardigrade-Pure (0 B frontend): 7.0 KB · 99.63% (37)</text>',
        f'<text x="{fx-10:.1f}" y="{fy-14:.1f}" font-size="12.8" font-weight="800" fill="#c2410c" text-anchor="end">S1: 7.4 KB · 99.68% (32)</text>',
        f'<text x="{cx_c:.1f}" y="{cy_c-28:.1f}" font-size="14.2" font-weight="800" fill="#c2410c" text-anchor="middle">Cascade-23K (Pure C99): 23.1 KB · 99.71% (29)</text>',
        f'<text x="{sx(tardi_tot[0]):.1f}" y="{sy_err(0.32)+24:.1f}" font-size="11.8" font-weight="700" fill="#9a3412" text-anchor="middle">59.4 KB S1+C99</text>',
        f'<text x="{sx(zebra_v3[0])+14:.1f}" y="{sy_err(zebra_v3[1])+12:.1f}" font-size="12.8" font-weight="800" fill="#0f8a5f">Zebra-v3 (58 KB · 99.69%)</text>',
        f'<text x="{sx(ecaps[0]):.1f}" y="{sy_err(ecaps[1])+24:.1f}" font-size="13" font-weight="800" fill="#b91c1c" text-anchor="middle">Efficient-CapsNet</text>',
        f'<text x="{sx(ecaps[0]):.1f}" y="{sy_err(ecaps[1])+40:.1f}" font-size="12" font-weight="600" fill="#b91c1c" text-anchor="middle">647 KB · 99.68%</text>',
        f'<text x="{sx(an_m5[0])+14:.1f}" y="{sy_err(an_m5[1])+14:.1f}" font-size="12.8" font-weight="800" fill="#b91c1c">An et al. (M5)</text>',
        f'<text x="{sx(an_m5[0])+14:.1f}" y="{sy_err(an_m5[1])+29:.1f}" font-size="11.8" font-weight="600" fill="#b91c1c">2.24 MB · 99.79%*</text>',
        f'<text x="{sx(zebra_v5[0])-22:.1f}" y="{sy_err(zebra_v5[1])-12:.1f}" font-size="13.5" font-weight="800" fill="#0f8a5f" text-anchor="end">Zebra-v5 (8-view)</text>',
        f'<text x="{sx(zebra_v5[0])-22:.1f}" y="{sy_err(zebra_v5[1])+4:.1f}" font-size="12" font-weight="600" fill="#0f8a5f" text-anchor="end">3.05 MB · 99.82%</text>',
        f'<text x="{sx(byerly[0])+14:.1f}" y="{sy_err(byerly[1])+1:.1f}" font-size="12.8" font-weight="800" fill="#b91c1c">Byerly HVC</text>',
        f'<text x="{sx(byerly[0])+14:.1f}" y="{sy_err(byerly[1])+16:.1f}" font-size="11.8" font-weight="600" fill="#b91c1c">3.35 MB · 99.83%*</text>',
    ]

    lx, ly, lw, lh = ML + PW - 415, MT + PH - 180, 400, 166
    lines += [
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>',
        f'<polygon points="{star_points(lx+24, ly+24, 9, 4)}" fill="#ea580c"/>',
        f'<text x="{lx+44}" y="{ly+29}" font-size="12.6" font-weight="700" fill="#1e293b">Tardigrade v2.0 S1 / Cascade-23K (Pure C99)</text>',
        f'<circle cx="{lx+24}" cy="{ly+48}" r="5.5" fill="#fff7ed" stroke="#ea580c" stroke-width="2"/>',
        f'<text x="{lx+44}" y="{ly+53}" font-size="12.6" font-weight="600" fill="#1e293b">Tardigrade S1 total (59.4 KB incl. 52.1 KB C99)</text>',
        f'<polygon points="{lx+24},{ly+65} {lx+31},{ly+72} {lx+24},{ly+79} {lx+17},{ly+72}" fill="#2563eb"/>',
        f'<text x="{lx+44}" y="{ly+77}" font-size="12.6" font-weight="700" fill="#1e293b">Tardigrade-Pure (7.0 KB, 0 B frontend, C99)</text>',
        f'<polygon points="{lx+24},{ly+90} {lx+30},{ly+96} {lx+24},{ly+102} {lx+18},{ly+96}" fill="#64748b"/>',
        f'<text x="{lx+44}" y="{ly+101}" font-size="12.6" font-weight="600" fill="#1e293b">TinyML / small-MNIST community tiers</text>',
        f'<line x1="{lx+12}" y1="{ly+122}" x2="{lx+36}" y2="{ly+122}" stroke="#0f8a5f" stroke-width="3.0"/>',
        f'<text x="{lx+44}" y="{ly+127}" font-size="12.6" font-weight="600" fill="#1e293b">Zebra-MNIST (FP32)</text>',
        f'<line x1="{lx+12}" y1="{ly+146}" x2="{lx+36}" y2="{ly+146}" stroke="#c8372d" stroke-width="2.6" stroke-dasharray="7,5"/>',
        f'<text x="{lx+44}" y="{ly+151}" font-size="12.6" font-weight="600" fill="#1e293b">Published baselines (FP32)</text>',
        f'<text x="{ML}" y="{H-14}" font-size="11.3" fill="#64748b">Log-log plot: model size (decimal: 1 KB = 1,000 B) vs. MNIST error rate (inverted so higher = better). *Published single-model accuracy.</text>',
        '</svg>',
    ]
    out = OUT_DIR / "tardigrade_mnist_small_landscape.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    p1 = make_latency_svg()
    p2 = make_size_svg()
    p3 = make_small_landscape_svg()
    print(f"Saved {p1}, {p2}, and {p3}")
