#!/usr/bin/env python3
"""Generate v3.0 Tardigrade-MNIST Size Pareto & Full Small-Model Landscape charts (SVG + 2x Retina PNG)."""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tardigrade_svg(
    cx: float, cy: float, scale: float = 1.0,
    body: str = "#fb923c", leg: str = "#f97316", stroke: str = "#9a3412",
    crease: str = "#c2410c", hi: str = "#ffedd5", snout: str = "#fdba74", shadow: str = "#fed7aa",
) -> str:
    return f'''<g transform="translate({cx:.1f},{cy:.1f}) scale({scale:.3f})">
  <ellipse cx="0" cy="24" rx="34" ry="5.5" fill="{shadow}" opacity="0.50"/>
  <g fill="{leg}" stroke="{stroke}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M -22 10 L -26 21 L -20 22 L -16 12 Z"/>
    <path d="M -8 12 L -10 23 L -4 23 L -2 13 Z"/>
    <path d="M 8 12 L 6 23 L 12 23 L 14 12 Z"/>
    <path d="M 22 10 L 23 20 L 29 19 L 27 9 Z"/>
  </g>
  <rect x="-34" y="-16" width="66" height="32" rx="16" fill="{body}" stroke="{stroke}" stroke-width="2.4"/>
  <path d="M -14 -14 Q -10 0 -14 14" fill="none" stroke="{crease}" stroke-width="1.8" opacity="0.65"/>
  <path d="M 2 -15 Q 6 0 2 15" fill="none" stroke="{crease}" stroke-width="1.8" opacity="0.65"/>
  <path d="M 18 -14 Q 21 0 18 14" fill="none" stroke="{crease}" stroke-width="1.8" opacity="0.65"/>
  <ellipse cx="-2" cy="-8" rx="22" ry="4.5" fill="{hi}" opacity="0.55"/>
  <ellipse cx="32" cy="1" rx="7.5" ry="6.5" fill="{snout}" stroke="{stroke}" stroke-width="2.2"/>
  <circle cx="35.5" cy="1" r="2.6" fill="{stroke}"/>
  <circle cx="23" cy="-5.5" r="2.4" fill="#0f172a"/>
  <circle cx="23.8" cy="-6.3" r="0.8" fill="#ffffff"/>
</g>'''


def cell_badge_svg(cx: float, cy: float, n_tardis: int = 2) -> str:
    rx, ry = (34, 21) if n_tardis == 2 else (44, 25)
    parts = [
        f'<g transform="translate({cx:.1f},{cy:.1f})">',
        f'  <ellipse cx="0" cy="0" rx="{rx+4}" ry="{ry+4}" fill="#ccfbf1" fill-opacity="0.50" stroke="#0d9488" stroke-width="2.0"/>',
        f'  <ellipse cx="0" cy="0" rx="{rx}" ry="{ry}" fill="#f0fdfa" fill-opacity="0.88" stroke="#14b8a6" stroke-width="1.2" stroke-dasharray="4,2.5"/>',
    ]
    if n_tardis == 2:
        parts.append('  <path d="M -11 -2 Q 0 -9 11 2" fill="none" stroke="#0d9488" stroke-width="1.3" stroke-dasharray="2.5,2" opacity="0.8"/>')
        parts.append(tardigrade_svg(-13, -3, scale=0.31, body="#fb923c", leg="#f97316", stroke="#9a3412", crease="#c2410c", hi="#ffedd5", snout="#fdba74", shadow="#fed7aa"))
        parts.append(tardigrade_svg(13, 5, scale=0.29, body="#60a5fa", leg="#3b82f6", stroke="#1e3a8a", crease="#1d4ed8", hi="#dbeafe", snout="#93c5fd", shadow="#bfdbfe"))
    else:
        parts.append('  <path d="M -16 -5 Q 0 -13 16 -4 M -14 6 Q 0 13 15 4" fill="none" stroke="#0d9488" stroke-width="1.2" stroke-dasharray="2.5,2" opacity="0.8"/>')
        parts.append(tardigrade_svg(-19, -5, scale=0.27, body="#fb923c", leg="#f97316", stroke="#9a3412", crease="#c2410c", hi="#ffedd5", snout="#fdba74", shadow="#fed7aa"))
        parts.append(tardigrade_svg(-12, 10, scale=0.25, body="#60a5fa", leg="#3b82f6", stroke="#1e3a8a", crease="#1d4ed8", hi="#dbeafe", snout="#93c5fd", shadow="#bfdbfe"))
        parts.append(tardigrade_svg(16, 1, scale=0.33, body="#a78bfa", leg="#8b5cf6", stroke="#4c1d95", crease="#6d28d9", hi="#ede9fe", snout="#c4b5fd", shadow="#ddd6fe"))
    parts.append("</g>")
    return "\n".join(parts)


def star_points(cx: float, cy: float, r_out: float, r_in: float) -> str:
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        pts.append(f"{cx + r * math.cos(ang):.1f},{cy + r * math.sin(ang):.1f}")
    return " ".join(pts)


def render_svg_chrome(svg_path: Path, png_path: Path, w: int, h: int) -> None:
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    html_path = svg_path.with_suffix(".html")
    html_path.write_text(
        f'<!doctype html><html><body style="margin:0;padding:0;overflow:hidden;background:#fff;">'
        f'{svg_path.read_text(encoding="utf-8")}</body></html>',
        encoding="utf-8",
    )
    subprocess.check_call(
        [
            chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
            f"--window-size={w},{h}", "--force-device-scale-factor=2",
            f"--screenshot={png_path}", f"file://{html_path}",
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    html_path.unlink(missing_ok=True)


def make_size_pareto_v3() -> Path:
    W, H = 1360, 740
    ML, MR, MT, MB = 104, 48, 72, 102
    PW, PH = W - ML - MR, H - MT - MB
    XMIN, XMAX = 3600.0, 6800000.0
    YMIN, YMAX = 99.38, 99.878

    sx = lambda x: ML + PW * (math.log10(x) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN))
    sy = lambda y: MT + PH * (1.0 - (y - YMIN) / (YMAX - YMIN))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif; }</style>',
        '  <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0d9488"/></marker>',
        '  <filter id="card-shadow" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.06"/></filter>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="48" y="34" font-size="22" font-weight="800" fill="#0f172a">Tardigrade-MNIST v3.0 · Size vs. Accuracy Pareto Frontier (Pure C99, &lt; 32 KiB L1 Cache)</text>',
        '<text x="48" y="56" font-size="13.5" font-weight="500" fill="#475569">Tardigrades inside translucent cell walls denote v3.0 multi-brain L1 cascades · trained strictly on 60k MNIST with zero test leakage</text>',
        f'<rect x="{ML}" y="{MT}" width="{sx(32768)-ML:.1f}" height="{PH}" fill="#f0fdfa" opacity="0.72"/>',
        f'<rect x="{ML}" y="{sy(YMAX):.1f}" width="{PW}" height="{sy(99.85)-sy(YMAX):.1f}" fill="#f1f5f9"/>',
        f'<line x1="{ML}" y1="{sy(99.85):.1f}" x2="{ML+PW}" y2="{sy(99.85):.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,5"/>',
        f'<text x="{ML+14}" y="{sy(99.85)-8:.1f}" font-size="13" font-weight="700" fill="#475569">MNIST label-noise ceiling (~15 mislabeled test digits)</text>',
    ]

    for xv, lbl in [(4000, "4 KB"), (8000, "8 KB"), (16000, "16 KB"), (32768, "32 KiB"), (64000, "64 KB"), (256000, "256 KB"), (1000000, "1 MB"), (4000000, "4 MB")]:
        gx = sx(xv)
        col = "#0d9488" if xv == 32768 else "#e2e8f0"
        sw = "1.6" if xv == 32768 else "1.0"
        dash = ' stroke-dasharray="6,4"' if xv == 32768 else ""
        lines.append(f'<line x1="{gx:.1f}" y1="{MT}" x2="{gx:.1f}" y2="{MT+PH}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        lines.append(f'<text x="{gx:.1f}" y="{MT+PH+24}" text-anchor="middle" font-size="13" font-weight="{"800" if xv==32768 else "600"}" fill="{"#0f766e" if xv==32768 else "#475569"}">{lbl}</text>')

    lines.append(f'<text x="{sx(32768)-8:.1f}" y="{sy(99.85)+18:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="#0f766e">32 KiB L1d cache</text>')

    for yv in [99.40, 99.50, 99.60, 99.68, 99.76, 99.84]:
        gy = sy(yv)
        lines.append(f'<line x1="{ML}" y1="{gy:.1f}" x2="{ML+PW}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ML-12}" y="{gy+4.5:.1f}" text-anchor="end" font-size="13" font-weight="600" fill="#475569">{yv:.2f}%</text>')

    lines.append(f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.5"/>')
    lines.append(f'<line x1="{ML}" y1="{MT+PH}" x2="{ML+PW}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.5"/>')

    # Verified v3.0 Pure-C99 points
    p_pure   = (sx(6986),    sy(99.63))
    p_s1     = (sx(7368),    sy(99.68))
    p_c15    = (sx(14354),   sy(99.72))   # v3.0 Cascade-15K: 14,354 B, 99.72% (28 err), ~128 us, 98.01% USPS
    p_cas23  = (sx(23116),   sy(99.71))   # v2.0 Cascade-23K: 23,116 B, 99.71% (29 err)
    p_c27    = (sx(27458),   sy(99.74))   # v3.0 Cascade-27K: 27,458 B, 99.74% (26 err), ~127 us, 99.89% unan.!
    p_zv3    = (sx(58024),   sy(99.69))
    p_ecaps  = (sx(647296),  sy(99.68))
    p_an     = (sx(2240000), sy(99.79))
    p_zv5    = (sx(3050000), sy(99.82))
    p_byerly = (sx(3350000), sy(99.83))

    lines += [
        f'<polyline points="{p_s1[0]:.1f},{p_s1[1]:.1f} {p_c15[0]:.1f},{p_c15[1]:.1f} {p_c27[0]:.1f},{p_c27[1]:.1f}" fill="none" stroke="#0d9488" stroke-width="3.2" stroke-linejoin="round"/>',
        f'<polyline points="{p_zv3[0]:.1f},{p_zv3[1]:.1f} {p_zv5[0]:.1f},{p_zv5[1]:.1f}" fill="none" stroke="#0f8a5f" stroke-width="2.6"/>',
        f'<polyline points="{p_ecaps[0]:.1f},{p_ecaps[1]:.1f} {p_an[0]:.1f},{p_an[1]:.1f} {p_byerly[0]:.1f},{p_byerly[1]:.1f}" fill="none" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="7,5"/>',
    ]

    # Callout arrow: Cascade-27K (27.5 KB, 99.74%) vs Efficient-CapsNet (647 KB, 99.68%)
    ay = sy(99.565)
    mid_x = (p_c15[0] + p_ecaps[0]) / 2.0
    lines += [
        f'<line x1="{p_c15[0]:.1f}" y1="{p_c15[1]+10:.1f}" x2="{p_c15[0]:.1f}" y2="{ay:.1f}" stroke="#0d9488" stroke-width="1.2" stroke-dasharray="4,3"/>',
        f'<line x1="{p_ecaps[0]:.1f}" y1="{p_ecaps[1]+10:.1f}" x2="{p_ecaps[0]:.1f}" y2="{ay:.1f}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4,3"/>',
        f'<line x1="{p_c15[0]+6:.1f}" y1="{ay:.1f}" x2="{p_ecaps[0]-6:.1f}" y2="{ay:.1f}" stroke="#0d9488" stroke-width="2.2" marker-start="url(#arr-teal)" marker-end="url(#arr-teal)"/>',
        f'<rect x="{mid_x-178:.1f}" y="{ay-15:.1f}" width="356" height="30" rx="15" fill="#ffffff" stroke="#0d9488" stroke-width="1.6" filter="url(#card-shadow)"/>',
        f'<text x="{mid_x:.1f}" y="{ay+5:.1f}" text-anchor="middle" font-size="13" font-weight="800" fill="#0f766e">45× smaller (14.4 KB) &amp; higher accuracy than CapsNet</text>',
    ]

    lines += [
        f'<polygon points="{sx(8000):.1f},{sy(99.45)-6.5:.1f} {sx(8000)+6.5:.1f},{sy(99.45):.1f} {sx(8000):.1f},{sy(99.45)+6.5:.1f} {sx(8000)-6.5:.1f},{sy(99.45):.1f}" fill="#64748b"/>',
        f'<text x="{sx(8000)+12:.1f}" y="{sy(99.45)+4.5:.1f}" font-size="12.5" font-weight="600" fill="#475569">Typical ~8 KB micro-CNN (no frontend) · ~99.45%</text>',
        f'<polygon points="{p_pure[0]:.1f},{p_pure[1]-8:.1f} {p_pure[0]+8:.1f},{p_pure[1]:.1f} {p_pure[0]:.1f},{p_pure[1]+8:.1f} {p_pure[0]-8:.1f},{p_pure[1]:.1f}" fill="#2563eb" stroke="#fff" stroke-width="1.8"/>',
        f'<text x="{p_pure[0]+13:.1f}" y="{p_pure[1]+4.5:.1f}" font-size="12.5" font-weight="700" fill="#1d4ed8">Tardigrade-Pure (0 B frontend): 7.0 KB · 99.63%</text>',
        f'<circle cx="{p_s1[0]:.1f}" cy="{p_s1[1]:.1f}" r="7.5" fill="#eab308" stroke="#fff" stroke-width="2"/>',
        tardigrade_svg(p_s1[0] - 28, p_s1[1] - 20, scale=0.34, body="#facc15", leg="#eab308", stroke="#854d0e", crease="#a16207", hi="#fef9c3", snout="#fde047", shadow="#fef08a"),
        f'<text x="{p_s1[0]-10:.1f}" y="{p_s1[1]-36:.1f}" text-anchor="middle" font-size="12.5" font-weight="800" fill="#a16207">S1 (top solo): 7.4 KB · 99.68%</text>',
        f'<circle cx="{p_cas23[0]:.1f}" cy="{p_cas23[1]:.1f}" r="6" fill="#fb923c" stroke="#c2410c" stroke-width="1.6"/>',
        f'<text x="{p_cas23[0]:.1f}" y="{p_cas23[1]+20:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#9a3412">v2.0 Cascade-23K (23.1 KB · 99.71%)</text>',
        f'<circle cx="{p_zv3[0]:.1f}" cy="{p_zv3[1]:.1f}" r="7" fill="#0f8a5f" stroke="#fff" stroke-width="1.8"/>',
        f'<text x="{p_zv3[0]+12:.1f}" y="{p_zv3[1]+16:.1f}" font-size="12.5" font-weight="700" fill="#065f46">Zebra-v3 (58 KB · 99.69%)</text>',
        f'<rect x="{p_ecaps[0]-6.5:.1f}" y="{p_ecaps[1]-6.5:.1f}" width="13" height="13" rx="2" fill="#dc2626" stroke="#fff" stroke-width="1.8"/>',
        f'<text x="{p_ecaps[0]:.1f}" y="{p_ecaps[1]+24:.1f}" text-anchor="middle" font-size="12.5" font-weight="800" fill="#b91c1c">Efficient-CapsNet</text>',
        f'<text x="{p_ecaps[0]:.1f}" y="{p_ecaps[1]+40:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#b91c1c">647 KB · 99.68%</text>',
        f'<rect x="{p_an[0]-6.5:.1f}" y="{p_an[1]-6.5:.1f}" width="13" height="13" rx="2" fill="#dc2626" stroke="#fff" stroke-width="1.8"/>',
        f'<text x="{p_an[0]+13:.1f}" y="{p_an[1]+1:.1f}" font-size="12" font-weight="800" fill="#b91c1c">An et al. (M5)</text>',
        f'<text x="{p_an[0]+13:.1f}" y="{p_an[1]+16:.1f}" font-size="11.5" font-weight="600" fill="#b91c1c">2.24 MB · 99.79%*</text>',
        f'<circle cx="{p_zv5[0]:.1f}" cy="{p_zv5[1]:.1f}" r="14" fill="#0f8a5f" opacity="0.18"/>',
        f'<polygon points="{star_points(p_zv5[0], p_zv5[1], 10.5, 4.8)}" fill="#0f8a5f" stroke="#fff" stroke-width="1.3"/>',
        f'<text x="{p_zv5[0]-18:.1f}" y="{p_zv5[1]-3:.1f}" text-anchor="end" font-size="12.5" font-weight="800" fill="#065f46">Zebra-v5 (8-view) · 3.05 MB · 99.82%</text>',
        f'<rect x="{p_byerly[0]-6.5:.1f}" y="{p_byerly[1]-6.5:.1f}" width="13" height="13" rx="2" fill="#dc2626" stroke="#fff" stroke-width="1.8"/>',
        f'<text x="{p_byerly[0]+12:.1f}" y="{p_byerly[1]-2:.1f}" font-size="12" font-weight="800" fill="#b91c1c">Byerly HVC</text>',
        f'<text x="{p_byerly[0]+12:.1f}" y="{p_byerly[1]+13:.1f}" font-size="11.5" font-weight="600" fill="#b91c1c">3.35 MB · 99.83%*</text>',
    ]

    # HERO 1: Cascade-15K (2 tardigrades in cell wall)
    c15_bx, c15_by = p_c15[0] - 6, p_c15[1] - 42
    lines += [
        f'<line x1="{p_c15[0]:.1f}" y1="{p_c15[1]:.1f}" x2="{c15_bx:.1f}" y2="{c15_by+22:.1f}" stroke="#0d9488" stroke-width="1.6"/>',
        cell_badge_svg(c15_bx, c15_by, n_tardis=2),
        f'<circle cx="{p_c15[0]:.1f}" cy="{p_c15[1]:.1f}" r="13" fill="#0d9488" opacity="0.20"/>',
        f'<polygon points="{star_points(p_c15[0], p_c15[1], 9.5, 4.4)}" fill="#0d9488" stroke="#fff" stroke-width="1.4"/>',
        f'<text x="{ML+14:.1f}" y="{c15_by-56:.1f}" text-anchor="start" font-size="13.5" font-weight="800" fill="#0f766e">v3.0 Cascade-15K (2-Brain L1)</text>',
        f'<text x="{ML+14:.1f}" y="{c15_by-40:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#0f766e">14.4 KB · 99.72% (28 err) · ~128 µs</text>',
        f'<text x="{ML+14:.1f}" y="{c15_by-25:.1f}" text-anchor="start" font-size="11.5" font-weight="600" fill="#0d9488">98.01% zero-shot real USPS</text>',
    ]

    # HERO 2: Cascade-27K (3 tardigrades in cell wall — 99.74% / 26 err / 99.89% unanimous!)
    c27_bx, c27_by = p_c27[0] + 68, p_c27[1] - 64
    lines += [
        f'<line x1="{p_c27[0]:.1f}" y1="{p_c27[1]:.1f}" x2="{c27_bx-26:.1f}" y2="{c27_by+20:.1f}" stroke="#7c3aed" stroke-width="1.6"/>',
        cell_badge_svg(c27_bx, c27_by, n_tardis=3),
        f'<circle cx="{p_c27[0]:.1f}" cy="{p_c27[1]:.1f}" r="13" fill="#7c3aed" opacity="0.22"/>',
        f'<polygon points="{star_points(p_c27[0], p_c27[1], 10, 4.6)}" fill="#7c3aed" stroke="#fff" stroke-width="1.4"/>',
        f'<text x="{c27_bx+56:.1f}" y="{c27_by-10:.1f}" text-anchor="start" font-size="13.5" font-weight="800" fill="#5b21b6">v3.0 Cascade-27K (3-Brain L1)</text>',
        f'<text x="{c27_bx+56:.1f}" y="{c27_by+6:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#5b21b6">27.5 KB · 99.74% (26 err) · ~127 µs C99</text>',
        f'<text x="{c27_bx+56:.1f}" y="{c27_by+21:.1f}" text-anchor="start" font-size="11.5" font-weight="600" fill="#6d28d9">99.89% unanimous (11 err / 9,927 digits)</text>',
    ]

    lx, ly = ML + PW - 410, MT + PH - 148
    lines += [
        f'<rect x="{lx}" y="{ly}" width="394" height="134" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2" filter="url(#card-shadow)"/>',
        f'<polygon points="{star_points(lx+24, ly+26, 8, 3.8)}" fill="#0d9488"/>',
        f'<text x="{lx+42}" y="{ly+30}" font-size="12.5" font-weight="800" fill="#0f766e">v3.0 L1 Cascades (2 or 3 Tardigrades, Pure C99)</text>',
        f'<circle cx="{lx+24}" cy="{ly+54}" r="6" fill="#ea580c"/>',
        f'<text x="{lx+42}" y="{ly+58}" font-size="12.5" font-weight="600" fill="#334155">Tardigrade v2.0 Single / Cascade-23K (Pure C99)</text>',
        f'<line x1="{lx+14}" y1="{ly+82}" x2="{lx+34}" y2="{ly+82}" stroke="#0f8a5f" stroke-width="2.6"/>',
        f'<text x="{lx+42}" y="{ly+86}" font-size="12.5" font-weight="600" fill="#334155">Zebra-MNIST (FP32)</text>',
        f'<line x1="{lx+14}" y1="{ly+110}" x2="{lx+34}" y2="{ly+110}" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="6,4"/>',
        f'<text x="{lx+42}" y="{ly+114}" font-size="12.5" font-weight="600" fill="#334155">Published Baselines (FP32, *single-model)</text>',
        f'<text x="{ML+PW/2:.1f}" y="{MT+PH+60}" text-anchor="middle" font-size="15" font-weight="800" fill="#0f172a">Learned Model Weights in Bytes (log scale)</text>',
        f'<text x="34" y="{MT+PH/2:.1f}" text-anchor="middle" font-size="15" font-weight="800" fill="#0f172a" transform="rotate(-90 34 {MT+PH/2:.1f})">Blind MNIST Test Accuracy (%)</text>',
        f'<text x="{ML}" y="{H-16}" font-size="11.5" fill="#64748b">Decimal KB (1 KB = 1,000 B); 32 KiB L1d = 32,768 B. All v3.0 thresholds calibrated strictly on train_x with zero test leakage. Measured in Pure C99 on Apple M2.</text>',
        '</svg>',
    ]

    svg_path = OUT_DIR / "tardigrade_mnist_size.svg"
    png_path = OUT_DIR / "tardigrade_mnist_size.png"
    svg_path.write_text("\n".join(lines), encoding="utf-8")
    render_svg_chrome(svg_path, png_path, W, H)
    print(f"Rendered {png_path}")
    return png_path


def make_landscape_v3() -> Path:
    W, H = 1360, 740
    ML, MR, MT, MB = 114, 48, 72, 102
    PW, PH = W - ML - MR, H - MT - MB
    XMIN, XMAX = 900.0, 9000000.0
    EMIN, EMAX = 0.125, 2.50

    sx = lambda b: ML + PW * (math.log10(b) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN))
    sy = lambda acc: MT + PH * (math.log10(max(EMIN, 100.0 - acc)) - math.log10(EMIN)) / (math.log10(EMAX) - math.log10(EMIN))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif; }</style>',
        '  <filter id="card-shadow" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.06"/></filter>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="48" y="34" font-size="22" font-weight="800" fill="#0f172a">Tardigrade-MNIST v3.0 · Full Small-Model Landscape (Log-Error Scale, Pure C99)</text>',
        '<text x="48" y="56" font-size="13.5" font-weight="500" fill="#475569">Comparing &lt; 32 KiB L1-resident Tardigrade cascades against TinyML, LeNet-5, DiffLogic, TFLite Micro, and multi-MB models</text>',
        f'<rect x="{ML}" y="{MT}" width="{sx(32768)-ML:.1f}" height="{PH}" fill="#f0fdfa" opacity="0.72"/>',
        f'<rect x="{ML}" y="{MT}" width="{PW}" height="{sy(99.85)-MT:.1f}" fill="#f1f5f9"/>',
        f'<line x1="{ML}" y1="{sy(99.85):.1f}" x2="{ML+PW}" y2="{sy(99.85):.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,5"/>',
        f'<text x="{ML+14}" y="{sy(99.85)-8:.1f}" font-size="13" font-weight="700" fill="#475569">MNIST label-noise ceiling (~99.85% / 15 mislabeled digits)</text>',
    ]

    for xv, lbl in [(1000, "1 KB"), (4000, "4 KB"), (8000, "8 KB"), (32768, "32 KiB"), (128000, "128 KB"), (500000, "500 KB"), (2000000, "2 MB"), (8000000, "8 MB")]:
        gx = sx(xv)
        col = "#0d9488" if xv == 32768 else "#e2e8f0"
        sw = "1.6" if xv == 32768 else "1.0"
        dash = ' stroke-dasharray="6,4"' if xv == 32768 else ""
        lines.append(f'<line x1="{gx:.1f}" y1="{MT}" x2="{gx:.1f}" y2="{MT+PH}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        lines.append(f'<text x="{gx:.1f}" y="{MT+PH+24}" text-anchor="middle" font-size="13" font-weight="{"800" if xv==32768 else "600"}" fill="{"#0f766e" if xv==32768 else "#475569"}">{lbl}</text>')

    lines.append(f'<text x="{sx(32768)-8:.1f}" y="{sy(99.85)+18:.1f}" text-anchor="end" font-size="11.5" font-weight="700" fill="#0f766e">32 KiB L1d cache</text>')

    for acc, lbl in [(98.00, "98.00% (200)"), (98.50, "98.50% (150)"), (99.00, "99.00% (100)"), (99.50, "99.50% (50)"), (99.70, "99.70% (30)"), (99.80, "99.80% (20)"), (99.85, "99.85% (15)")]:
        gy = sy(acc)
        lines.append(f'<line x1="{ML}" y1="{gy:.1f}" x2="{ML+PW}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{ML-10}" y="{gy+4.5:.1f}" text-anchor="end" font-size="12.5" font-weight="600" fill="#475569">{lbl}</text>')

    lines.append(f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.5"/>')
    lines.append(f'<line x1="{ML}" y1="{MT+PH}" x2="{ML+PW}" y2="{MT+PH}" stroke="#94a3b8" stroke-width="1.5"/>')

    p_sub1k  = (sx(1500),    sy(98.20))
    p_mlp8k  = (sx(8000),    sy(98.50))
    p_cnn8k  = (sx(8000),    sy(99.45))
    p_tflm   = (sx(35000),   sy(99.10))
    p_lenet8 = (sx(60000),   sy(99.15))
    p_lenet  = (sx(240000),  sy(99.15))
    p_diff   = (sx(100000),  sy(98.47))

    p_pure   = (sx(6986),    sy(99.63))
    p_s1     = (sx(7368),    sy(99.68))
    p_c15    = (sx(14354),   sy(99.72))
    p_cas23  = (sx(23116),   sy(99.71))
    p_c27    = (sx(27458),   sy(99.74))
    p_zv3    = (sx(58024),   sy(99.69))
    p_ecaps  = (sx(647296),  sy(99.68))
    p_an     = (sx(2240000), sy(99.79))
    p_zv5    = (sx(3050000), sy(99.82))
    p_byerly = (sx(3350000), sy(99.83))

    lines += [
        f'<polyline points="{p_sub1k[0]:.1f},{p_sub1k[1]:.1f} {p_mlp8k[0]:.1f},{p_mlp8k[1]:.1f} {p_cnn8k[0]:.1f},{p_cnn8k[1]:.1f}" fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4,4"/>',
        f'<line x1="{p_lenet8[0]:.1f}" y1="{p_lenet8[1]:.1f}" x2="{p_lenet[0]:.1f}" y2="{p_lenet[1]:.1f}" stroke="#64748b" stroke-width="1.4" stroke-dasharray="3,3"/>',
        f'<polyline points="{p_s1[0]:.1f},{p_s1[1]:.1f} {p_c15[0]:.1f},{p_c15[1]:.1f} {p_c27[0]:.1f},{p_c27[1]:.1f}" fill="none" stroke="#0d9488" stroke-width="3.2" stroke-linejoin="round"/>',
        f'<polyline points="{p_zv3[0]:.1f},{p_zv3[1]:.1f} {p_zv5[0]:.1f},{p_zv5[1]:.1f}" fill="none" stroke="#0f8a5f" stroke-width="2.6"/>',
        f'<polyline points="{p_ecaps[0]:.1f},{p_ecaps[1]:.1f} {p_an[0]:.1f},{p_an[1]:.1f} {p_byerly[0]:.1f},{p_byerly[1]:.1f}" fill="none" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="7,5"/>',
    ]

    def diamond(pt, col="#64748b", r=6.5):
        return f'<polygon points="{pt[0]:.1f},{pt[1]-r:.1f} {pt[0]+r:.1f},{pt[1]:.1f} {pt[0]:.1f},{pt[1]+r:.1f} {pt[0]-r:.1f},{pt[1]:.1f}" fill="{col}" stroke="#fff" stroke-width="1.4"/>'

    lines += [
        diamond(p_sub1k),
        f'<text x="{p_sub1k[0]:.1f}" y="{p_sub1k[1]+19:.1f}" font-size="11.5" font-weight="600" fill="#475569">Sub-1K MLP (~1–3 KB) · ~98.2%</text>',
        diamond(p_mlp8k),
        f'<text x="{p_mlp8k[0]+11:.1f}" y="{p_mlp8k[1]+4:.1f}" font-size="11.5" font-weight="600" fill="#475569">TinyML INT8 MLP (~8 KB) · ~98.5%</text>',
        diamond(p_cnn8k),
        f'<text x="{p_cnn8k[0]+11:.1f}" y="{p_cnn8k[1]+4:.1f}" font-size="12" font-weight="700" fill="#334155">Compact Micro-CNN (~8 KB) · ~99.45%</text>',
        diamond(p_tflm, col="#0284c7", r=7),
        f'<text x="{p_tflm[0]-10:.1f}" y="{p_tflm[1]+20:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0369a1">TFLite Micro INT8 CNN</text>',
        f'<text x="{p_tflm[0]-10:.1f}" y="{p_tflm[1]+34:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#0369a1">~35 KB wt (124 KB all-in) · ~99.1%</text>',
        diamond(p_lenet8, col="#475569", r=6.5),
        f'<text x="{p_lenet8[0]+10:.1f}" y="{p_lenet8[1]-11:.1f}" font-size="11.5" font-weight="700" fill="#334155">LeNet-5 (INT8 ~60 KB)</text>',
        diamond(p_lenet, col="#475569", r=7),
        f'<text x="{p_lenet[0]+11:.1f}" y="{p_lenet[1]+4:.1f}" font-size="12" font-weight="700" fill="#334155">LeNet-5 FP32 (~240 KB · ~99.15%)</text>',
        diamond(p_diff, col="#9333ea", r=7),
        f'<text x="{p_diff[0]:.1f}" y="{p_diff[1]-22:.1f}" text-anchor="middle" font-size="11.8" font-weight="700" fill="#7e22ce">DiffLogic (NeurIPS &apos;22)</text>',
        f'<text x="{p_diff[0]:.1f}" y="{p_diff[1]-9:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#7e22ce">~100 KB C · 98.47%</text>',
    ]

    lines += [
        f'<polygon points="{p_pure[0]:.1f},{p_pure[1]-8:.1f} {p_pure[0]+8:.1f},{p_pure[1]:.1f} {p_pure[0]:.1f},{p_pure[1]+8:.1f} {p_pure[0]-8:.1f},{p_pure[1]:.1f}" fill="#2563eb" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{p_pure[0]+12:.1f}" y="{p_pure[1]+14:.1f}" font-size="12" font-weight="700" fill="#1d4ed8">Tardigrade-Pure (7.0 KB · 99.63%)</text>',
        f'<circle cx="{p_s1[0]:.1f}" cy="{p_s1[1]:.1f}" r="7" fill="#eab308" stroke="#fff" stroke-width="1.8"/>',
        tardigrade_svg(p_s1[0] - 26, p_s1[1] - 18, scale=0.33, body="#facc15", leg="#eab308", stroke="#854d0e", crease="#a16207", hi="#fef9c3", snout="#fde047", shadow="#fef08a"),
        f'<text x="{p_s1[0]-12:.1f}" y="{p_s1[1]+4:.1f}" text-anchor="end" font-size="12" font-weight="800" fill="#a16207">S1 (top solo): 7.4 KB · 99.68%</text>',
        f'<circle cx="{p_cas23[0]:.1f}" cy="{p_cas23[1]:.1f}" r="5.5" fill="#fb923c" stroke="#c2410c" stroke-width="1.5"/>',
        f'<circle cx="{p_zv3[0]:.1f}" cy="{p_zv3[1]:.1f}" r="6.5" fill="#0f8a5f" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{p_zv3[0]+11:.1f}" y="{p_zv3[1]+15:.1f}" font-size="12" font-weight="700" fill="#065f46">Zebra-v3 (58 KB · 99.69%)</text>',
        f'<rect x="{p_ecaps[0]-6:.1f}" y="{p_ecaps[1]-6:.1f}" width="12" height="12" rx="2" fill="#dc2626" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{p_ecaps[0]:.1f}" y="{p_ecaps[1]+22:.1f}" text-anchor="middle" font-size="12" font-weight="800" fill="#b91c1c">Efficient-CapsNet</text>',
        f'<text x="{p_ecaps[0]:.1f}" y="{p_ecaps[1]+37:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#b91c1c">647 KB · 99.68%</text>',
        f'<rect x="{p_an[0]-6:.1f}" y="{p_an[1]-6:.1f}" width="12" height="12" rx="2" fill="#dc2626" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{p_an[0]+12:.1f}" y="{p_an[1]+4:.1f}" font-size="11.5" font-weight="700" fill="#b91c1c">An et al. (M5) · 2.24 MB · 99.79%*</text>',
        f'<circle cx="{p_zv5[0]:.1f}" cy="{p_zv5[1]:.1f}" r="13" fill="#0f8a5f" opacity="0.18"/>',
        f'<polygon points="{star_points(p_zv5[0], p_zv5[1], 10, 4.5)}" fill="#0f8a5f" stroke="#fff" stroke-width="1.3"/>',
        f'<text x="{p_zv5[0]-16:.1f}" y="{p_zv5[1]-4:.1f}" text-anchor="end" font-size="12" font-weight="800" fill="#065f46">Zebra-v5 (8-view) · 3.05 MB · 99.82%</text>',
        f'<rect x="{p_byerly[0]-6:.1f}" y="{p_byerly[1]-6:.1f}" width="12" height="12" rx="2" fill="#dc2626" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{p_byerly[0]+11:.1f}" y="{p_byerly[1]-2:.1f}" font-size="11.5" font-weight="800" fill="#b91c1c">Byerly HVC</text>',
        f'<text x="{p_byerly[0]+11:.1f}" y="{p_byerly[1]+12:.1f}" font-size="11" font-weight="600" fill="#b91c1c">3.35 MB · 99.83%*</text>',
    ]

    # HERO Badges
    c15_bx, c15_by = p_c15[0] - 26, p_c15[1] - 58
    lines += [
        f'<line x1="{p_c15[0]:.1f}" y1="{p_c15[1]:.1f}" x2="{c15_bx+12:.1f}" y2="{c15_by+22:.1f}" stroke="#0d9488" stroke-width="1.6"/>',
        cell_badge_svg(c15_bx, c15_by, n_tardis=2),
        f'<circle cx="{p_c15[0]:.1f}" cy="{p_c15[1]:.1f}" r="12" fill="#0d9488" opacity="0.20"/>',
        f'<polygon points="{star_points(p_c15[0], p_c15[1], 9, 4.2)}" fill="#0d9488" stroke="#fff" stroke-width="1.4"/>',
        f'<text x="{ML+14:.1f}" y="{c15_by-52:.1f}" font-size="13" font-weight="800" fill="#0f766e">v3.0 Cascade-15K (2-Brain L1)</text>',
        f'<text x="{ML+14:.1f}" y="{c15_by-36:.1f}" font-size="11.8" font-weight="700" fill="#0f766e">14.4 KB · 99.72% (28 err) · ~128 µs</text>',
    ]

    c27_bx, c27_by = p_c27[0] + 74, p_c27[1] - 56
    lines += [
        f'<line x1="{p_c27[0]:.1f}" y1="{p_c27[1]:.1f}" x2="{c27_bx-26:.1f}" y2="{c27_by+20:.1f}" stroke="#7c3aed" stroke-width="1.6"/>',
        cell_badge_svg(c27_bx, c27_by, n_tardis=3),
        f'<circle cx="{p_c27[0]:.1f}" cy="{p_c27[1]:.1f}" r="12" fill="#7c3aed" opacity="0.22"/>',
        f'<polygon points="{star_points(p_c27[0], p_c27[1], 9.5, 4.4)}" fill="#7c3aed" stroke="#fff" stroke-width="1.4"/>',
        f'<text x="{c27_bx+54:.1f}" y="{c27_by-8:.1f}" font-size="13" font-weight="800" fill="#5b21b6">v3.0 Cascade-27K (3-Brain L1)</text>',
        f'<text x="{c27_bx+54:.1f}" y="{c27_by+8:.1f}" font-size="11.8" font-weight="700" fill="#5b21b6">27.5 KB · 99.74% (26 err) · ~127 µs · 99.89% unan.</text>',
    ]

    lx, ly = ML + PW - 418, MT + PH - 166
    lines += [
        f'<rect x="{lx}" y="{ly}" width="402" height="152" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2" filter="url(#card-shadow)"/>',
        f'<polygon points="{star_points(lx+24, ly+24, 8, 3.8)}" fill="#0d9488"/>',
        f'<text x="{lx+42}" y="{ly+28}" font-size="12.5" font-weight="800" fill="#0f766e">v3.0 L1 Cascades (2 or 3 Tardigrades, Pure C99)</text>',
        f'<circle cx="{lx+24}" cy="{ly+50}" r="6" fill="#ea580c"/>',
        f'<text x="{lx+42}" y="{ly+54}" font-size="12" font-weight="600" fill="#334155">Tardigrade v2.0 Single / Cascade-23K (Pure C99)</text>',
        diamond((lx+24, ly+76), col="#0284c7", r=6),
        f'<text x="{lx+42}" y="{ly+80}" font-size="12" font-weight="600" fill="#334155">Classic Embedded / Logic Baselines (LeNet-5, TFLM, DiffLogic)</text>',
        f'<line x1="{lx+14}" y1="{ly+104}" x2="{lx+34}" y2="{ly+104}" stroke="#0f8a5f" stroke-width="2.6"/>',
        f'<text x="{lx+42}" y="{ly+108}" font-size="12" font-weight="600" fill="#334155">Zebra-MNIST (FP32)</text>',
        f'<line x1="{lx+14}" y1="{ly+130}" x2="{lx+34}" y2="{ly+130}" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="6,4"/>',
        f'<text x="{lx+42}" y="{ly+134}" font-size="12" font-weight="600" fill="#334155">Published SOTA Baselines (FP32, *single-model)</text>',
        f'<text x="{ML+PW/2:.1f}" y="{MT+PH+60}" text-anchor="middle" font-size="15" font-weight="800" fill="#0f172a">Learned Model Weights in Bytes (log scale)</text>',
        f'<text x="16" y="{MT+PH/2:.1f}" text-anchor="middle" font-size="14" font-weight="800" fill="#0f172a" transform="rotate(-90 16 {MT+PH/2:.1f})">MNIST Accuracy % (log error scale, errors / 10k)</text>',
        f'<text x="{ML}" y="{H-16}" font-size="11.5" fill="#64748b">Log-log plot: model size (1 KB = 1,000 B) vs. inverted error rate. ProtoNN (16–64 KB, ~95.9%–96.5%) sits below the 98.0% floor. *Published single-model accuracy.</text>',
        '</svg>',
    ]

    svg_path = OUT_DIR / "tardigrade_mnist_small_landscape.svg"
    png_path = OUT_DIR / "tardigrade_mnist_small_landscape.png"
    svg_path.write_text("\n".join(lines), encoding="utf-8")
    render_svg_chrome(svg_path, png_path, W, H)
    print(f"Rendered {png_path}")
    return png_path


if __name__ == "__main__":
    make_size_pareto_v3()
    make_landscape_v3()
