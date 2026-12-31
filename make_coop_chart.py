#!/usr/bin/env python3
"""Generate 3-Tardigrade L1-Cache Pure-C99 Cooperation SVG chart for tardigrade-mnist v2.0."""
from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tardigrade_svg(cx: float, cy: float, scale: float = 1.0, body: str = "#fb923c", leg: str = "#f97316", stroke: str = "#9a3412", crease: str = "#c2410c", hi: str = "#ffedd5", snout: str = "#fdba74", shadow: str = "#fed7aa") -> str:
    """Minimalist vector tardigrade (water bear) centered near (cx, cy)."""
    return f'''<g transform="translate({cx:.1f},{cy:.1f}) scale({scale:.3f})">
  <ellipse cx="0" cy="24" rx="34" ry="5.5" fill="{shadow}" opacity="0.55"/>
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


def make_coop_svg() -> Path:
    W, H = 1440, 740
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif; }</style>',
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0284c7"/></marker>',
        '  <marker id="arr-orange" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#ea580c"/></marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="56" y="46" font-size="24" font-weight="800" fill="#0f172a">3 Pure-C99 Tardigrades in One 32 KiB L1 Cache: Speed, Cooperation &amp; Size (v2.0)</text>',
        '<text x="56" y="72" font-size="14.5" font-weight="500" fill="#475569">Pure (7.0 KB) + S1 (7.4 KB) + S2-c0k5 (15.7 KB) = 30.10 KB total weights · 52.1 KB standalone C99 engine (zero PyTorch)</text>',
    ]

    # LEFT PANEL: Latency (us, log scale) vs MNIST Accuracy (%)
    L_X, L_Y, L_W, L_H = 88, 110, 760, 520
    XMIN, XMAX = 85.0, 4200.0
    YMIN, YMAX = 99.55, 99.91
    sx = lambda us: L_X + L_W * (math.log10(us) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN))
    sy = lambda acc: L_Y + L_H * (1.0 - (acc - YMIN) / (YMAX - YMIN))

    lines += [
        f'<rect x="{L_X}" y="{L_Y}" width="{L_W}" height="{sy(99.85) - L_Y:.1f}" fill="#f1f5f9"/>',
        f'<line x1="{L_X}" y1="{sy(99.85):.1f}" x2="{L_X + L_W}" y2="{sy(99.85):.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,5"/>',
        f'<text x="{L_X + 12}" y="{sy(99.85) - 8:.1f}" font-size="12.5" font-weight="700" fill="#475569" text-anchor="start">MNIST label-noise ceiling (~15 mislabeled digits)</text>',
    ]

    for us, lbl in [(100, "100 µs"), (150, "150 µs"), (200, "200 µs"), (300, "300 µs"), (500, "500 µs"), (1000, "1 ms"), (2000, "2 ms"), (3000, "3 ms")]:
        px = sx(us)
        lines.append(f'<line x1="{px:.1f}" y1="{L_Y}" x2="{px:.1f}" y2="{L_Y + L_H}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{L_Y + L_H + 24}" font-size="12.5" font-weight="600" fill="#334155" text-anchor="middle">{lbl}</text>')
    for acc in [99.60, 99.65, 99.70, 99.75, 99.80, 99.85, 99.90]:
        py = sy(acc)
        lines.append(f'<line x1="{L_X}" y1="{py:.1f}" x2="{L_X + L_W}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{L_X - 10}" y="{py + 4:.1f}" font-size="12.5" font-weight="600" fill="#334155" text-anchor="end">{acc:.2f}%</text>')

    lines += [
        f'<rect x="{L_X}" y="{L_Y}" width="{L_W}" height="{L_H}" fill="none" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<text x="{L_X + L_W / 2:.1f}" y="{L_Y + L_H + 54}" font-size="14.5" font-weight="700" fill="#1e293b" text-anchor="middle">Apple M2 Latency per Glyph (log scale, B=1, 100% Pure C99 for Tardigrade)</text>',
        f'<text x="28" y="{L_Y + L_H / 2:.1f}" font-size="14.5" font-weight="700" fill="#1e293b" text-anchor="middle" transform="rotate(-90 28 {L_Y + L_H / 2:.1f})">MNIST Test Accuracy (%)</text>',
    ]

    baselines = [(914.4, 99.68), (1122.7, 99.79), (2661.7, 99.83)]
    lines.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y in baselines)}" fill="none" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="8,6"/>')
    for x, y in baselines:
        lines.append(f'<rect x="{sx(x)-6:.1f}" y="{sy(y)-6:.1f}" width="12" height="12" fill="#dc2626" stroke="#fff" stroke-width="1.5" rx="1.5"/>')
    lines += [
        f'<text x="{sx(914.4)+12:.1f}" y="{sy(99.68)+2:.1f}" font-size="12" font-weight="700" fill="#b91c1c" text-anchor="start">Efficient-CapsNet</text>',
        f'<text x="{sx(914.4)+12:.1f}" y="{sy(99.68)+17:.1f}" font-size="11" fill="#b91c1c" text-anchor="start">914 µs · 647 KB · 99.68%</text>',
        f'<text x="{sx(1122.7)+12:.1f}" y="{sy(99.79)+12:.1f}" font-size="12" font-weight="700" fill="#b91c1c">An et al. (M5)</text>',
        f'<text x="{sx(1122.7)+12:.1f}" y="{sy(99.79)+27:.1f}" font-size="11" fill="#b91c1c">1.12 ms · 2.24 MB · 99.79%*</text>',
        f'<text x="{sx(2661.7)+8:.1f}" y="{sy(99.83)-26:.1f}" font-size="12" font-weight="700" fill="#b91c1c" text-anchor="end">Byerly HVC</text>',
        f'<text x="{sx(2661.7)+8:.1f}" y="{sy(99.83)-11:.1f}" font-size="11" fill="#b91c1c" text-anchor="end">2.66 ms · 3.35 MB · 99.83%*</text>',
    ]

    lines.append(f'<polyline points="{sx(330.1):.1f},{sy(99.69):.1f} {sx(526.0):.1f},{sy(99.82):.1f}" fill="none" stroke="#059669" stroke-width="2.6"/>')
    lines.append(f'<circle cx="{sx(330.1):.1f}" cy="{sy(99.69):.1f}" r="7" fill="#059669" stroke="#fff" stroke-width="1.6"/>')
    lines.append(f'<circle cx="{sx(526.0):.1f}" cy="{sy(99.82):.1f}" r="7" fill="#059669" stroke="#fff" stroke-width="1.6"/>')
    lines += [
        f'<text x="{sx(330.1)+10:.1f}" y="{sy(99.69)+4:.1f}" font-size="11.8" font-weight="700" fill="#047857">Zebra-v3 (58 KB)</text>',
        f'<text x="{sx(330.1)+10:.1f}" y="{sy(99.69)+18:.1f}" font-size="11.2" font-weight="600" fill="#047857">330 µs · 99.69%</text>',
        f'<text x="{sx(526.0)+12:.1f}" y="{sy(99.82)+4:.1f}" font-size="12" font-weight="700" fill="#047857">Zebra-v5 (526 µs · 3.05 MB · 99.82%)</text>',
    ]

    # v2.0 Pure-C99 individual models & Cascade-23K
    pure_x, pure_y = sx(123.2), sy(99.63)
    s1_x, s1_y = sx(115.7), sy(99.68)
    cas_x, cas_y = sx(135.3), sy(99.71)   # mean effective B=1 (117.7 us median)
    s2_x, s2_y = sx(429.2), sy(99.63)
    jury_all_x, jury_all_y = sx(668.1), sy(99.72)  # 123.2 + 115.7 + 429.2 = 668.1 us 1-core all 3
    jury_3c_x, jury_3c_y = sx(429.2), sy(99.88)    # 3-core parallel bounded by S2 (429 us), 99.88% unanimous
    jury_1c_x, jury_1c_y = sx(668.1), sy(99.88)    # 1-core sequential (668 us), 99.88% unanimous

    lines += [
        # Pure (7.0 KB, 123.2 us Pure C99, 99.63%)
        f'<polygon points="{pure_x:.1f},{pure_y-8:.1f} {pure_x+8:.1f},{pure_y:.1f} {pure_x:.1f},{pure_y+8:.1f} {pure_x-8:.1f},{pure_y:.1f}" fill="#2563eb" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{pure_x+12:.1f}" y="{pure_y+2:.1f}" font-size="11.5" font-weight="800" fill="#1d4ed8">Tardigrade-Pure (0 B frontend)</text>',
        f'<text x="{pure_x+12:.1f}" y="{pure_y+16:.1f}" font-size="11.0" font-weight="600" fill="#1d4ed8">7.0 KB · 123 µs C99 · 99.63%</text>',
        # S2-c0k5 (15.7 KB, 429.2 us Pure C99, 99.63%)
        f'<circle cx="{s2_x:.1f}" cy="{s2_y:.1f}" r="6.8" fill="#0284c7" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{s2_x+11:.1f}" y="{s2_y+4:.1f}" font-size="11.5" font-weight="700" fill="#0369a1">S2-c0k5 (15.7 KB · 429 µs C99 · 99.63%)</text>',
        # S1 (7.4 KB, 115.7 us Pure C99, 99.68%)
        f'<circle cx="{s1_x:.1f}" cy="{s1_y:.1f}" r="8" fill="#ea580c" stroke="#fff" stroke-width="1.8"/>',
        f'<text x="{s1_x+12:.1f}" y="{s1_y+1:.1f}" font-size="11.8" font-weight="800" fill="#c2410c">S1 (7.4 KB · 99.68%)</text>',
        f'<text x="{s1_x+12:.1f}" y="{s1_y+15:.1f}" font-size="11.0" font-weight="600" fill="#c2410c">116 µs Pure C99</text>',
        # Cascade-23K (23.1 KB, 118 us med / 135 us mean C99, 99.71%)
        f'<circle cx="{cas_x:.1f}" cy="{cas_y:.1f}" r="8.5" fill="#d97706" stroke="#fff" stroke-width="1.8"/>',
        f'<text x="{cas_x+12:.1f}" y="{cas_y-14:.1f}" font-size="12" font-weight="800" fill="#b45309">Cascade-23K (23.1 KB · 99.71%)</text>',
        f'<text x="{cas_x+12:.1f}" y="{cas_y+1:.1f}" font-size="11" font-weight="700" fill="#b45309">118 µs med / 135 µs mean C99</text>',
        # 3-Brain Jury (100% coverage fused log-odds: 99.72% at 668 us 1-core)
        f'<circle cx="{jury_all_x:.1f}" cy="{jury_all_y:.1f}" r="7.2" fill="#0284c7" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{jury_all_x:.1f}" y="{jury_all_y+19:.1f}" font-size="11.5" font-weight="800" fill="#0369a1" text-anchor="middle">3-Brain Jury</text>',
        f'<text x="{jury_all_x:.1f}" y="{jury_all_y+32:.1f}" font-size="11.0" font-weight="600" fill="#0369a1" text-anchor="middle">99.72% (all 10k)</text>',
        # Connectors to unanimous jury points
        f'<line x1="{jury_all_x:.1f}" y1="{jury_all_y-10:.1f}" x2="{jury_1c_x:.1f}" y2="{jury_1c_y+22:.1f}" stroke="#0284c7" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arr-blue)"/>',
        f'<line x1="{jury_3c_x+30:.1f}" y1="{jury_3c_y:.1f}" x2="{jury_1c_x-30:.1f}" y2="{jury_1c_y:.1f}" stroke="#0284c7" stroke-width="2.0" stroke-dasharray="5,4" marker-start="url(#arr-blue)" marker-end="url(#arr-blue)"/>',
        # 3-tardigrade cluster at 3-core parallel (~429 us, 99.88% unanimous)
        f'<circle cx="{jury_3c_x:.1f}" cy="{jury_3c_y:.1f}" r="26" fill="#bae6fd" opacity="0.4"/>',
        tardigrade_svg(jury_3c_x - 18, jury_3c_y - 11, scale=0.43, body="#60a5fa", leg="#3b82f6", stroke="#1e3a8a", crease="#1d4ed8", hi="#dbeafe", snout="#93c5fd", shadow="#bfdbfe"),
        tardigrade_svg(jury_3c_x + 13, jury_3c_y - 13, scale=0.43, body="#38bdf8", leg="#0284c7", stroke="#0c4a6e", crease="#0369a1", hi="#e0f2fe", snout="#7dd3fc", shadow="#bae6fd"),
        tardigrade_svg(jury_3c_x - 3, jury_3c_y - 2, scale=0.47),
        f'<text x="{jury_3c_x-32:.1f}" y="{jury_3c_y-6:.1f}" font-size="12" font-weight="800" fill="#0369a1" text-anchor="end">3 cores C99: ~429 µs</text>',
        f'<text x="{jury_3c_x-32:.1f}" y="{jury_3c_y+10:.1f}" font-size="11.2" font-weight="700" fill="#0284c7" text-anchor="end">99.88% unanimous (12 err)</text>',
        # 3-tardigrade cluster at 1-core sequential (668 us, 99.88% unanimous)
        f'<circle cx="{jury_1c_x:.1f}" cy="{jury_1c_y:.1f}" r="26" fill="#bae6fd" opacity="0.4"/>',
        tardigrade_svg(jury_1c_x - 18, jury_1c_y - 11, scale=0.43, body="#60a5fa", leg="#3b82f6", stroke="#1e3a8a", crease="#1d4ed8", hi="#dbeafe", snout="#93c5fd", shadow="#bfdbfe"),
        tardigrade_svg(jury_1c_x + 13, jury_1c_y - 13, scale=0.43, body="#38bdf8", leg="#0284c7", stroke="#0c4a6e", crease="#0369a1", hi="#e0f2fe", snout="#7dd3fc", shadow="#bae6fd"),
        tardigrade_svg(jury_1c_x - 3, jury_1c_y - 2, scale=0.47),
        f'<text x="{jury_1c_x+32:.1f}" y="{jury_1c_y-6:.1f}" font-size="12" font-weight="800" fill="#0369a1">1 core C99: 668 µs</text>',
        f'<text x="{jury_1c_x+32:.1f}" y="{jury_1c_y+10:.1f}" font-size="11.2" font-weight="700" fill="#0284c7">99.88% on 99.49% agreed</text>',
    ]

    # RIGHT PANEL: 32 KiB L1 Cache Size Budget & Cooperation Highlights
    R_X, R_Y, R_W, R_H = 888, 110, 504, 520
    lines += [
        f'<rect x="{R_X}" y="{R_Y}" width="{R_W}" height="{R_H}" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>',
        f'<text x="{R_X + 24}" y="{R_Y + 34}" font-size="17" font-weight="800" fill="#0f172a">32 KiB Phone L1 Cache Budget</text>',
        f'<text x="{R_X + 24}" y="{R_Y + 54}" font-size="12.5" fill="#475569">All 3 C99 brains fit simultaneously inside one 32 KiB L1d cache</text>',
    ]

    size_bars = [
        ("Tardigrade-Pure (0 B frontend)", 6.986, "7.0 KB · 99.63%", "#2563eb"),
        ("Tardigrade-S1 (INT4)", 7.368, "7.4 KB · 99.68%", "#ea580c"),
        ("Tardigrade-S2-c0k5 (Zero-Pool)", 15.748, "15.7 KB · 99.63%", "#0284c7"),
        ("All 3 Tardigrades Combined", 30.102, "30.10 KB (&lt; 32 KiB L1d!)", "#059669"),
        ("32 KiB Phone L1d Ceiling", 32.768, "32.8 KB cache boundary", "#f59e0b"),
        ("Zebra-v3 Stage-1 (ref)", 58.024, "58.0 KB (spills 32 KiB L1d)", "#94a3b8"),
        ("Efficient-CapsNet (ref)", 647.296, "647 KB (20× L1d)", "#94a3b8"),
        ("Zebra-v5 / Byerly HVC (ref)", 3348.288, "3.05–3.35 MB (100× L1d)", "#94a3b8"),
    ]
    bw_max = R_W - 48
    by0 = R_Y + 80
    bar_w = lambda kb: max(12.0, bw_max * (math.log10(kb) - math.log10(2.0)) / (math.log10(4500.0) - math.log10(2.0)))

    for idx, (label, kb, val_txt, col) in enumerate(size_bars):
        y0 = by0 + idx * 40
        w = bar_w(kb)
        lines += [
            f'<text x="{R_X + 24}" y="{y0}" font-size="12" font-weight="700" fill="#1e293b">{label}</text>',
            f'<text x="{R_X + R_W - 24}" y="{y0}" font-size="11.5" font-weight="600" fill="#475569" text-anchor="end">{val_txt}</text>',
            f'<rect x="{R_X + 24}" y="{y0 + 6}" width="{bw_max}" height="11" rx="5.5" fill="#e2e8f0"/>',
            f'<rect x="{R_X + 24}" y="{y0 + 6}" width="{w:.1f}" height="11" rx="5.5" fill="{col}"/>',
        ]

    box_y = R_Y + 412
    lines += [
        f'<rect x="{R_X + 20}" y="{box_y}" width="{R_W - 40}" height="92" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.3"/>',
        f'<text x="{R_X + 34}" y="{box_y + 22}" font-size="13" font-weight="800" fill="#1e3a8a">Cooperative &amp; Adversarial Highlights (30.10 KB C99 Jury)</text>',
        f'<text x="{R_X + 34}" y="{box_y + 42}" font-size="12" fill="#1e40af">• Unanimous (99.49%): 99.88% acc (12 errors / 9,949 digits)</text>',
        f'<text x="{R_X + 34}" y="{box_y + 60}" font-size="12" fill="#1e40af">• Hacked Brain (S1 poisoned to 0.00%): Jury holds 99.68%</text>',
        f'<text x="{R_X + 34}" y="{box_y + 78}" font-size="12" fill="#1e40af">• 10% Static Snow: 95.66% jury (99.35% unan.) · Dim Ink: 98.22%</text>',
        f'<text x="{L_X}" y="{H - 22}" font-size="11.5" fill="#64748b">Decimal units (1 KB = 1,000 B). All Tardigrade v2.0 latencies measured directly in native C99 (zero PyTorch). *Published single-model accuracy.</text>',
        '</svg>',
    ]

    out = OUT_DIR / "tardigrade_mnist_l1_cooperation.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = make_coop_svg()
    print(f"Saved {p}")
