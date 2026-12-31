#!/usr/bin/env python3
"""Generate 3-Tardigrade L1-Cache Cooperation SVG chart (Speed vs Accuracy + L1 Size) for tardigrade-mnist."""
from __future__ import annotations

import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def tardigrade_svg(cx: float, cy: float, scale: float = 1.0, body: str = "#fb923c", leg: str = "#f97316", stroke: str = "#9a3412", crease: str = "#c2410c", hi: str = "#ffedd5", snout: str = "#fdba74", shadow: str = "#fed7aa") -> str:
    """Cute minimalist vector tardigrade (water bear) centered near (cx, cy)."""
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
        '<text x="56" y="46" font-size="24" font-weight="800" fill="#0f172a">3 Tardigrades in One 32 KiB L1 Cache: Speed, Cooperation &amp; Size</text>',
        '<text x="56" y="72" font-size="14.5" font-weight="500" fill="#475569">Pure (6.6 KB) + S1 (7.4 KB) + S2-k3 (16.0 KB) = 29.98 KB total weights · Apple M2 B=1 latency &amp; MNIST 10k accuracy</text>',
    ]

    # =========================================================================
    # LEFT PANEL: Latency (us, log scale) vs MNIST Accuracy (%)
    # =========================================================================
    L_X, L_Y, L_W, L_H = 88, 110, 760, 520
    XMIN, XMAX = 85.0, 4200.0  # us
    YMIN, YMAX = 99.52, 99.90
    sx = lambda us: L_X + L_W * (math.log10(us) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN))
    sy = lambda acc: L_Y + L_H * (1.0 - (acc - YMIN) / (YMAX - YMIN))

    # Label-noise band
    lines += [
        f'<rect x="{L_X}" y="{L_Y}" width="{L_W}" height="{sy(99.85) - L_Y:.1f}" fill="#f1f5f9"/>',
        f'<line x1="{L_X}" y1="{sy(99.85):.1f}" x2="{L_X + L_W}" y2="{sy(99.85):.1f}" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,5"/>',
        f'<text x="{L_X + L_W - 12}" y="{sy(99.85) - 8:.1f}" font-size="12.5" font-weight="700" fill="#475569" text-anchor="end">MNIST label-noise ceiling (~15 mislabeled digits)</text>',
    ]

    # Grid lines
    for us, lbl in [(100, "100 µs"), (150, "150 µs"), (200, "200 µs"), (300, "300 µs"), (500, "500 µs"), (1000, "1 ms"), (2000, "2 ms"), (3000, "3 ms")]:
        px = sx(us)
        lines.append(f'<line x1="{px:.1f}" y1="{L_Y}" x2="{px:.1f}" y2="{L_Y + L_H}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{L_Y + L_H + 24}" font-size="12.5" font-weight="600" fill="#334155" text-anchor="middle">{lbl}</text>')
    for acc in [99.55, 99.60, 99.65, 99.70, 99.75, 99.80, 99.85, 99.90]:
        py = sy(acc)
        lines.append(f'<line x1="{L_X}" y1="{py:.1f}" x2="{L_X + L_W}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{L_X - 10}" y="{py + 4:.1f}" font-size="12.5" font-weight="600" fill="#334155" text-anchor="end">{acc:.2f}%</text>')

    lines += [
        f'<rect x="{L_X}" y="{L_Y}" width="{L_W}" height="{L_H}" fill="none" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<text x="{L_X + L_W / 2:.1f}" y="{L_Y + L_H + 54}" font-size="14.5" font-weight="700" fill="#1e293b" text-anchor="middle">Apple M2 Latency per Glyph (log scale, B=1)</text>',
        f'<text x="28" y="{L_Y + L_H / 2:.1f}" font-size="14.5" font-weight="700" fill="#1e293b" text-anchor="middle" transform="rotate(-90 28 {L_Y + L_H / 2:.1f})">MNIST Test Accuracy (%)</text>',
    ]

    # Baselines (red)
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

    # Zebra (green)
    lines.append(f'<polyline points="{sx(330.1):.1f},{sy(99.69):.1f} {sx(526.0):.1f},{sy(99.82):.1f}" fill="none" stroke="#059669" stroke-width="2.6"/>')
    lines.append(f'<circle cx="{sx(330.1):.1f}" cy="{sy(99.69):.1f}" r="7" fill="#059669" stroke="#fff" stroke-width="1.6"/>')
    lines.append(f'<circle cx="{sx(526.0):.1f}" cy="{sy(99.82):.1f}" r="7" fill="#059669" stroke="#fff" stroke-width="1.6"/>')
    lines += [
        f'<text x="{sx(330.1)+8:.1f}" y="{sy(99.69)+32:.1f}" font-size="12" font-weight="700" fill="#047857">Zebra-v3 (330 µs · 58 KB · 99.69%)</text>',
        f'<text x="{sx(526.0)+12:.1f}" y="{sy(99.82)+4:.1f}" font-size="12" font-weight="700" fill="#047857">Zebra-v5 (526 µs · 3.05 MB · 99.82%)</text>',
    ]

    # Singular Tardigrade examples
    pure_x, pure_y = sx(1010.0), sy(99.56)
    s2_x, s2_y = sx(2155.0), sy(99.62)
    cas_x, cas_y = sx(185.7), sy(99.69)
    lines += [
        # Pure (6.6 KB, 1010 us PyTorch 1c)
        f'<polygon points="{pure_x:.1f},{pure_y-8:.1f} {pure_x+8:.1f},{pure_y:.1f} {pure_x:.1f},{pure_y+8:.1f} {pure_x-8:.1f},{pure_y:.1f}" fill="#2563eb" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{pure_x-12:.1f}" y="{pure_y+4:.1f}" font-size="11.5" font-weight="700" fill="#1d4ed8" text-anchor="end">Tardigrade-Pure (6.6 KB · 1.01 ms PyTorch · 99.56%)</text>',
        # S2-k3 (16.0 KB, 2155 us C99+PyTorch 1c)
        f'<circle cx="{s2_x:.1f}" cy="{s2_y:.1f}" r="7" fill="#0284c7" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{s2_x:.1f}" y="{s2_y+21:.1f}" font-size="11.5" font-weight="700" fill="#0369a1" text-anchor="middle">Tardigrade-S2-k3 (16.0 KB · 2.16 ms PyTorch · 99.62%)</text>',
        # Cascade (23.3 KB, ~186 us effective)
        f'<circle cx="{cas_x:.1f}" cy="{cas_y:.1f}" r="7" fill="#f97316" stroke="#fff" stroke-width="1.6"/>',
        f'<text x="{cas_x+10:.1f}" y="{cas_y-10:.1f}" font-size="11.5" font-weight="700" fill="#c2410c">Cascade (23.3 KB · ~186 µs · 99.69%)</text>',
    ]

    # Tardigrade points:
    # 1. Single S1 (134 us, 99.68%)
    # 2. 3x S1-class C99+NEON on 1 core (402 us, 99.87% unanimous)
    # 3. 3x S1-class C99+NEON on 3 cores parallel (134 us, 99.87% unanimous)
    s1_x, s1_y = sx(134.0), sy(99.68)
    t3_1c_x, t3_1c_y = sx(402.0), sy(99.87)
    t3_3c_x, t3_3c_y = sx(134.0), sy(99.87)

    # Dashed connector from 3-core (134 us) <-> 1-core (402 us) and S1 (134 us, 99.68%) -> 3x (134 us, 99.87%)
    lines += [
        f'<line x1="{s1_x:.1f}" y1="{s1_y-10:.1f}" x2="{t3_3c_x:.1f}" y2="{t3_3c_y+20:.1f}" stroke="#ea580c" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#arr-orange)"/>',
        f'<line x1="{t3_3c_x+32:.1f}" y1="{t3_3c_y:.1f}" x2="{t3_1c_x-32:.1f}" y2="{t3_1c_y:.1f}" stroke="#0284c7" stroke-width="2.2" stroke-dasharray="5,4" marker-start="url(#arr-blue)" marker-end="url(#arr-blue)"/>',
        # S1 dot
        f'<circle cx="{s1_x:.1f}" cy="{s1_y:.1f}" r="8.5" fill="#ea580c" stroke="#fff" stroke-width="1.8"/>',
        f'<text x="{s1_x:.1f}" y="{s1_y+24:.1f}" font-size="12" font-weight="800" fill="#c2410c" text-anchor="middle">Tardigrade-S1 (1 core)</text>',
        f'<text x="{s1_x:.1f}" y="{s1_y+39:.1f}" font-size="11" font-weight="600" fill="#9a3412" text-anchor="middle">134 µs · 7.4 KB · 99.68%</text>',
        # 3-tardigrade mascot cluster at 1-core sequential (402 us, 99.87%)
        f'<circle cx="{t3_1c_x:.1f}" cy="{t3_1c_y:.1f}" r="28" fill="#bae6fd" opacity="0.4"/>',
        f'<circle cx="{t3_1c_x:.1f}" cy="{t3_1c_y:.1f}" r="6" fill="#0284c7" stroke="#fff" stroke-width="1.6"/>',
        tardigrade_svg(t3_1c_x - 20, t3_1c_y - 12, scale=0.46, body="#60a5fa", leg="#3b82f6", stroke="#1e3a8a", crease="#1d4ed8", hi="#dbeafe", snout="#93c5fd", shadow="#bfdbfe"),
        tardigrade_svg(t3_1c_x + 14, t3_1c_y - 14, scale=0.46, body="#38bdf8", leg="#0284c7", stroke="#0c4a6e", crease="#0369a1", hi="#e0f2fe", snout="#7dd3fc", shadow="#bae6fd"),
        tardigrade_svg(t3_1c_x - 3, t3_1c_y - 2, scale=0.50),
        f'<text x="{t3_1c_x+34:.1f}" y="{t3_1c_y-14:.1f}" font-size="12.5" font-weight="800" fill="#0369a1">3× C99+NEON (1 core)</text>',
        f'<text x="{t3_1c_x+34:.1f}" y="{t3_1c_y+2:.1f}" font-size="11.5" font-weight="700" fill="#0284c7">~402 µs · 99.87% unanimous</text>',
        # 3-tardigrade mascot cluster at 3-core parallel (134 us, 99.87%)
        f'<circle cx="{t3_3c_x:.1f}" cy="{t3_3c_y:.1f}" r="28" fill="#bae6fd" opacity="0.4"/>',
        f'<circle cx="{t3_3c_x:.1f}" cy="{t3_3c_y:.1f}" r="6" fill="#0284c7" stroke="#fff" stroke-width="1.6"/>',
        tardigrade_svg(t3_3c_x - 20, t3_3c_y - 12, scale=0.46, body="#60a5fa", leg="#3b82f6", stroke="#1e3a8a", crease="#1d4ed8", hi="#dbeafe", snout="#93c5fd", shadow="#bfdbfe"),
        tardigrade_svg(t3_3c_x + 14, t3_3c_y - 14, scale=0.46, body="#38bdf8", leg="#0284c7", stroke="#0c4a6e", crease="#0369a1", hi="#e0f2fe", snout="#7dd3fc", shadow="#bae6fd"),
        tardigrade_svg(t3_3c_x - 3, t3_3c_y - 2, scale=0.50),
        f'<text x="{t3_3c_x+14:.1f}" y="{t3_3c_y+26:.1f}" font-size="12" font-weight="800" fill="#0369a1">3 cores parallel: ~134 µs</text>',
        f'<text x="{t3_3c_x+14:.1f}" y="{t3_3c_y+41:.1f}" font-size="11" font-weight="600" fill="#0284c7">7,460 unanimous juries/sec</text>',
    ]

    # =========================================================================
    # RIGHT PANEL: 32 KiB L1 Cache Size Budget & Cooperation Highlights
    # =========================================================================
    R_X, R_Y, R_W, R_H = 888, 110, 504, 520
    lines += [
        f'<rect x="{R_X}" y="{R_Y}" width="{R_W}" height="{R_H}" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>',
        f'<text x="{R_X + 24}" y="{R_Y + 34}" font-size="17" font-weight="800" fill="#0f172a">32 KiB Phone L1 Cache Budget</text>',
        f'<text x="{R_X + 24}" y="{R_Y + 54}" font-size="12.5" fill="#475569">All 3 Tardigrades fit on the CPU’s tiny L1 desk simultaneously</text>',
    ]

    size_bars = [
        ("Tardigrade-Pure (0 B C99)", 6.646, "6.6 KB · 99.56%", "#2563eb"),
        ("Tardigrade-S1 (INT4)", 7.368, "7.4 KB · 99.68%", "#ea580c"),
        ("Tardigrade-S2-k3 (Zero-Pool)", 15.966, "16.0 KB · 99.62%", "#0284c7"),
        ("All 3 Tardigrades Combined", 29.980, "29.98 KB (&lt; 32 KiB L1d!)", "#059669"),
        ("32 KiB Phone L1d Ceiling", 32.768, "32.8 KB cache boundary", "#f59e0b"),
        ("Zebra-v3 Stage-1 (ref)", 58.024, "58.0 KB (spills 32 KiB L1d)", "#94a3b8"),
        ("Efficient-CapsNet (ref)", 647.296, "647 KB (20× L1d)", "#94a3b8"),
        ("Zebra-v5 / Byerly HVC (ref)", 3348.288, "3.05–3.35 MB (100× L1d)", "#94a3b8"),
    ]
    bw_max = R_W - 48
    by0 = R_Y + 80
    # Log-scale bar width from 1 KB to 4,000 KB so both 6.6 KB and 3.35 MB read cleanly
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
        f'<rect x="{R_X + 20}" y="{box_y}" width="{R_W - 40}" height="90" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.3"/>',
        f'<text x="{R_X + 34}" y="{box_y + 23}" font-size="13" font-weight="800" fill="#1e3a8a">Cooperative &amp; Adversarial Highlights (29.98 KB Jury)</text>',
        f'<text x="{R_X + 34}" y="{box_y + 43}" font-size="12" fill="#1e40af">• Unanimous (99.42%): 99.87% acc (13 errors / 9,942 digits)</text>',
        f'<text x="{R_X + 34}" y="{box_y + 61}" font-size="12" fill="#1e40af">• Hacked Brain (S1 poisoned to 0.03%): Jury holds 99.67%</text>',
        f'<text x="{R_X + 34}" y="{box_y + 79}" font-size="12" fill="#1e40af">• 10% Static Snow: 91.22% jury (98.10% unan.) vs 85.1%–89.7%</text>',
        f'<text x="{L_X}" y="{H - 22}" font-size="11.5" fill="#64748b">Decimal units (1 KB = 1,000 B). 3× C99+NEON latency extrapolated from rested S1 (134 µs/glyph on M2). *Published single-model accuracy.</text>',
        '</svg>',
    ]

    out = OUT_DIR / "tardigrade_mnist_l1_cooperation.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = make_coop_svg()
    print(f"Saved {p}")
