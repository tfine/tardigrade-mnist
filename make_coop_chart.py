#!/usr/bin/env python3
"""Generate 3-Tardigrade L1-Cache Cooperation SVG chart for tardigrade-mnist."""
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


def star_points(cx: float, cy: float, r_out: float, r_in: float) -> str:
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        r = r_out if i % 2 == 0 else r_in
        pts.append(f"{cx + r * math.cos(ang):.1f},{cy + r * math.sin(ang):.1f}")
    return " ".join(pts)


def make_coop_svg() -> Path:
    W, H = 1440, 740
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>text { font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Helvetica, Arial, sans-serif; }</style>',
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0284c7"/></marker>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        # Title & subtitle
        '<text x="56" y="46" font-size="24" font-weight="800" fill="#0f172a">3 Tardigrades in One 32 KiB L1 Cache: Cooperation, Size &amp; Timing</text>',
        '<text x="56" y="72" font-size="14.5" font-weight="500" fill="#475569">Pure (6.6 KB) + S1 (7.4 KB) + S2-k3 (16.0 KB) = 29.98 KB total learned weights · Measured on Apple M2 (1 core, B=1) &amp; MNIST 10k</text>',
    ]

    # =========================================================================
    # LEFT PANEL: Log-Size vs MNIST Accuracy (with 32 KiB L1d zone)
    # =========================================================================
    L_X, L_Y, L_W, L_H = 88, 110, 760, 520
    XMIN, XMAX = 4.5, 8000.0  # KB
    YMIN, YMAX = 99.52, 99.90
    sx = lambda kb: L_X + L_W * (math.log10(kb) - math.log10(XMIN)) / (math.log10(XMAX) - math.log10(XMIN))
    sy = lambda acc: L_Y + L_H * (1.0 - (acc - YMIN) / (YMAX - YMIN))

    # 32 KiB L1 cache shaded zone
    l1_x = sx(32.768)
    lines += [
        f'<rect x="{L_X}" y="{L_Y}" width="{l1_x - L_X:.1f}" height="{L_H}" fill="#eff6ff"/>',
        f'<line x1="{l1_x:.1f}" y1="{L_Y}" x2="{l1_x:.1f}" y2="{L_Y + L_H}" stroke="#2563eb" stroke-width="2" stroke-dasharray="6,5"/>',
        f'<text x="{L_X + 14:.1f}" y="{L_Y + 130}" font-size="13" font-weight="800" fill="#1d4ed8" text-anchor="start">32 KiB Phone L1 Cache Zone</text>',
        f'<text x="{L_X + 14:.1f}" y="{L_Y + 147}" font-size="11.5" font-weight="600" fill="#3b82f6" text-anchor="start">All 3 fit inside (29.98 KB)</text>',
    ]

    # Grid lines
    for kb, lbl in [(5, "5 KB"), (10, "10 KB"), (30, "30 KB"), (100, "100 KB"), (500, "500 KB"), (1000, "1 MB"), (3000, "3 MB")]:
        px = sx(kb)
        lines.append(f'<line x1="{px:.1f}" y1="{L_Y}" x2="{px:.1f}" y2="{L_Y + L_H}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{L_Y + L_H + 24}" font-size="12.5" font-weight="600" fill="#334155" text-anchor="middle">{lbl}</text>')
    for acc in [99.55, 99.60, 99.65, 99.70, 99.75, 99.80, 99.85, 99.90]:
        py = sy(acc)
        lines.append(f'<line x1="{L_X}" y1="{py:.1f}" x2="{L_X + L_W}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{L_X - 10}" y="{py + 4:.1f}" font-size="12.5" font-weight="600" fill="#334155" text-anchor="end">{acc:.2f}%</text>')

    lines += [
        f'<rect x="{L_X}" y="{L_Y}" width="{L_W}" height="{L_H}" fill="none" stroke="#94a3b8" stroke-width="1.4"/>',
        f'<text x="{L_X + L_W / 2:.1f}" y="{L_Y + L_H + 54}" font-size="14.5" font-weight="700" fill="#1e293b" text-anchor="middle">Learned Weights Size (KB, log scale)</text>',
        f'<text x="28" y="{L_Y + L_H / 2:.1f}" font-size="14.5" font-weight="700" fill="#1e293b" text-anchor="middle" transform="rotate(-90 28 {L_Y + L_H / 2:.1f})">MNIST Test Accuracy (%)</text>',
    ]

    # Baselines (red)
    baselines = [(647.3, 99.68, "Efficient-CapsNet", "647 KB · 99.68%"), (2238.1, 99.79, "An et al. (M5)", "2.24 MB · 99.79%*"), (3348.3, 99.83, "Byerly HVC", "3.35 MB · 99.83%*")]
    lines.append(f'<polyline points="{" ".join(f"{sx(x):.1f},{sy(y):.1f}" for x,y,_,_ in baselines)}" fill="none" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="8,6"/>')
    for x, y, nm, sub in baselines:
        lines.append(f'<rect x="{sx(x)-6:.1f}" y="{sy(y)-6:.1f}" width="12" height="12" fill="#dc2626" stroke="#fff" stroke-width="1.5" rx="1.5"/>')
    lines += [
        f'<text x="{sx(647.3):.1f}" y="{sy(99.68)+24:.1f}" font-size="12" font-weight="700" fill="#b91c1c" text-anchor="middle">Efficient-CapsNet</text>',
        f'<text x="{sx(647.3):.1f}" y="{sy(99.68)+39:.1f}" font-size="11" fill="#b91c1c" text-anchor="middle">647 KB · 99.68%</text>',
        f'<text x="{sx(2238.1)-12:.1f}" y="{sy(99.79)+18:.1f}" font-size="12" font-weight="700" fill="#b91c1c" text-anchor="end">An et al. (M5)</text>',
        f'<text x="{sx(2238.1)-12:.1f}" y="{sy(99.79)+33:.1f}" font-size="11" fill="#b91c1c" text-anchor="end">2.24 MB · 99.79%*</text>',
        f'<text x="{sx(3348.3)+12:.1f}" y="{sy(99.83)+2:.1f}" font-size="12" font-weight="700" fill="#b91c1c" text-anchor="start">Byerly HVC</text>',
        f'<text x="{sx(3348.3)+12:.1f}" y="{sy(99.83)+17:.1f}" font-size="11" fill="#b91c1c" text-anchor="start">3.35 MB · 99.83%*</text>',
    ]

    # Zebra (green)
    lines.append(f'<polyline points="{sx(58.0):.1f},{sy(99.69):.1f} {sx(3050.6):.1f},{sy(99.82):.1f}" fill="none" stroke="#059669" stroke-width="2.6"/>')
    lines.append(f'<circle cx="{sx(58.0):.1f}" cy="{sy(99.69):.1f}" r="7" fill="#059669" stroke="#fff" stroke-width="1.6"/>')
    lines.append(f'<circle cx="{sx(3050.6):.1f}" cy="{sy(99.82):.1f}" r="7" fill="#059669" stroke="#fff" stroke-width="1.6"/>')
    lines += [
        f'<text x="{sx(58.0)+10:.1f}" y="{sy(99.69)+18:.1f}" font-size="12" font-weight="700" fill="#047857">Zebra-v3 (58 KB · 99.69%)</text>',
        f'<text x="{sx(3050.6)-12:.1f}" y="{sy(99.82)-12:.1f}" font-size="12" font-weight="700" fill="#047857" text-anchor="end">Zebra-v5 (3.05 MB · 99.82%)</text>',
    ]

    # Tardigrade individual & cooperative points
    p_pure = (6.646, 99.56)
    p_s1 = (7.368, 99.68)
    p_cas = (23.334, 99.69)
    p_jury_all = (29.980, 99.71)
    p_jury_unan = (29.980, 99.87)

    # Vertical cooperative jump arrow (99.71% -> 99.87%)
    jx = sx(29.980)
    jy = sy(99.87)
    lines += [
        f'<line x1="{jx:.1f}" y1="{sy(99.71)-10:.1f}" x2="{jx:.1f}" y2="{jy+16:.1f}" stroke="#0284c7" stroke-width="2.4" stroke-dasharray="4,3" marker-end="url(#arr-blue)"/>',
        f'<polygon points="{sx(p_pure[0]):.1f},{sy(p_pure[1])-9:.1f} {sx(p_pure[0])+9:.1f},{sy(p_pure[1]):.1f} {sx(p_pure[0]):.1f},{sy(p_pure[1])+9:.1f} {sx(p_pure[0])-9:.1f},{sy(p_pure[1]):.1f}" fill="#2563eb" stroke="#fff" stroke-width="1.6"/>',
        f'<circle cx="{sx(p_s1[0]):.1f}" cy="{sy(p_s1[1]):.1f}" r="8" fill="#ea580c" stroke="#fff" stroke-width="1.6"/>',
        f'<circle cx="{sx(p_cas[0]):.1f}" cy="{sy(p_cas[1]):.1f}" r="7" fill="#f97316" stroke="#fff" stroke-width="1.6"/>',
        f'<circle cx="{jx:.1f}" cy="{sy(99.71):.1f}" r="8.5" fill="#0284c7" stroke="#fff" stroke-width="1.8"/>',
        f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="28" fill="#bae6fd" opacity="0.38"/>',
        f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="6" fill="#0284c7" stroke="#fff" stroke-width="1.6"/>',
        # Three tardigrades huddled at the 99.87% cooperative point (Pure=blue, S1=orange, S2=teal)
        tardigrade_svg(jx - 22, jy - 12, scale=0.48, body="#60a5fa", leg="#3b82f6", stroke="#1e3a8a", crease="#1d4ed8", hi="#dbeafe", snout="#93c5fd", shadow="#bfdbfe"),
        tardigrade_svg(jx + 14, jy - 14, scale=0.48, body="#38bdf8", leg="#0284c7", stroke="#0c4a6e", crease="#0369a1", hi="#e0f2fe", snout="#7dd3fc", shadow="#bae6fd"),
        tardigrade_svg(jx - 4, jy - 2, scale=0.52),
    ]

    lines += [
        f'<text x="{sx(p_pure[0])+14:.1f}" y="{sy(p_pure[1])+4:.1f}" font-size="12" font-weight="700" fill="#1d4ed8">Tardigrade-Pure (6.6 KB · 99.56%)</text>',
        f'<text x="{sx(p_s1[0]):.1f}" y="{sy(p_s1[1])+24:.1f}" font-size="12" font-weight="700" fill="#c2410c" text-anchor="start">Tardigrade S1 (7.4 KB · 99.68%)</text>',
        f'<text x="{sx(p_cas[0])-10:.1f}" y="{sy(p_cas[1])-14:.1f}" font-size="11.5" font-weight="700" fill="#c2410c" text-anchor="end">Cascade (23.3 KB · 99.69%)</text>',
        f'<text x="{jx-14:.1f}" y="{sy(99.71)-26:.1f}" font-size="12" font-weight="700" fill="#0369a1" text-anchor="end">3-Brain Jury All 10k</text>',
        f'<text x="{jx-14:.1f}" y="{sy(99.71)-11:.1f}" font-size="11.5" font-weight="600" fill="#0369a1" text-anchor="end">30.0 KB · 99.71% (29 err)</text>',
        f'<text x="{jx+36:.1f}" y="{sy(99.87)-2:.1f}" font-size="13.5" font-weight="800" fill="#0369a1">3-Brain Unanimous (99.42% cov)</text>',
        f'<text x="{jx+36:.1f}" y="{sy(99.87)+15:.1f}" font-size="12.5" font-weight="700" fill="#0284c7">99.87% (13 err) · 100× smaller than Zebra-v5</text>',
    ]

    # =========================================================================
    # RIGHT PANEL: Measured Single-Core Apple M2 B=1 Timings & Cooperation Card
    # =========================================================================
    R_X, R_Y, R_W, R_H = 888, 110, 504, 520
    lines += [
        f'<rect x="{R_X}" y="{R_Y}" width="{R_W}" height="{R_H}" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>',
        f'<text x="{R_X + 24}" y="{R_Y + 34}" font-size="17" font-weight="800" fill="#0f172a">Single-Core Apple M2 Timings (B=1)</text>',
        f'<text x="{R_X + 24}" y="{R_Y + 54}" font-size="12.5" fill="#475569">Measured latency per glyph &amp; cooperative resilience</text>',
    ]

    bars = [
        ("Tardigrade-S1 (C99+NEON)", 160.2, "160 µs (134 µs rested) · 7.4 KB", "#ea580c"),
        ("Cascade (S1 + 2.4% S2-k3)", 211.9, "~212 µs effective · 23.3 KB", "#f97316"),
        ("3× S1-class (all C99+NEON, 1c)", 440.0, "~402–480 µs (3c: ~134–160 µs)", "#059669"),
        ("Efficient-CapsNet (ref)", 914.4, "914 µs · 647 KB", "#94a3b8"),
        ("Tardigrade-Pure (PyTorch 1c)", 1010.0, "1,010 µs · 6.6 KB", "#2563eb"),
        ("An et al. M5 (ref)", 1122.7, "1,123 µs · 2.24 MB", "#94a3b8"),
        ("S2-k3 (C99+PyTorch 1c)", 2155.0, "2,155 µs · 16.0 KB", "#0284c7"),
        ("Byerly HVC (ref)", 2661.7, "2,662 µs · 3.35 MB", "#94a3b8"),
        ("3-Brain (unported PyTorch+C99)", 3325.2, "3,325 µs (Pure/S2 in PyTorch)", "#64748b"),
    ]
    max_us = 3500.0
    bw_max = R_W - 48
    by0 = R_Y + 78
    for idx, (label, us, val_txt, col) in enumerate(bars):
        y0 = by0 + idx * 36.5
        w = max(8.0, bw_max * (us / max_us))
        lines += [
            f'<text x="{R_X + 24}" y="{y0:.1f}" font-size="11.8" font-weight="700" fill="#1e293b">{label}</text>',
            f'<text x="{R_X + R_W - 24}" y="{y0:.1f}" font-size="11.3" font-weight="600" fill="#475569" text-anchor="end">{val_txt}</text>',
            f'<rect x="{R_X + 24}" y="{y0 + 5:.1f}" width="{bw_max}" height="11" rx="5.5" fill="#e2e8f0"/>',
            f'<rect x="{R_X + 24}" y="{y0 + 5:.1f}" width="{w:.1f}" height="11" rx="5.5" fill="{col}"/>',
        ]

    # Bottom highlight box in Right Panel
    box_y = R_Y + 416
    lines += [
        f'<rect x="{R_X + 20}" y="{box_y}" width="{R_W - 40}" height="86" rx="8" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.3"/>',
        f'<text x="{R_X + 34}" y="{box_y + 24}" font-size="13" font-weight="800" fill="#1e3a8a">Cooperative &amp; Adversarial Highlights (30.0 KB Jury)</text>',
        f'<text x="{R_X + 34}" y="{box_y + 45}" font-size="12" fill="#1e40af">• Unanimous (99.42%): 99.87% acc (13 errors / 9,942 digits)</text>',
        f'<text x="{R_X + 34}" y="{box_y + 63}" font-size="12" fill="#1e40af">• Hacked Brain (S1 poisoned to 0.03%): Jury holds 99.67%</text>',
        f'<text x="{R_X + 34}" y="{box_y + 81}" font-size="12" fill="#1e40af">• 10% Static Snow: 91.22% jury (98.10% unan.) vs 85.1%–89.7%</text>',
        # Footer
        f'<text x="{L_X}" y="{H - 22}" font-size="11.5" fill="#64748b">Decimal units (1 KB = 1,000 B). All 3 Tardigrade models (29,980 B) fit inside a 32 KiB L1d cache. *Published single-model accuracy; timings measured locally on Apple M2.</text>',
        '</svg>',
    ]

    out = OUT_DIR / "tardigrade_mnist_l1_cooperation.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = make_coop_svg()
    print(f"Saved {p}")
