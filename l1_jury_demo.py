#!/usr/bin/env python3
"""
3-Tardigrade 30 KB Jury Demo & Self-Contained Offline Browser Playground Generator.

Evaluates all 10,000 official MNIST digits in native C99 across clean, corrupted,
and sabotaged-peer scenarios, and generates `l1_jury_showcase.html` — a jargon-free,
self-contained interactive web page embedding the exact 30,102 bytes of 4-bit weights
so any visitor or journalist can draw digits live offline in their browser.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import json
from pathlib import Path

import numpy as np

from verify import SPECS_PURE, SPECS_S1, SPECS_S2_K5, compile_runtime, load_mnist_test_np, unpack_c99

HERE = Path(__file__).resolve().parent


def infer_all_3_c99(
    lib: ctypes.CDLL,
    ar_pure: np.ndarray,
    ar_s1: np.ndarray,
    ar_s2: np.ndarray,
    x_np: np.ndarray,
) -> dict[str, np.ndarray]:
    fp = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    n = x_np.shape[0]
    lg_p = np.zeros((n, 10), dtype=np.float32)
    lg_1 = np.zeros((n, 10), dtype=np.float32)
    lg_2 = np.zeros((n, 10), dtype=np.float32)
    st = np.zeros(n, dtype=np.int32)
    lib.tg_infer_pure_batch_c99(x_np.ctypes.data_as(fp), n, 1, ar_pure.ctypes.data_as(fp), lg_p.ctypes.data_as(fp))
    lib.tg_infer_s1_batch_c99(x_np.ctypes.data_as(fp), n, 19, 0.80, 2, ar_s1.ctypes.data_as(fp), lg_1.ctypes.data_as(fp), st.ctypes.data_as(i32p))
    lib.tg_infer_s2_batch_c99(x_np.ctypes.data_as(fp), n, 0, 5, 0.85, 0, ar_s2.ctypes.data_as(fp), lg_2.ctypes.data_as(fp), st.ctypes.data_as(i32p))
    return {"pure": lg_p, "s1": lg_1, "s2": lg_2}


def log_softmax(logits: np.ndarray) -> np.ndarray:
    mx = logits.max(axis=1, keepdims=True)
    shifted = logits - mx
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def jury_stats(preds_list: list[np.ndarray], lps_list: list[np.ndarray], y: np.ndarray) -> dict:
    n = len(y)
    stacked = np.stack(preds_list, axis=0)
    unanimous = np.all(stacked == stacked[0:1], axis=0)
    unanimous_n = int(unanimous.sum())
    unanimous_err = int((stacked[0][unanimous] != y[unanimous]).sum())

    fused_lp = sum(lps_list) / float(len(lps_list))
    fused_pred = fused_lp.argmax(axis=1)
    fused_err = int((fused_pred != y).sum())

    vote_pred = np.zeros(n, dtype=np.int64)
    for i in range(n):
        counts = np.bincount(stacked[:, i], minlength=10)
        mx = counts.max()
        winners = np.where(counts == mx)[0]
        vote_pred[i] = int(winners[0]) if (len(winners) == 1 and mx >= 2) else int(fused_pred[i])
    vote_err = int((vote_pred != y).sum())

    return {
        "n": n,
        "unanimous_count": unanimous_n,
        "unanimous_pct": round(100.0 * unanimous_n / n, 2),
        "unanimous_errors": unanimous_err,
        "unanimous_acc_pct": round(100.0 * (1.0 - unanimous_err / max(1, unanimous_n)), 4),
        "disagreed_count": n - unanimous_n,
        "vote_all_errors": vote_err,
        "vote_all_acc_pct": round(100.0 * (1.0 - vote_err / n), 2),
        "fused_logodds_errors": fused_err,
        "fused_logodds_acc_pct": round(100.0 * (1.0 - fused_err / n), 2),
    }


def make_corruptions(x_np: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    imgs = x_np.reshape(-1, 28, 28).copy()
    n = imgs.shape[0]
    out = {}

    sp = imgs.copy()
    mask = rng.random(sp.shape) < 0.10
    vals = rng.integers(0, 2, size=sp.shape).astype(np.float32)
    sp[mask] = vals[mask]
    out["salt_pepper_10pct"] = np.ascontiguousarray(sp.reshape(n, 784), dtype=np.float32)

    hole = imgs.copy()
    rs = rng.integers(6, 17, size=n)
    cs = rng.integers(6, 17, size=n)
    for i in range(n):
        hole[i, rs[i] : rs[i] + 6, cs[i] : cs[i] + 6] = 0.0
    out["occluded_6x6_hole"] = np.ascontiguousarray(hole.reshape(n, 784), dtype=np.float32)

    out["dim_ink_25pct"] = np.ascontiguousarray(np.clip(imgs * 0.25 + 0.05, 0.0, 1.0).reshape(n, 784), dtype=np.float32)

    sh = np.zeros_like(imgs)
    sh[:, 2:, 2:] = imgs[:, :-2, :-2]
    out["shifted_2px"] = np.ascontiguousarray(sh.reshape(n, 784), dtype=np.float32)
    return out


def build_html(summary: dict, b64_weights: dict[str, str], out_path: Path) -> None:
    embedded_data = json.dumps(summary)
    embedded_b64 = json.dumps(b64_weights)

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Tardigrade-MNIST: Try Three Tiny 30 KB AI Brains Live on Your Device</title>
<style>
  :root {
    --bg: #0b1020; --card: #131b31; --card2: #192442; --text: #f1f5f9;
    --muted: #9eb0d2; --accent: #38bdf8; --green: #34d399; --amber: #fbbf24;
    --red: #fb7185; --border: rgba(255,255,255,0.11);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at 50% 0%, #172554 0%, var(--bg) 58%);
    color: var(--text); line-height: 1.55;
  }
  .wrap { max-width: 1020px; margin: 0 auto; padding: 28px 18px 68px; }
  .local-bar {
    display: inline-flex; flex-wrap: wrap; align-items: center; gap: 10px;
    padding: 7px 14px; border-radius: 999px; background: rgba(52,211,153,0.13);
    border: 1px solid rgba(52,211,153,0.35); color: #a7f3d0; font-size: 13px; font-weight: 600;
  }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); }
  h1 { font-size: clamp(26px, 4.2vw, 40px); line-height: 1.15; margin: 14px 0 10px; letter-spacing: -0.02em; }
  .lead { font-size: 17px; color: var(--muted); max-width: 800px; margin: 0 0 24px; }
  .lead strong { color: var(--text); }

  .playground {
    display: grid; grid-template-columns: 320px 1fr; gap: 22px;
    background: var(--card); border: 1px solid var(--border); border-radius: 20px; padding: 22px;
    box-shadow: 0 18px 40px rgba(0,0,0,0.32);
  }
  @media (max-width: 780px) { .playground { grid-template-columns: 1fr; } }

  .pad-col { display: flex; flex-direction: column; align-items: center; gap: 12px; }
  .pad-title { font-size: 14px; font-weight: 700; color: var(--accent); text-transform: uppercase; letter-spacing: 0.05em; align-self: flex-start; }
  canvas#draw-pad {
    width: 266px; height: 266px; background: #050811; border: 2px solid rgba(56,189,248,0.45);
    border-radius: 16px; cursor: crosshair; touch-action: none; box-shadow: inset 0 0 24px rgba(0,0,0,0.7);
  }
  .pad-hint { font-size: 12.5px; color: var(--muted); text-align: center; margin: 0; }
  .preset-grid { display: flex; flex-wrap: wrap; gap: 7px; width: 100%; justify-content: center; }
  button {
    cursor: pointer; border: 1px solid var(--border); background: var(--card2); color: var(--text);
    padding: 7px 11px; border-radius: 9px; font-weight: 600; font-size: 12.5px; transition: all 0.14s ease;
  }
  button:hover { border-color: var(--accent); background: rgba(56,189,248,0.16); }
  button.active { background: rgba(56,189,248,0.22); border-color: var(--accent); color: var(--accent); }
  button.warn-btn { border-color: rgba(251,191,36,0.38); color: #fde68a; }
  button.danger-toggle {
    width: 100%; padding: 10px 14px; font-size: 13.5px; border-radius: 11px;
    border-color: rgba(251,113,133,0.45); background: rgba(251,113,133,0.11); color: #fecdd3;
  }
  button.danger-toggle.active {
    background: rgba(251,113,133,0.28); border-color: var(--red); color: #fff;
    box-shadow: 0 0 16px rgba(251,113,133,0.28);
  }

  .verdict-col { display: flex; flex-direction: column; justify-content: space-between; gap: 16px; }
  .verdict-banner {
    border-radius: 15px; padding: 18px 20px; border: 1px solid var(--border);
    background: var(--card2); display: flex; align-items: center; justify-content: space-between; gap: 16px;
  }
  .verdict-banner.good { border-color: rgba(52,211,153,0.5); background: rgba(16,185,129,0.12); }
  .verdict-banner.split { border-color: rgba(251,191,36,0.55); background: rgba(245,158,11,0.13); }
  .verdict-banner.refuse { border-color: rgba(251,113,133,0.55); background: rgba(244,63,94,0.13); }
  .big-digit {
    font-size: 54px; font-weight: 900; line-height: 1; min-width: 68px; text-align: center;
    padding: 10px 14px; border-radius: 14px; background: rgba(0,0,0,0.28);
  }
  .verdict-title { font-size: 19px; font-weight: 800; margin: 0 0 4px; }
  .verdict-sub { font-size: 13.8px; color: var(--muted); margin: 0; }

  .brains-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  @media (max-width: 620px) { .brains-grid { grid-template-columns: 1fr; } }
  .brain-card {
    background: var(--card2); border: 1px solid var(--border); border-radius: 14px; padding: 14px;
    display: flex; flex-direction: column; gap: 6px; position: relative;
  }
  .brain-card.sabotaged { border-color: var(--red); background: rgba(244,63,94,0.14); }
  .brain-role { font-size: 13.5px; font-weight: 800; color: var(--text); }
  .brain-desc { font-size: 12px; color: var(--muted); min-height: 34px; }
  .brain-ans-row { display: flex; align-items: baseline; justify-content: space-between; margin-top: 4px; }
  .brain-ans { font-size: 30px; font-weight: 900; }
  .brain-size { font-size: 11.5px; color: var(--muted); font-weight: 600; }

  .green { color: var(--green); } .amber { color: var(--amber); } .red { color: var(--red); } .blue { color: var(--accent); }

  h2 { font-size: 22px; margin: 38px 0 8px; }
  p.sec-sub { color: var(--muted); margin: 0 0 16px; font-size: 15px; }
  .grid { display: grid; gap: 16px; }
  .g3 { grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }
  .g2 { grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px; }
  .stat-num { font-size: 32px; font-weight: 800; line-height: 1.1; margin: 6px 0; }
  .stat-lbl { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; font-weight: 700; }

  .sample-btn-card {
    background: var(--card2); border: 1px solid var(--border); border-radius: 14px; padding: 14px;
    display: flex; gap: 14px; align-items: center; cursor: pointer; transition: border-color 0.14s ease;
  }
  .sample-btn-card:hover { border-color: var(--accent); }
  canvas.mini-glyph { width: 64px; height: 64px; image-rendering: pixelated; border-radius: 10px; background: #000; border: 1px solid var(--border); flex-shrink: 0; }

  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 700; font-size: 12px; text-transform: uppercase; }
</style>
</head>
<body>
<div class="wrap">
  <div class="local-bar" id="local-bar">
    <span class="dot"></span>
    <span id="offline-msg">Running directly on your own device • 0 bytes sent to the cloud (works even with Wi-Fi turned off!)</span>
  </div>

  <h1>Three Tiny AI Brains Working as a Team</h1>
  <p class="lead">
    Most AI relies on one giant black-box model that guesses confidently even when it shouldn’t.
    Inside this single web page live <strong>three distinct, microscopic AI brains (30 KB total — smaller than one emoji image file)</strong>.
    Draw any digit below to watch them vote, catch mistakes, and refuse blank or smudged inputs live on your screen.
  </p>

  <!-- INTERACTIVE LIVE PLAYGROUND -->
  <div class="playground">
    <div class="pad-col">
      <div class="pad-title">1. Draw Any Digit (0–9)</div>
      <canvas id="draw-pad" width="280" height="280"></canvas>
      <p class="pad-hint">Use your mouse or finger — or tap a quick test:</p>
      <div class="preset-grid">
        <button onclick="loadPreset('neat7')">Neat "7"</button>
        <button onclick="loadPreset('tricky2')">Sloppy "2"</button>
        <button onclick="loadPreset('split')">Messy "3"</button>
        <button onclick="addStaticSnow()">+ TV Static</button>
        <button class="warn-btn" onclick="clearPad()">Blank Page</button>
        <button class="warn-btn" onclick="fillInkBlot()">Ink Smudge</button>
      </div>
    </div>

    <div class="verdict-col">
      <div>
        <div class="pad-title" style="margin-bottom:10px;">2. Live 3-Brain Jury Verdict</div>
        <div class="verdict-banner" id="verdict-banner">
          <div>
            <div class="verdict-title" id="verdict-title">Initializing...</div>
            <p class="verdict-sub" id="verdict-sub">Unpacking 30,102 bytes of AI memory inside your browser.</p>
          </div>
          <div class="big-digit" id="verdict-digit">—</div>
        </div>
      </div>

      <div class="brains-grid">
        <div class="brain-card" id="card-b1">
          <div class="brain-role">Brain 1: Quick Glance</div>
          <div class="brain-desc">Reads the raw picture directly without straightening it.</div>
          <div class="brain-ans-row">
            <span class="brain-ans blue" id="ans-b1">—</span>
            <span class="brain-size">7.0 KB</span>
          </div>
        </div>
        <div class="brain-card" id="card-b2">
          <div class="brain-role" id="title-b2">Brain 2: Shape &amp; Tilt</div>
          <div class="brain-desc" id="desc-b2">Straightens slanted handwriting and measures stroke shape.</div>
          <div class="brain-ans-row">
            <span class="brain-ans green" id="ans-b2">—</span>
            <span class="brain-size">7.4 KB</span>
          </div>
        </div>
        <div class="brain-card" id="card-b3">
          <div class="brain-role">Brain 3: Loop &amp; Detail</div>
          <div class="brain-desc">Inspects enclosed holes (like inside 8 or 0) and sharp corners.</div>
          <div class="brain-ans-row">
            <span class="brain-ans blue" id="ans-b3">—</span>
            <span class="brain-size">15.7 KB</span>
          </div>
        </div>
      </div>

      <div>
        <button id="btn-sabotage" class="danger-toggle" onclick="toggleSabotage()">
          3. Stress Test: Click to Sabotage Brain #2 on Purpose (Currently Healthy)
        </button>
      </div>
    </div>
  </div>

  <!-- REAL HANDWRITING EXAMPLES -->
  <h2>Tap a Real Test Digit Where Tiny Brains Rescue Each Other</h2>
  <p class="sec-sub">Click any real handwritten digit from the official 10,000-digit test set to load it into the live reader above.</p>
  <div id="samples-grid" class="grid g2"></div>

  <!-- PLAIN-ENGLISH 10,000-DIGIT SCORECARD -->
  <h2>What Happens Across All 10,000 Test Digits?</h2>
  <p class="sec-sub">Why three tiny cooperating brains (30 KB total) are safer and more trustworthy than a single black-box guesser.</p>
  <div class="grid g3">
    <div class="card">
      <div class="stat-lbl">When All 3 Brains Agree (99.5% of digits)</div>
      <div class="stat-num green" id="stat-unan">—</div>
      <div id="stat-unan-sub" style="font-size:13.5px;color:var(--muted);">—</div>
    </div>
    <div class="card">
      <div class="stat-lbl">If 1 Brain Is Completely Sabotaged</div>
      <div class="stat-num amber" id="stat-byz">—</div>
      <div style="font-size:13.5px;color:var(--muted);">A solo sabotaged model drops to <strong id="stat-hack" class="red">—</strong>, while the 3-brain team outvotes it.</div>
    </div>
    <div class="card">
      <div class="stat-lbl">Total Size of All 3 Brains</div>
      <div class="stat-num blue">30.1 KB</div>
      <div style="font-size:13.5px;color:var(--muted);">Smaller than a single emoji file — fits inside a phone chip's fastest 32 KB pocket memory.</div>
    </div>
  </div>

  <h2>How the Team Handles Damaged or Messy Writing</h2>
  <p class="sec-sub">Tested across 10,000 digits per damage type — without ever training on these corruptions.</p>
  <div class="card">
    <table>
      <thead>
        <tr>
          <th>Type of Messy Input</th>
          <th>Brain 1 (7 KB)</th>
          <th>Brain 2 (7 KB)</th>
          <th>Brain 3 (16 KB)</th>
          <th>3-Brain Team</th>
          <th>When All 3 Agree</th>
        </tr>
      </thead>
      <tbody id="corr-tbody"></tbody>
    </table>
  </div>
</div>

<script>
const DATA = """ + embedded_data + """;
const WEIGHTS_B64 = """ + embedded_b64 + """;

// ============================================================================
// Exact Local Browser AI Engine (Unpacks the real 30,102 bytes of 4-bit brains)
// ============================================================================
const NF4 = new Float32Array([
  -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
  -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
  0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
  0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
]);
const KG1_0 = [6.2767028809e-2, 2.4468566477e-1, 3.8509467244e-1, 2.4468566477e-1, 6.2767028809e-2];
const KG1_1 = [-1.1386311054e-1, -2.2193714976e-1, 0.0, 2.2193714976e-1, 1.1386311054e-1];
const KG1_2 = [1.4962284267e-1, -2.0633582026e-2, -3.4929224849e-1, -2.0633582026e-2, 1.4962284267e-1];
const KG2_0 = [2.7630548924e-2, 6.6282242537e-2, 1.2383153290e-1, 1.8017381430e-1, 2.0416368544e-1, 1.8017381430e-1, 1.2383153290e-1, 6.6282242537e-2, 2.7630548924e-2];
const KG2_1 = [-2.7630548924e-2, -4.9711681902e-2, -6.1915766448e-2, -4.5043453574e-2, 0.0, 4.5043453574e-2, 6.1915766448e-2, 4.9711681902e-2, 2.7630548924e-2];
const KG2_2 = [2.0722910762e-2, 2.0713200793e-2, 0.0, -3.3782590181e-2, -5.1040921360e-2, -3.3782590181e-2, 0.0, 2.0713200793e-2, 2.0722910762e-2];

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function fp16(h) {
  const s = (h & 0x8000) ? -1.0 : 1.0, e = (h >> 10) & 0x1f, m = h & 0x03ff;
  if (e === 0) return m === 0 ? s * 0.0 : s * Math.pow(2, -14) * (m / 1024.0);
  if (e === 31) return m === 0 ? s * Infinity : NaN;
  return s * Math.pow(2, e - 15) * (1.0 + m / 1024.0);
}

function unpackBlob(buf, specs) {
  const magic = String.fromCharCode(...buf.subarray(0, 8));
  const isInt4 = magic === "TGI4R002", isNf32 = magic === "TGN4G032", isNf64 = magic === "TGN4G064";
  if (!isInt4 && !isNf32 && !isNf64) throw new Error("Tampered weight header");
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const hdrParams = dv.getUint32(8, true), hdrBytes = dv.getUint32(12, true);
  if (hdrBytes !== buf.length) throw new Error("Truncated weight file");
  const gs = isNf64 ? 64 : 32;
  let pos = 16, tot = 0;
  const T = {};
  for (const [name, kind, rows, cols] of specs) {
    const nEl = rows * cols, out = new Float32Array(nEl);
    if (kind === 1) {
      for (let i = 0; i < nEl; i++) {
        const v = fp16(dv.getUint16(pos + i * 2, true));
        if (!Number.isFinite(v)) throw new Error("Corrupted FP16");
        out[i] = v;
      }
      pos += nEl * 2;
    } else if (isInt4) {
      const nb = (nEl + 1) >> 1, scB = pos, pkB = pos + rows * 2;
      for (let r = 0; r < rows; r++) {
        const sc = Math.fround(fp16(dv.getUint16(scB + r * 2, true)));
        if (!Number.isFinite(sc)) throw new Error("Corrupted scale");
        for (let c = 0; c < cols; c++) {
          const idx = r * cols + c, b = buf[pkB + (idx >> 1)];
          const nib = (idx & 1) ? ((b >> 4) & 0x0f) : (b & 0x0f);
          out[idx] = Math.fround((nib - 8) * sc);
        }
      }
      pos += rows * 2 + nb;
    } else {
      const ng = Math.floor((nEl + gs - 1) / gs), nb = (nEl + 1) >> 1, scB = pos, pkB = pos + ng * 2;
      for (let i = 0; i < nEl; i++) {
        let sc = Math.fround(fp16(dv.getUint16(scB + Math.floor(i / gs) * 2, true)));
        if (!Number.isFinite(sc)) throw new Error("Corrupted scale");
        if (sc < 1e-7) sc = 1e-7;
        const b = buf[pkB + (i >> 1)], nib = (i & 1) ? ((b >> 4) & 0x0f) : (b & 0x0f);
        out[i] = Math.fround(NF4[nib] * sc);
      }
      pos += ng * 2 + nb;
    }
    T[name] = out; tot += nEl;
  }
  if (pos !== buf.length || tot !== hdrParams) throw new Error("Weight size mismatch");
  return T;
}

// Exact 28x28 parameter-free geometry extraction matching tardigrade_c99.c
function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
function minmod(a, b) { return (a * b <= 0) ? 0.0 : (Math.abs(a) < Math.abs(b) ? a : b); }
function px0(img, r, c) { return (r < 0 || r >= 28 || c < 0 || c >= 28) ? 0.0 : img[r * 28 + c]; }

function sampleBicubic(img, rf, cf) {
  if (rf < -1.0 || rf > 28.0 || cf < -1.0 || cf > 28.0) return 0.0;
  const r0 = Math.floor(rf), c0 = Math.floor(cf), tr = rf - r0, tc = cf - c0;
  const tr2 = tr * tr, tr3 = tr2 * tr, tc2 = tc * tc, tc3 = tc2 * tc;
  const wr = [-0.5*tr + tr2 - 0.5*tr3, 1.0 - 2.5*tr2 + 1.5*tr3, 0.5*tr + 2.0*tr2 - 1.5*tr3, -0.5*tr2 + 0.5*tr3];
  const wc = [-0.5*tc + tc2 - 0.5*tc3, 1.0 - 2.5*tc2 + 1.5*tc3, 0.5*tc + 2.0*tc2 - 1.5*tc3, -0.5*tc2 + 0.5*tc3];
  let acc = 0.0;
  for (let dr = -1; dr <= 2; dr++) {
    const rr = r0 + dr;
    if (rr < 0 || rr >= 28) continue;
    let ra = 0.0;
    for (let dc = -1; dc <= 2; dc++) ra += wc[dc + 1] * px0(img, rr, c0 + dc);
    acc += wr[dr + 1] * ra;
  }
  return clamp(acc, 0.0, 1.0);
}

function convRows(inp, k, rad) {
  const out = new Float32Array(784);
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      let s = 0.0;
      for (let d = -rad; d <= rad; d++) {
        const cc = c + d;
        if (cc >= 0 && cc < 28) s += inp[r * 28 + cc] * k[d + rad];
      }
      out[r * 28 + c] = s;
    }
  }
  return out;
}

function convCols(inp, k, rad) {
  const out = new Float32Array(784);
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      let s = 0.0;
      for (let d = -rad; d <= rad; d++) {
        const rr = r + d;
        if (rr >= 0 && rr < 28) s += inp[rr * 28 + c] * k[d + rad];
      }
      out[r * 28 + c] = s;
    }
  }
  return out;
}

function edt1d(f, d, n) {
  const v = new Int32Array(28), z = new Float32Array(29);
  let k = 0; v[0] = 0; z[0] = -1e20; z[1] = 1e20;
  for (let q = 1; q < n; q++) {
    const fq = f[q] + q * q;
    while (true) {
      const vk = v[k], s = (fq - (f[vk] + vk * vk)) / (2 * (q - vk));
      if (s <= z[k]) {
        if (--k < 0) { k = 0; v[0] = q; z[0] = -1e20; z[1] = 1e20; break; }
      } else {
        ++k; v[k] = q; z[k] = s; z[k + 1] = 1e20; break;
      }
    }
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const diff = q - v[k];
    d[q] = diff * diff + f[v[k]];
  }
}

function edt2d(mask) {
  const INF = 1e6, tmp = new Float32Array(784), out = new Float32Array(784);
  const fin = new Float32Array(28), fout = new Float32Array(28);
  for (let c = 0; c < 28; c++) {
    let anyZero = false;
    for (let r = 0; r < 28; r++) { const m = mask[r * 28 + c]; fin[r] = m ? INF : 0.0; if (m === 0) anyZero = true; }
    if (!anyZero) { for (let r = 0; r < 28; r++) tmp[r * 28 + c] = INF; }
    else { edt1d(fin, fout, 28); for (let r = 0; r < 28; r++) tmp[r * 28 + c] = fout[r]; }
  }
  for (let r = 0; r < 28; r++) {
    edt1d(tmp.subarray(r * 28, r * 28 + 28), fout, 28);
    for (let c = 0; c < 28; c++) {
      const d2 = fout[c];
      out[r * 28 + c] = (d2 > 0.0 && d2 < 1e5) ? Math.sqrt(d2) : 0.0;
    }
  }
  return out;
}

function dialHomology(canon) {
  const head = new Int16Array(256).fill(-1), next = new Int16Array(784).fill(-1);
  const settled = new Uint8Array(784), B = new Float32Array(784);
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      const idx = r * 28 + c;
      if (r === 0 || r === 27 || c === 0 || c === 27) {
        const v = clamp(canon[idx], 0.0, 1.0), bk = Math.floor(v * 255.0 + 0.5);
        B[idx] = v; next[idx] = head[bk]; head[bk] = idx;
      } else B[idx] = 2.0;
    }
  }
  const dr4 = [-1, 1, 0, 0], dc4 = [0, 0, -1, 1];
  for (let bk = 0; bk < 256; bk++) {
    while (head[bk] !== -1) {
      const u = head[bk]; head[bk] = next[u];
      if (settled[u]) continue;
      settled[u] = 1;
      const ur = Math.floor(u / 28), uc = u % 28, bu = B[u];
      for (let d = 0; d < 4; d++) {
        const vr = ur + dr4[d], vc = uc + dc4[d];
        if (vr < 0 || vr >= 28 || vc < 0 || vc >= 28) continue;
        const v = vr * 28 + vc;
        if (settled[v]) continue;
        const cand = Math.max(bu, clamp(canon[v], 0.0, 1.0));
        if (cand + 1e-7 < B[v]) {
          B[v] = cand;
          const nbk = clamp(Math.floor(cand * 255.0 + 0.5), bk, 255);
          next[v] = head[nbk]; head[nbk] = v;
        }
      }
    }
  }
  const hole = new Float32Array(784);
  for (let r = 1; r < 27; r++) {
    for (let c = 1; c < 27; c++) {
      const i = r * 28 + c, nb = Math.min(B[i - 28], B[i + 28], B[i - 1], B[i + 1]);
      const cand = Math.max(nb, canon[i]);
      if (cand < B[i]) B[i] = cand;
    }
  }
  for (let i = 0; i < 784; i++) hole[i] = Math.max(0.0, B[i] - canon[i]);
  return hole;
}

function extractGeometry(raw784, deskewStrength, canonMode, includeHomology) {
  const src = new Float32Array(784);
  let vmax = 0.0, vmin = 1e9;
  for (let i = 0; i < 784; i++) {
    let v = raw784[i];
    if (!Number.isFinite(v)) return { status: 2 };
    if (v < 0.0) v = 0.0;
    src[i] = v;
    if (v > vmax) vmax = v;
    if (v < vmin) vmin = v;
  }
  if (vmax < 1e-4) return { status: 3 }; // Blank canvas!
  if (vmin >= 0.95 * vmax && vmax >= 0.95) return { status: 4 }; // Solid saturated smudge!
  for (let i = 0; i < 784; i++) src[i] /= vmax;

  const invHalf = 2.0 / 27.0;
  let m00 = 0, mx = 0, my = 0;
  for (let r = 0; r < 28; r++) {
    const y = r * invHalf - 1.0;
    for (let c = 0; c < 28; c++) {
      const v = src[r * 28 + c];
      if (v > 0) { m00 += v; mx += v * (c * invHalf - 1.0); my += v * y; }
    }
  }
  if (m00 < 1e-4) m00 = 1e-4;
  const cx = mx / m00, cy = my / m00;
  let mu20 = 0, mu11 = 0, mu02 = 0, mb = 0, mxb = 0, myb = 0;
  for (let r = 0; r < 28; r++) {
    const y = r * invHalf - 1.0, dy = y - cy;
    for (let c = 0; c < 28; c++) {
      const v = src[r * 28 + c];
      if (v <= 0) continue;
      const x = c * invHalf - 1.0, dx = x - cx;
      mu20 += v * dx * dx; mu11 += v * dx * dy; mu02 += v * dy * dy;
      if (y > cy - 0.05) { mb += v; mxb += v * x; myb += v * y; }
    }
  }
  mu20 /= m00; mu11 /= m00; mu02 /= m00;
  let botShear = 0.0;
  if (mb > 1e-3) {
    const cxb = mxb / mb, cyb = myb / mb;
    let b11 = 0, b02 = 0;
    for (let r = 0; r < 28; r++) {
      const y = r * invHalf - 1.0;
      if (y <= cy - 0.05) continue;
      const dyb = y - cyb;
      for (let c = 0; c < 28; c++) {
        const v = src[r * 28 + c];
        if (v > 0) { const dxb = (c * invHalf - 1.0) - cxb; b11 += v * dxb * dyb; b02 += v * dyb * dyb; }
      }
    }
    botShear = clamp((b11 / mb) / ((b02 / mb) + 2e-3), -0.85, 0.85);
  }
  const rawShear = clamp(mu11 / (mu02 + 2e-3), -0.85, 0.85);
  let effRawShear = rawShear;
  if (canonMode === 2) {
    if (rawShear > 0) effRawShear = minmod(rawShear, botShear);
    else if (botShear > 0.05) effRawShear = 0.0;
  }
  const shear = canonMode === 1 ? 0.0 : effRawShear * deskewStrength;
  const mu20d = Math.max(1e-4, mu20 - 2.0 * shear * mu11 + shear * shear * mu02);
  const stdX = Math.sqrt(mu20d), stdY = Math.sqrt(Math.max(1e-4, mu02));
  const scale = canonMode === 1 ? 1.0 : clamp(Math.max(stdX, stdY) / 0.40, 0.35, 2.40);
  const ecx = canonMode === 1 ? 0.0 : cx, ecy = canonMode === 1 ? 0.0 : cy;

  const canon = new Float32Array(784);
  if (canonMode === 1) canon.set(src);
  else {
    let cmax = 0.0;
    for (let r = 0; r < 28; r++) {
      const ry = r * invHalf - 1.0, syPx = (ecy + scale * ry + 1.0) * 13.5, sxBase = ecx + scale * shear * ry;
      for (let c = 0; c < 28; c++) {
        const v = sampleBicubic(src, syPx, (sxBase + scale * (c * invHalf - 1.0) + 1.0) * 13.5);
        canon[r * 28 + c] = v;
        if (v > cmax) cmax = v;
      }
    }
    if (cmax > 1e-4) for (let i = 0; i < 784; i++) canon[i] /= cmax;
  }

  const rn = new Float32Array(784), rs = new Float32Array(784), rw = new Float32Array(784), re = new Float32Array(784);
  const rnw = new Float32Array(784), rse = new Float32Array(784), rne = new Float32Array(784), rsw = new Float32Array(784);
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      const i = r * 28 + c, v = canon[i];
      rn[i] = (r > 0 && rn[i - 28] > v) ? rn[i - 28] : v;
      rw[i] = (c > 0 && rw[i - 1] > v) ? rw[i - 1] : v;
      rnw[i] = (r > 0 && c > 0 && rnw[i - 29] > v) ? rnw[i - 29] : v;
    }
    for (let c = 27; c >= 0; c--) {
      const i = r * 28 + c, v = canon[i];
      re[i] = (c < 27 && re[i + 1] > v) ? re[i + 1] : v;
      rne[i] = (r > 0 && c < 27 && rne[i - 27] > v) ? rne[i - 27] : v;
    }
  }
  for (let r = 27; r >= 0; r--) {
    for (let c = 27; c >= 0; c--) {
      const i = r * 28 + c, v = canon[i];
      rs[i] = (r < 27 && rs[i + 28] > v) ? rs[i + 28] : v;
      rse[i] = (r < 27 && c < 27 && rse[i + 29] > v) ? rse[i + 29] : v;
    }
    for (let c = 0; c < 28; c++) {
      const i = r * 28 + c, v = canon[i];
      rsw[i] = (r < 27 && c > 0 && rsw[i + 27] > v) ? rsw[i + 27] : v;
    }
  }

  const fields = new Float32Array(20 * 784);
  let loopSum = 0, loopTop = 0, loopBot = 0;
  for (let r = 0; r < 28; r++) {
    const y = r * invHalf - 1.0;
    for (let c = 0; c < 28; c++) {
      const i = r * 28 + c, v = canon[i], bg = 1.0 - v;
      const arr = [rn[i], rs[i], rw[i], re[i], rnw[i], rse[i], rne[i], rsw[i]];
      let m1 = 1e9, m2 = 1e9, rsum = 0;
      for (let k = 0; k < 8; k++) { const a = arr[k]; rsum += a; if (a < m1) { m2 = m1; m1 = a; } else if (a < m2) m2 = a; }
      const l7 = bg * m2;
      fields[0 * 784 + i] = v; fields[1 * 784 + i] = bg * m1; fields[2 * 784 + i] = l7; fields[3 * 784 + i] = bg * rsum * 0.125;
      fields[4 * 784 + i] = bg * (1.0 - arr[0]) * Math.min(arr[1], arr[2], arr[3]);
      fields[5 * 784 + i] = bg * (1.0 - arr[1]) * Math.min(arr[0], arr[2], arr[3]);
      fields[6 * 784 + i] = bg * (1.0 - arr[3]) * Math.min(arr[0], arr[1], arr[2]);
      fields[7 * 784 + i] = bg * (1.0 - arr[2]) * Math.min(arr[0], arr[1], arr[3]);
      loopSum += l7; if (y < 0.05) loopTop += l7; if (y > -0.05) loopBot += l7;
    }
  }

  const t0 = convRows(canon, KG1_0, 2), t1 = convRows(canon, KG1_1, 2), t2 = convRows(canon, KG1_2, 2);
  const ix = convCols(t1, KG1_0, 2), iy = convCols(t0, KG1_1, 2), ixx = convCols(t2, KG1_0, 2), ixy = convCols(t1, KG1_1, 2), iyy = convCols(t0, KG1_2, 2);
  const rd1 = new Float32Array(784), dt1 = new Float32Array(784), oc1 = new Float32Array(784), os1 = new Float32Array(784), cv1 = new Float32Array(784);
  let r1Max = 1e-3, gMax = 1e-3;
  for (let i = 0; i < 784; i++) {
    const gx = ix[i], gy = iy[i], fxx = ixx[i], fxy = ixy[i], fyy = iyy[i];
    const tr = fxx + fyy, df = fxx - fyy, disc = Math.sqrt(df * df + 4 * fxy * fxy + 1e-8);
    const l1 = 0.5 * (tr - disc), l2 = 0.5 * (tr + disc), rd = Math.max(0.0, -l1);
    rd1[i] = rd; dt1[i] = l1 * l2; oc1[i] = rd * (df / disc); os1[i] = rd * (2 * fxy / disc);
    const g2 = gx * gx + gy * gy, gm = Math.sqrt(g2 + 1e-12), den = g2 + 0.02;
    const num = gx * gx * fyy - 2 * gx * gy * fxy + gy * gy * fxx;
    cv1[i] = Math.tanh((num / (den * Math.sqrt(den))) * 0.5) * Math.sqrt((g2 + 1e-12) / (g2 + 0.015));
    if (rd > r1Max) r1Max = rd;
    if (gm > gMax) gMax = gm;
  }
  const ir1 = 1.0 / r1Max, ig = 1.0 / gMax, tir1Sq = 2.0 * ir1 * ir1;
  for (let i = 0; i < 784; i++) {
    fields[8 * 784 + i] = rd1[i] * ir1; fields[9 * 784 + i] = Math.tanh(dt1[i] * tir1Sq);
    fields[10 * 784 + i] = oc1[i] * ir1; fields[11 * 784 + i] = os1[i] * ir1;
    fields[12 * 784 + i] = ix[i] * ig; fields[13 * 784 + i] = iy[i] * ig; fields[14 * 784 + i] = cv1[i] * 0.7;
  }

  const u0 = convRows(canon, KG2_0, 4), u1 = convRows(canon, KG2_1, 4), u2 = convRows(canon, KG2_2, 4);
  const jxx = convCols(u2, KG2_0, 4), jxy = convCols(u1, KG2_1, 4), jyy = convCols(u0, KG2_2, 4);
  const rd2 = new Float32Array(784);
  let r2Max = 1e-3;
  for (let i = 0; i < 784; i++) {
    const tr = jxx[i] + jyy[i], df = jxx[i] - jyy[i], disc = Math.sqrt(df * df + 4 * jxy[i] * jxy[i] + 1e-8);
    const rd = Math.max(0.0, 0.5 * (disc - tr));
    rd2[i] = rd; if (rd > r2Max) r2Max = rd;
  }
  for (let i = 0; i < 784; i++) fields[15 * 784 + i] = rd2[i] / r2Max;

  let holeMass = 0, holePeak = 0, holeTop = 0, holeBot = 0, holeMy = 0, holeMy2 = 0, holeCnt = 0;
  if (includeHomology) {
    const hole = dialHomology(canon);
    fields.set(hole, 16 * 784);
    for (let r = 0; r < 28; r++) {
      const y = r * invHalf - 1.0;
      for (let c = 0; c < 28; c++) {
        const hv = hole[r * 28 + c];
        if (hv > 1e-4) {
          holeMass += hv; if (hv > holePeak) holePeak = hv;
          if (y < 0) holeTop += hv; else holeBot += hv;
          holeMy += hv * y; holeMy2 += hv * y * y;
        }
        if (hv > 0.18 && r >= 2 && r < 26 && c >= 2 && c < 26) {
          let isMax = true;
          for (let dr = -2; dr <= 2 && isMax; dr++) {
            for (let dc = -2; dc <= 2; dc++) {
              if (dr === 0 && dc === 0) continue;
              const nh = hole[(r + dr) * 28 + (c + dc)];
              if (nh > hv || (nh === hv && (dr < 0 || (dr === 0 && dc < 0)))) { isMax = false; break; }
            }
          }
          if (isMax) holeCnt++;
        }
      }
    }
  }
  const holeCy = holeMass > 1e-3 ? holeMy / holeMass : 0.0;
  const holeSepY = Math.sqrt(Math.max(0.0, holeMass > 1e-3 ? (holeMy2 / holeMass - holeCy * holeCy) : 0.0));

  const fgM = new Uint8Array(784), bgM = new Uint8Array(784);
  for (let i = 0; i < 784; i++) { const fg = canon[i] >= 0.28 ? 1 : 0; fgM[i] = fg; bgM[i] = 1 - fg; }
  const eFg = edt2d(fgM), eBg = edt2d(bgM);
  let rNum = 0, rDen = 0, rMax = 0;
  for (let i = 0; i < 784; i++) {
    const df = eFg[i], rwv = fields[8 * 784 + i];
    if (df > rMax) rMax = df;
    if (df > 0 && rwv > 0.35) { rNum += df * rwv; rDen += rwv; }
  }
  const rStroke = Math.max(1.0, rDen > 1e-3 ? (rNum / rDen) : (rMax > 0.5 ? rMax : 1.0));
  for (let i = 0; i < 784; i++) {
    fields[17 * 784 + i] = Math.tanh((eFg[i] - eBg[i]) * 0.333333);
    fields[18 * 784 + i] = clamp(eFg[i] / rStroke, 0.0, 1.5) * 0.666667;
  }
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      const s4 = px0(canon,r-1,c)+px0(canon,r+1,c)+px0(canon,r,c-1)+px0(canon,r,c+1);
      const sd = px0(canon,r-1,c-1)+px0(canon,r-1,c+1)+px0(canon,r+1,c-1)+px0(canon,r+1,c+1);
      fields[19 * 784 + r * 28 + c] = Math.tanh((canon[r * 28 + c] - (0.20 * s4 + 0.05 * sd)) * 2.5);
    }
  }

  let cm00 = 0, c20 = 0, c02 = 0, m30 = 0, m03 = 0, mr2 = 0, ctrM = 0, topM = 0, leftM = 0, tv = 0;
  for (let r = 0; r < 28; r++) {
    const y = r * invHalf - 1.0, y2 = y * y;
    for (let c = 0; c < 28; c++) {
      const v = canon[r * 28 + c], x = c * invHalf - 1.0, x2 = x * x;
      cm00 += v; c20 += v * x2; c02 += v * y2; m30 += v * x2 * x; m03 += v * y2 * y; mr2 += v * (x2 + y2);
      if (r >= 11 && r < 17 && c >= 11 && c < 17) ctrM += v;
      if (r < 14) topM += v; if (c < 14) leftM += v;
      if (c + 1 < 28) tv += Math.abs(canon[r * 28 + c + 1] - v);
      if (r + 1 < 28) tv += Math.abs(canon[(r + 1) * 28 + c] - v);
    }
  }
  cm00 = Math.max(1e-4, cm00);
  const csx = Math.sqrt(Math.max(1e-4, c20 / cm00)), csy = Math.sqrt(Math.max(1e-4, c02 / cm00));
  const inv = new Float32Array(16);
  inv[0] = Math.log((stdX + 0.02) / (stdY + 0.02));
  inv[1] = clamp((m30 / cm00) / (csx * csx * csx + 1e-3), -3.0, 3.0);
  inv[2] = clamp((m03 / cm00) / (csy * csy * csy + 1e-3), -3.0, 3.0);
  inv[3] = mr2 / cm00; inv[4] = ctrM / 36.0;
  inv[5] = Math.log(clamp((tv * tv) / (4.0 * Math.PI * cm00 + 1e-2), 1.0, 1e6)) / 5.0;
  inv[6] = (topM / cm00) - 0.5; inv[7] = (leftM / cm00) - 0.5;
  inv[8] = Math.log(1.0 + loopSum) * 0.25; inv[9] = (loopTop - loopBot) / (loopSum + 1.0);
  inv[10] = includeHomology ? holePeak : botShear;
  inv[11] = includeHomology ? (Math.log(1.0 + holeMass) * 0.25) : (rawShear - effRawShear);
  inv[12] = includeHomology ? ((holeTop - holeBot) / (holeMass + 0.25)) : botShear;
  inv[13] = includeHomology ? holeSepY : 0.0;
  inv[14] = includeHomology ? (clamp(holeCnt, 0.0, 3.0) * 0.5) : 0.0;
  inv[15] = Math.log(rStroke + 0.5) - 0.7;
  return { status: 0, fields, inv };
}

function conv2d(inp, w, Cin, Cout, Sin, K, stride, pad) {
  const Sout = Math.floor((Sin + 2 * pad - K) / stride) + 1, SSin = Sin * Sin, SSout = Sout * Sout, KK = K * K;
  const out = new Float32Array(Cout * SSout);
  if (stride === 1) {
    for (let oc = 0; oc < Cout; oc++) {
      const oB = oc * SSout;
      for (let ic = 0; ic < Cin; ic++) {
        const iB = ic * SSin, wB = (oc * Cin + ic) * KK;
        for (let kr = 0; kr < K; kr++) {
          const rMin = Math.max(0, pad - kr), rMax = Math.min(Sout, Sin + pad - kr);
          for (let kc = 0; kc < K; kc++) {
            const wt = w[wB + kr * K + kc];
            const cMin = Math.max(0, pad - kc), cMax = Math.min(Sout, Sin + pad - kc);
            const irOff = kr - pad, icOff = kc - pad;
            for (let r = rMin; r < rMax; r++) {
              const oRow = oB + r * Sout, iRow = iB + (r + irOff) * Sin + icOff;
              for (let c = cMin; c < cMax; c++) out[oRow + c] += inp[iRow + c] * wt;
            }
          }
        }
      }
    }
    return out;
  }
  for (let oc = 0; oc < Cout; oc++) {
    for (let r = 0; r < Sout; r++) {
      const ir0 = r * stride - pad;
      for (let c = 0; c < Sout; c++) {
        const ic0 = c * stride - pad;
        let acc = 0.0;
        for (let ic = 0; ic < Cin; ic++) {
          const iB = ic * SSin, wB = (oc * Cin + ic) * KK;
          for (let kr = 0; kr < K; kr++) {
            const rr = ir0 + kr; if (rr < 0 || rr >= Sin) continue;
            for (let kc = 0; kc < K; kc++) {
              const cc = ic0 + kc; if (cc >= 0 && cc < Sin) acc += inp[iB + rr * Sin + cc] * w[wB + kr * K + kc];
            }
          }
        }
        out[oc * SSout + r * Sout + c] = acc;
      }
    }
  }
  return out;
}

function gnSilu(x, C, HW, G, gw, gb) {
  const out = new Float32Array(x.length), cpg = C / G, gs = cpg * HW;
  for (let g = 0; g < G; g++) {
    const gB = g * gs; let m = 0, v = 0;
    for (let i = 0; i < gs; i++) m += x[gB + i];
    m /= gs;
    for (let i = 0; i < gs; i++) { const d = x[gB + i] - m; v += d * d; }
    const invS = 1.0 / Math.sqrt(v / gs + 1e-5);
    for (let lc = 0; lc < cpg; lc++) {
      const c = g * cpg + lc, sc = gw[c] * invS, bi = gb[c] - m * sc, cB = c * HW;
      for (let j = 0; j < HW; j++) { const z = x[cB + j] * sc + bi; out[cB + j] = z / (1.0 + Math.exp(-z)); }
    }
  }
  return out;
}

function pool2x2(x, C, Sin) {
  const Sout = Sin >> 1, out = new Float32Array(C * Sout * Sout);
  for (let c = 0; c < C; c++) {
    const iB = c * Sin * Sin, oB = c * Sout * Sout;
    for (let r = 0; r < Sout; r++) {
      const r0 = iB + 2 * r * Sin, r1 = r0 + Sin;
      for (let col = 0; col < Sout; col++) {
        const c2 = 2 * col, a = x[r0+c2], b = x[r0+c2+1], d = x[r1+c2], e = x[r1+c2+1];
        out[oB + r * Sout + col] = 0.5 * (Math.max(a,b,d,e) + 0.25 * (a+b+d+e));
      }
    }
  }
  return out;
}

function addCoords(x, C, S) {
  const HW = S * S, out = new Float32Array((C + 2) * HW); out.set(x);
  for (let r = 0; r < S; r++) {
    const gy = -1.0 + (2.0 * r) / (S - 1);
    for (let c = 0; c < S; c++) { out[C * HW + r * S + c] = -1.0 + (2.0 * c) / (S - 1); out[(C + 1) * HW + r * S + c] = gy; }
  }
  return out;
}

function dwCapLnSilu(x, Cin, Kcap, cw, cb, lw, lb) {
  const Cout = 2 * Cin, KK = Kcap * Kcap, cap = new Float32Array(Cout), out = new Float32Array(Cout);
  let m = 0, v = 0;
  for (let oc = 0; oc < Cout; oc++) {
    let acc = cb[oc]; const ic = oc >> 1;
    for (let i = 0; i < KK; i++) acc += cw[oc * KK + i] * x[ic * KK + i];
    cap[oc] = acc; m += acc;
  }
  m /= Cout;
  for (let i = 0; i < Cout; i++) { const d = cap[i] - m; v += d * d; }
  const invS = 1.0 / Math.sqrt(v / Cout + 1e-5);
  for (let i = 0; i < Cout; i++) { const z = (cap[i] - m) * invS * lw[i] + lb[i]; out[i] = z / (1.0 + Math.exp(-z)); }
  return out;
}

function linear(x, Din, Dout, w, b) {
  const out = new Float32Array(Dout);
  for (let j = 0; j < Dout; j++) {
    let acc = b[j];
    for (let i = 0; i < Din; i++) acc += w[j * Din + i] * x[i];
    out[j] = acc;
  }
  return out;
}

function chMax(x, C, HW) {
  const out = new Float32Array(C);
  for (let c = 0; c < C; c++) { let mx = x[c * HW]; for (let i = 1; i < HW; i++) if (x[c * HW + i] > mx) mx = x[c * HW + i]; out[c] = mx; }
  return out;
}
function chMean(x, C, HW) {
  const out = new Float32Array(C);
  for (let c = 0; c < C; c++) { let s = 0; for (let i = 0; i < HW; i++) s += x[c * HW + i]; out[c] = s / HW; }
  return out;
}

function runPure(raw, T) {
  const x = new Float32Array(784); let mx = 1e-4;
  for (let i = 0; i < 784; i++) if (raw[i] > mx) mx = raw[i];
  for (let i = 0; i < 784; i++) x[i] = raw[i] / mx;
  const h0 = gnSilu(conv2d(x, T.c0_w, 1, 12, 28, 3, 1, 1), 12, 784, 4, T.gn0_w, T.gn0_b);
  const h1 = gnSilu(conv2d(h0, T.c1_w, 12, 16, 28, 3, 1, 0), 16, 676, 4, T.gn1_w, T.gn1_b);
  const in2 = addCoords(pool2x2(h1, 16, 26), 16, 13);
  const h2 = gnSilu(conv2d(in2, T.c2_w, 18, 20, 13, 3, 1, 0), 20, 121, 4, T.gn2_w, T.gn2_b);
  const h3 = gnSilu(conv2d(h2, T.c3_w, 20, 24, 11, 3, 1, 0), 24, 81, 4, T.gn3_w, T.gn3_b);
  const cap = dwCapLnSilu(pool2x2(h3, 24, 9), 24, 4, T.cap_w, T.cap_b, T.ln_w, T.ln_b);
  const feat = new Float32Array(116);
  feat.set(cap, 0); feat.set(chMax(h2, 20, 121), 48); feat.set(chMax(h3, 24, 81), 68); feat.set(chMean(h3, 24, 81), 92);
  return linear(feat, 116, 10, T.fc_w, T.fc_b);
}

function runS1(f20, inv16, T) {
  const fIn = new Float32Array(19 * 784);
  fIn.set(f20.subarray(0, 16 * 784), 0); fIn.set(f20.subarray(17 * 784, 20 * 784), 16 * 784);
  const inv12 = new Float32Array(12);
  for (let i = 0; i < 11; i++) inv12[i] = inv16[i];
  inv12[11] = inv16[15];
  const h0 = gnSilu(conv2d(fIn, T.w0, 19, 16, 28, 3, 2, 1), 16, 196, 4, T.gn0_w, T.gn0_b);
  const h1 = gnSilu(conv2d(h0, T.w1, 16, 20, 14, 3, 1, 0), 20, 144, 4, T.gn1_w, T.gn1_b);
  const p1 = pool2x2(h1, 20, 12);
  const h2 = gnSilu(conv2d(addCoords(p1, 20, 6), T.w2, 22, 24, 6, 3, 1, 0), 24, 16, 4, T.gn2_w, T.gn2_b);
  const gb = linear(inv12, 12, 48, T.film_w, T.film_b);
  for (let c = 0; c < 24; c++) {
    const sc = 1.0 + 0.5 * Math.tanh(gb[c]), bi = 0.5 * gb[24 + c];
    for (let i = 0; i < 16; i++) h2[c * 16 + i] = h2[c * 16 + i] * sc + bi;
  }
  const feat = new Float32Array(104);
  feat.set(dwCapLnSilu(h2, 24, 4, T.cap_w, T.cap_b, T.ln_w, T.ln_b), 0);
  feat.set(chMax(p1, 20, 36), 48); feat.set(chMax(h2, 24, 16), 68); feat.set(inv12, 92);
  return linear(feat, 104, 10, T.fc_w, T.fc_b);
}

function runS2k5(f20, inv16, T) {
  const h0 = gnSilu(conv2d(f20, T.c0_w, 20, 16, 28, 5, 1, 2), 16, 784, 4, T.gn0_w, T.gn0_b);
  const h1 = gnSilu(conv2d(h0, T.c1_w, 16, 20, 28, 3, 1, 0), 20, 676, 4, T.gn1_w, T.gn1_b);
  const h2 = gnSilu(conv2d(h1, T.c2_w, 20, 24, 26, 3, 1, 0), 24, 576, 4, T.gn2_w, T.gn2_b);
  const h3 = gnSilu(conv2d(addCoords(pool2x2(h2, 24, 24), 24, 12), T.c3_w, 26, 28, 12, 3, 1, 0), 28, 100, 4, T.gn3_w, T.gn3_b);
  const fh = linear(inv16, 16, 28, T.f0_w, T.f0_b);
  for (let i = 0; i < 28; i++) fh[i] = fh[i] / (1.0 + Math.exp(-fh[i]));
  const gb = linear(fh, 28, 56, T.f1_w, T.f1_b);
  for (let c = 0; c < 28; c++) {
    const sc = 1.0 + 0.5 * Math.tanh(gb[c]), bi = 0.5 * gb[28 + c];
    for (let i = 0; i < 100; i++) h3[c * 100 + i] = h3[c * 100 + i] * sc + bi;
  }
  const feat = new Float32Array(124);
  feat.set(dwCapLnSilu(pool2x2(h3, 28, 10), 28, 5, T.cap_w, T.cap_b, T.ln_w, T.ln_b), 0);
  feat.set(chMax(h2, 24, 576), 56); feat.set(chMax(h3, 28, 100), 80); feat.set(inv16, 108);
  return linear(feat, 124, 10, T.fc_w, T.fc_b);
}

function logSoftmax10(lg) {
  let mx = lg[0]; for (let i = 1; i < 10; i++) if (lg[i] > mx) mx = lg[i];
  let s = 0; for (let i = 0; i < 10; i++) s += Math.exp(lg[i] - mx);
  const lse = mx + Math.log(s), out = new Float32Array(10);
  for (let i = 0; i < 10; i++) out[i] = lg[i] - lse;
  return out;
}
function argmax10(a) { let bi = 0, bv = a[0]; for (let i = 1; i < 10; i++) if (a[i] > bv) { bv = a[i]; bi = i; } return bi; }

// Unpack the 3 real 4-bit brains right now on page load!
const BRAINS = {
  pure: unpackBlob(b64ToBytes(WEIGHTS_B64.pure), [
    ["c0_w",0,12,9],["gn0_w",1,12,1],["gn0_b",1,12,1],["c1_w",0,16,108],["gn1_w",1,16,1],["gn1_b",1,16,1],
    ["c2_w",0,20,162],["gn2_w",1,20,1],["gn2_b",1,20,1],["c3_w",0,24,180],["gn3_w",1,24,1],["gn3_b",1,24,1],
    ["cap_w",0,48,16],["cap_b",1,48,1],["ln_w",1,48,1],["ln_b",1,48,1],["fc_w",0,10,116],["fc_b",1,10,1]
  ]),
  s1: unpackBlob(b64ToBytes(WEIGHTS_B64.s1), [
    ["w0",0,16,171],["gn0_w",1,16,1],["gn0_b",1,16,1],["w1",0,20,144],["gn1_w",1,20,1],["gn1_b",1,20,1],
    ["w2",0,24,198],["gn2_w",1,24,1],["gn2_b",1,24,1],["film_w",0,48,12],["film_b",1,48,1],
    ["cap_w",0,48,16],["cap_b",1,48,1],["ln_w",1,48,1],["ln_b",1,48,1],["fc_w",0,10,104],["fc_b",1,10,1]
  ]),
  s2: unpackBlob(b64ToBytes(WEIGHTS_B64.s2), [
    ["c0_w",0,16,500],["gn0_w",1,16,1],["gn0_b",1,16,1],["c1_w",0,20,144],["gn1_w",1,20,1],["gn1_b",1,20,1],
    ["c2_w",0,24,180],["gn2_w",1,24,1],["gn2_b",1,24,1],["c3_w",0,28,234],["gn3_w",1,28,1],["gn3_b",1,28,1],
    ["f0_w",0,28,16],["f0_b",1,28,1],["f1_w",0,56,28],["f1_b",1,56,1],
    ["cap_w",0,56,25],["cap_b",1,56,1],["ln_w",1,56,1],["ln_b",1,56,1],["fc_w",0,10,124],["fc_b",1,10,1]
  ])
};

// ============================================================================
// Interactive Drawing Canvas & Live 3-Brain UI
// ============================================================================
const pad = document.getElementById('draw-pad');
const pctx = pad.getContext('2d', { willReadFrequently: true });
let isDrawing = false, lastX = 0, lastY = 0, sabotaged = false;
let currentGrid28 = null; // exact 28x28 float grid when preset loaded, or extracted from user strokes

function updateOnlineBadge() {
  const msg = document.getElementById('offline-msg');
  if (!navigator.onLine) {
    msg.textContent = 'Wi-Fi is OFF — and all 3 AI brains are still reading your handwriting live on your device!';
  } else {
    msg.textContent = 'Running directly on your own device • 0 bytes sent to the cloud (try turning off Wi-Fi — it still works!)';
  }
}
window.addEventListener('online', updateOnlineBadge);
window.addEventListener('offline', updateOnlineBadge);
updateOnlineBadge();

function renderGridToPad(g28) {
  pctx.fillStyle = '#050811';
  pctx.fillRect(0, 0, 280, 280);
  const cell = 10;
  for (let r = 0; r < 28; r++) {
    for (let c = 0; c < 28; c++) {
      const v = Math.round(clamp(g28[r * 28 + c], 0, 1) * 255);
      if (v > 2) {
        pctx.fillStyle = `rgb(${v},${v},${v})`;
        pctx.fillRect(c * cell, r * cell, cell, cell);
      }
    }
  }
}

// Convert user's freehand 280x280 strokes into a clean centered 28x28 MNIST-style patch
function extract28FromFreehand() {
  const imgData = pctx.getImageData(0, 0, 280, 280).data;
  const raw = new Float32Array(280 * 280);
  let minR = 280, maxR = -1, minC = 280, maxC = -1, brightCount = 0;
  for (let r = 0; r < 280; r++) {
    for (let c = 0; c < 280; c++) {
      const idx = (r * 280 + c) * 4;
      const lum = Math.max(0, (imgData[idx] - 12)) / 243.0;
      raw[r * 280 + c] = lum;
      if (lum > 0.12) {
        brightCount++;
        if (r < minR) minR = r; if (r > maxR) maxR = r;
        if (c < minC) minC = c; if (c > maxC) maxC = c;
      }
    }
  }
  const out = new Float32Array(784);
  if (brightCount === 0) return out; // Blank!
  if (brightCount > 280 * 280 * 0.90) { out.fill(1.0); return out; } // Solid ink smudge!

  // Downsample into 20x20 box centered by center-of-mass inside 28x28 (standard MNIST framing)
  const bw = Math.max(16, maxC - minC + 1), bh = Math.max(16, maxR - minR + 1);
  const boxSize = Math.max(bw, bh);
  const scale = boxSize / 20.0;
  const box20 = new Float32Array(400);
  let m0 = 0, mx = 0, my = 0;
  for (let r = 0; r < 20; r++) {
    for (let c = 0; c < 20; c++) {
      const sr0 = minR - (boxSize - bh) * 0.5 + r * scale;
      const sc0 = minC - (boxSize - bw) * 0.5 + c * scale;
      let sum = 0, cnt = 0;
      const step = Math.max(1, scale / 3);
      for (let yy = sr0; yy < sr0 + scale; yy += step) {
        for (let xx = sc0; xx < sc0 + scale; xx += step) {
          const ir = Math.round(yy), ic = Math.round(xx);
          if (ir >= 0 && ir < 280 && ic >= 0 && ic < 280) sum += raw[ir * 280 + ic];
          cnt++;
        }
      }
      const v = clamp(sum / Math.max(1, cnt), 0, 1);
      box20[r * 20 + c] = v;
      m0 += v; mx += v * c; my += v * r;
    }
  }
  const shiftR = Math.round(14 - (4 + (m0 > 1e-4 ? my / m0 : 9.5)));
  const shiftC = Math.round(14 - (4 + (m0 > 1e-4 ? mx / m0 : 9.5)));
  for (let r = 0; r < 20; r++) {
    for (let c = 0; c < 20; c++) {
      const dr = r + 4 + clamp(shiftR, -3, 3), dc = c + 4 + clamp(shiftC, -3, 3);
      if (dr >= 0 && dr < 28 && dc >= 0 && dc < 28) out[dr * 28 + dc] = box20[r * 20 + c];
    }
  }
  return out;
}

function evaluateCurrent() {
  const g28 = currentGrid28 || extract28FromFreehand();

  // Quick safety pre-check on g28 via Brain 2's geometry guard
  const gS1 = extractGeometry(g28, 0.80, 2, false);
  const banner = document.getElementById('verdict-banner');
  const vTitle = document.getElementById('verdict-title');
  const vSub = document.getElementById('verdict-sub');
  const vDig = document.getElementById('verdict-digit');

  if (gS1.status !== 0) {
    banner.className = 'verdict-banner refuse';
    vDig.textContent = '✕';
    vDig.className = 'big-digit red';
    if (gS1.status === 3) {
      vTitle.textContent = 'Refused to Guess: Blank Page';
      vSub.textContent = 'Most AI models blindly guess a random digit on an empty box. All 3 brains recognize there is nothing here to read.';
    } else {
      vTitle.textContent = 'Refused to Guess: Solid Ink Smudge';
      vSub.textContent = 'Instead of hallucinating a fake digit on an unreadable blot, the safety check rejects the input immediately.';
    }
    ['ans-b1','ans-b2','ans-b3'].forEach(id => { document.getElementById(id).textContent = 'Refused'; document.getElementById(id).className = 'brain-ans amber'; });
    return;
  }

  const lg1 = runPure(g28, BRAINS.pure);
  let lg2 = runS1(gS1.fields, gS1.inv, BRAINS.s1);
  const gS2 = extractGeometry(g28, 0.85, 0, true);
  const lg3 = runS2k5(gS2.fields, gS2.inv, BRAINS.s2);

  if (sabotaged) {
    const poisoned = new Float32Array(10);
    for (let k = 0; k < 10; k++) poisoned[(k + 1) % 10] = lg2[k];
    lg2 = poisoned;
  }

  const p1 = argmax10(lg1), p2 = argmax10(lg2), p3 = argmax10(lg3);
  const lp1 = logSoftmax10(lg1), lp2 = logSoftmax10(lg2), lp3 = logSoftmax10(lg3);
  const fused = new Float32Array(10);
  for (let k = 0; k < 10; k++) fused[k] = (lp1[k] + lp2[k] + lp3[k]) / 3.0;

  let teamAns = argmax10(fused);
  if (p1 === p2 || p1 === p3) teamAns = p1;
  else if (p2 === p3) teamAns = p2;

  document.getElementById('ans-b1').textContent = p1;
  document.getElementById('ans-b1').className = 'brain-ans ' + (p1 === teamAns ? 'green' : 'amber');
  document.getElementById('ans-b2').textContent = p2;
  document.getElementById('ans-b2').className = 'brain-ans ' + (sabotaged ? 'red' : (p2 === teamAns ? 'green' : 'amber'));
  document.getElementById('ans-b3').textContent = p3;
  document.getElementById('ans-b3').className = 'brain-ans ' + (p3 === teamAns ? 'green' : 'amber');

  const unanimous = (p1 === p2) && (p2 === p3);
  vDig.textContent = teamAns;
  if (unanimous) {
    banner.className = 'verdict-banner good';
    vDig.className = 'big-digit green';
    vTitle.textContent = `All 3 Brains Agree: It’s a "${teamAns}"`;
    vSub.textContent = 'High confidence! Across 10,000 test digits, unanimous agreement happens 99.5% of the time and is 99.88% accurate.';
  } else if (sabotaged && p1 === p3) {
    banner.className = 'verdict-banner good';
    vDig.className = 'big-digit green';
    vTitle.textContent = `Sabotage Defeated: Team Still Reads "${teamAns}"`;
    vSub.textContent = `Brain #2 was deliberately broken (claiming "${p2}"), so Brain #1 and Brain #3 outvoted it 2-to-1!`;
  } else {
    banner.className = 'verdict-banner split';
    vDig.className = 'big-digit amber';
    vTitle.textContent = `Best Guess "${teamAns}" — Flagged for Human Check`;
    vSub.textContent = `The three brains split (${p1}, ${p2}, ${p3}). Disagreement automatically tells a person which 0.5% of messy digits to double-check.`;
  }
}

function getPos(e) {
  const rect = pad.getBoundingClientRect();
  const cx = (e.touches && e.touches[0]) ? e.touches[0].clientX : e.clientX;
  const cy = (e.touches && e.touches[0]) ? e.touches[0].clientY : e.clientY;
  return [(cx - rect.left) * (280 / rect.width), (cy - rect.top) * (280 / rect.height)];
}

function startDraw(e) {
  e.preventDefault();
  if (currentGrid28 !== null) {
    // Switching from a preset to user freehand drawing: clear once so they get a fresh sheet!
    currentGrid28 = null;
    pctx.fillStyle = '#050811';
    pctx.fillRect(0, 0, 280, 280);
  }
  isDrawing = true;
  [lastX, lastY] = getPos(e);
  drawMove(e);
}
function drawMove(e) {
  if (!isDrawing) return;
  e.preventDefault();
  const [x, y] = getPos(e);
  pctx.strokeStyle = '#ffffff';
  pctx.lineWidth = 22;
  pctx.lineCap = 'round';
  pctx.lineJoin = 'round';
  pctx.beginPath();
  pctx.moveTo(lastX, lastY);
  pctx.lineTo(x, y);
  pctx.stroke();
  lastX = x; lastY = y;
}
function endDraw() {
  if (!isDrawing) return;
  isDrawing = false;
  evaluateCurrent();
}
pad.addEventListener('mousedown', startDraw);
pad.addEventListener('mousemove', drawMove);
window.addEventListener('mouseup', endDraw);
pad.addEventListener('touchstart', startDraw, { passive: false });
pad.addEventListener('touchmove', drawMove, { passive: false });
window.addEventListener('touchend', endDraw);

function loadSamplePixels(px2d) {
  const g = new Float32Array(784);
  for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++) g[r * 28 + c] = px2d[r][c] / 255.0;
  currentGrid28 = g;
  renderGridToPad(g);
  evaluateCurrent();
}

function loadPreset(kind) {
  const map = {
    neat7: DATA.samples.find(s => s.tag === 'unanimous_confident') || DATA.samples[0],
    tricky2: DATA.samples.find(s => s.tag === 'pure_fooled_jury_saves') || DATA.samples[0],
    split: DATA.samples.find(s => s.tag === 's1_fooled_jury_saves') || DATA.samples[0]
  };
  loadSamplePixels(map[kind].pixels_u8);
}

function addStaticSnow() {
  const base = currentGrid28 ? Float32Array.from(currentGrid28) : extract28FromFreehand();
  for (let i = 0; i < 784; i++) {
    if (Math.random() < 0.10) base[i] = Math.random() < 0.5 ? 0.0 : 1.0;
  }
  currentGrid28 = base;
  renderGridToPad(base);
  evaluateCurrent();
}

function clearPad() {
  currentGrid28 = new Float32Array(784);
  renderGridToPad(currentGrid28);
  evaluateCurrent();
  currentGrid28 = null; // Ready for immediate freehand drawing!
}

function fillInkBlot() {
  const g = new Float32Array(784).fill(1.0);
  currentGrid28 = g;
  renderGridToPad(g);
  evaluateCurrent();
}

function toggleSabotage() {
  sabotaged = !sabotaged;
  const btn = document.getElementById('btn-sabotage');
  const card = document.getElementById('card-b2');
  btn.classList.toggle('active', sabotaged);
  card.classList.toggle('sabotaged', sabotaged);
  document.getElementById('title-b2').textContent = sabotaged ? 'Brain 2: SABOTAGED!' : 'Brain 2: Shape & Tilt';
  document.getElementById('desc-b2').textContent = sabotaged
    ? 'Deliberately poisoned to shout the wrong digit every single time.'
    : 'Straightens slanted handwriting and measures stroke shape.';
  btn.textContent = sabotaged
    ? '3. Brain #2 Is Currently SABOTAGED — Click to Restore Healthy Brain #2'
    : '3. Stress Test: Click to Sabotage Brain #2 on Purpose (Currently Healthy)';
  evaluateCurrent();
}

// Populate 10,000-digit stats & clickable sample cards
document.getElementById('stat-unan').textContent = DATA.clean_jury.unanimous_acc_pct.toFixed(2) + '%';
document.getElementById('stat-unan-sub').textContent =
  'Only ' + DATA.clean_jury.unanimous_errors + ' misses across ' + DATA.clean_jury.unanimous_count.toLocaleString() + ' agreed digits.';
document.getElementById('stat-byz').textContent = DATA.byzantine.hacked_jury.vote_all_acc_pct.toFixed(2) + '%';
document.getElementById('stat-hack').textContent = DATA.byzantine.hacked_single_acc_pct.toFixed(2) + '%';

const sampleTitleFor = (s) => ({
  pure_fooled_jury_saves: `Brain 1 Misreads Sloppy "${s.true_label}" — Brains 2 & 3 Rescue It`,
  s1_fooled_jury_saves: `Brain 2 Misreads Messy "${s.true_label}" — Brains 1 & 3 Outvote It`,
  disagreement_catches_error: `Split Vote Flags Ambiguous "${s.true_label}" for a Human Check`,
  unanimous_confident: `Crisp "${s.true_label}" — All 3 Brains Agree Instantly`
}[s.tag] || s.tag);
const seenIdx = new Set();
DATA.samples.forEach((s, i) => {
  if (seenIdx.has(s.index + ':' + s.tag)) return;
  seenIdx.add(s.index + ':' + s.tag);
  const card = document.createElement('div');
  card.className = 'sample-btn-card';
  card.onclick = () => { loadSamplePixels(s.pixels_u8); window.scrollTo({ top: 0, behavior: 'smooth' }); };
  const cid = 'mini-' + i;
  card.innerHTML = `
    <canvas id="${cid}" class="mini-glyph" width="28" height="28"></canvas>
    <div>
      <div style="font-size:13px;font-weight:800;color:var(--accent);">${sampleTitleFor(s)}</div>
      <div style="font-size:14px;margin:3px 0;">True Digit: <strong>${s.true_label}</strong> &nbsp;•&nbsp; Votes: <strong>${s.pred_pure}</strong>, <strong>${s.pred_s1}</strong>, <strong>${s.pred_s2}</strong></div>
      <div style="font-size:12px;color:var(--muted);">Tap to test live in the reader above ↑</div>
    </div>`;
  document.getElementById('samples-grid').appendChild(card);
  const ctx = document.getElementById(cid).getContext('2d');
  const im = ctx.createImageData(28, 28);
  for (let r = 0; r < 28; r++) for (let c = 0; c < 28; c++) {
    const v = s.pixels_u8[r][c], p = (r * 28 + c) * 4;
    im.data[p] = v; im.data[p + 1] = v; im.data[p + 2] = v; im.data[p + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
});

const corrLabels = {
  salt_pepper_10pct: '10% TV-Static Snow',
  occluded_6x6_hole: 'Missing Eraser Patch',
  dim_ink_25pct: 'Faded Ink (25% Contrast)',
  shifted_2px: 'Shifted Off-Center'
};
for (const [k, v] of Object.entries(DATA.corruptions)) {
  const tr = document.createElement('tr');
  tr.innerHTML = `
    <td><strong>${corrLabels[k] || k}</strong></td>
    <td>${v.pure_acc_pct.toFixed(2)}%</td>
    <td>${v.s1_acc_pct.toFixed(2)}%</td>
    <td>${v.s2_acc_pct.toFixed(2)}%</td>
    <td class="green"><strong>${v.jury_fused_acc_pct.toFixed(2)}%</strong></td>
    <td class="blue"><strong>${v.jury_unanimous_acc_pct.toFixed(2)}%</strong> <span style="color:var(--muted);font-size:12px;">(${v.jury_unanimous_pct.toFixed(0)}% agreed)</span></td>`;
  document.getElementById('corr-tbody').appendChild(tr);
}

loadPreset('neat7');
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE / "data")
    args = ap.parse_args()

    x_np, y_np = load_mnist_test_np(args.data_dir)
    lib, _ = compile_runtime(force_scalar=False)
    fp = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)

    p_pure = HERE / "weights" / "tardigrade_pure_nf4.bin"
    p_s1 = HERE / "weights" / "tardigrade_s1_int4.bin"
    p_s2 = HERE / "weights" / "tardigrade_s2_c0k5_nf4.bin"

    b_pure, _, ar_pure = unpack_c99(lib, p_pure, SPECS_PURE)
    b_s1, _, ar_s1 = unpack_c99(lib, p_s1, SPECS_S1)
    b_s2, _, ar_s2 = unpack_c99(lib, p_s2, SPECS_S2_K5)

    res = infer_all_3_c99(lib, ar_pure, ar_s1, ar_s2, x_np)
    preds = {k: v.argmax(axis=1) for k, v in res.items()}
    lps = {k: log_softmax(v) for k, v in res.items()}

    single = {
        k: {"bytes": b, "errors": int((preds[k] != y_np).sum()), "acc_pct": round(100.0 * (1.0 - int((preds[k] != y_np).sum()) / 10000.0), 2)}
        for k, b in [("pure", b_pure), ("s1", b_s1), ("s2", b_s2)]
    }
    clean_jury = jury_stats([preds["pure"], preds["s1"], preds["s2"]], [lps["pure"], lps["s1"], lps["s2"]], y_np)

    hacked_lg = np.roll(res["s1"], shift=1, axis=1)
    hacked_pr, hacked_lp = hacked_lg.argmax(axis=1), log_softmax(hacked_lg)
    hacked_single_err = int((hacked_pr != y_np).sum())
    hacked_jury = jury_stats([preds["pure"], hacked_pr, preds["s2"]], [lps["pure"], hacked_lp, lps["s2"]], y_np)

    rng = np.random.default_rng(999)
    noise_x = np.ascontiguousarray(np.clip(rng.normal(0.5, 0.3, size=x_np.shape), 0.0, 1.0), dtype=np.float32)
    spoof_lg = np.zeros((10000, 10), dtype=np.float32)
    st = np.zeros(10000, dtype=np.int32)
    lib.tg_infer_s1_batch_c99(noise_x.ctypes.data_as(fp), 10000, 19, 0.80, 2, ar_s1.ctypes.data_as(fp), spoof_lg.ctypes.data_as(fp), st.ctypes.data_as(i32p))
    spoof_pr, spoof_lp = spoof_lg.argmax(axis=1), log_softmax(spoof_lg)
    spoof_single_err = int((spoof_pr != y_np).sum())
    spoof_jury = jury_stats([preds["pure"], spoof_pr, preds["s2"]], [lps["pure"], spoof_lp, lps["s2"]], y_np)

    corruptions = {}
    for cname, cx in make_corruptions(x_np).items():
        cres = infer_all_3_c99(lib, ar_pure, ar_s1, ar_s2, cx)
        cpr = {k: v.argmax(axis=1) for k, v in cres.items()}
        clp = {k: log_softmax(v) for k, v in cres.items()}
        cj = jury_stats([cpr["pure"], cpr["s1"], cpr["s2"]], [clp["pure"], clp["s1"], clp["s2"]], y_np)
        corruptions[cname] = {
            "pure_acc_pct": round(100.0 * (1.0 - int((cpr["pure"] != y_np).sum()) / 10000.0), 2),
            "s1_acc_pct": round(100.0 * (1.0 - int((cpr["s1"] != y_np).sum()) / 10000.0), 2),
            "s2_acc_pct": round(100.0 * (1.0 - int((cpr["s2"] != y_np).sum()) / 10000.0), 2),
            "jury_fused_acc_pct": cj["fused_logodds_acc_pct"],
            "jury_unanimous_acc_pct": cj["unanimous_acc_pct"],
            "jury_unanimous_pct": cj["unanimous_pct"],
        }

    disagreed = ~((preds["pure"] == preds["s1"]) & (preds["s1"] == preds["s2"]))
    s1_fooled_idx = np.where((preds["s1"] != y_np) & (preds["pure"] == y_np) & (preds["s2"] == y_np))[0]
    first_s1_fooled = int(s1_fooled_idx[0]) if len(s1_fooled_idx) > 0 else -1
    other_disagreed = [int(k) for k in np.where(disagreed & (preds["s1"] != y_np))[0] if int(k) != first_s1_fooled]

    samples = []
    for tag, idx_list in [
        ("pure_fooled_jury_saves", [int(k) for k in np.where((preds["pure"] != y_np) & (preds["s1"] == y_np) & (preds["s2"] == y_np))[0]]),
        ("s1_fooled_jury_saves", [int(k) for k in s1_fooled_idx]),
        ("disagreement_catches_error", other_disagreed),
        ("unanimous_confident", [int(k) for k in np.where((~disagreed) & (preds["s1"] == y_np))[0]]),
    ]:
        if len(idx_list) > 0:
            i = idx_list[0]
            samples.append({
                "tag": tag, "index": i, "true_label": int(y_np[i]),
                "pred_pure": int(preds["pure"][i]), "pred_s1": int(preds["s1"][i]), "pred_s2": int(preds["s2"][i]),
                "pixels_u8": (x_np[i].reshape(28, 28) * 255.0).round().astype(int).tolist(),
            })

    summary = {
        "total_weight_bytes": b_pure + b_s1 + b_s2,
        "single": single,
        "clean_jury": clean_jury,
        "byzantine": {
            "hacked_single_errors": hacked_single_err,
            "hacked_single_acc_pct": round(100.0 * (1.0 - hacked_single_err / 10000.0), 2),
            "hacked_jury": hacked_jury,
            "spoofed_single_errors": spoof_single_err,
            "spoofed_single_acc_pct": round(100.0 * (1.0 - spoof_single_err / 10000.0), 2),
            "spoofed_jury": spoof_jury,
        },
        "corruptions": corruptions,
        "samples": samples,
    }

    b64_weights = {
        "pure": base64.b64encode(p_pure.read_bytes()).decode("ascii"),
        "s1": base64.b64encode(p_s1.read_bytes()).decode("ascii"),
        "s2": base64.b64encode(p_s2.read_bytes()).decode("ascii"),
    }

    (HERE / "l1_jury_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_html(summary, b64_weights, HERE / "l1_jury_showcase.html")
    print(f"[l1_jury_demo v2.0] total_weight_bytes={summary['total_weight_bytes']} B | HTML size={(HERE / 'l1_jury_showcase.html').stat().st_size:,} B")


if __name__ == "__main__":
    main()
