#!/usr/bin/env python3
"""
3-Tardigrade L1-Cache Jury Demo (29,980 B = 29.3 KiB total learned weights).

Demonstrates cooperative agreement/abstention, Byzantine (hacked-model) resilience,
and real-world corruption robustness using the three public Tardigrade-MNIST models:
  - Tardigrade-Pure  (6,646 B, 0 B C99 frontend)
  - Tardigrade-S1    (7,368 B + C99 geometry frontend)
  - Tardigrade-S2-k3 (15,966 B + C99 geometry + Dial homology)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "models"))

from models import TardigradePureMicro, TardigradeS1, TardigradeS2, load_s1_int4_binary  # noqa: E402
from nf4_qat import load_nf4_binary  # noqa: E402
from verify import compile_organ, extract_c99, load_mnist_test  # noqa: E402


def infer_all_3(
    pure: TardigradePureMicro,
    s1: TardigradeS1,
    s2: TardigradeS2,
    lib,
    x: torch.Tensor,
    dev: torch.device,
) -> dict[str, np.ndarray]:
    lp_list, ls1_list, ls2_list = [], [], []
    with torch.no_grad():
        for i in range(0, x.size(0), 512):
            xb = x[i : i + 512]
            lp_list.append(pure(xb.to(dev)).cpu())
            f20, inv16 = extract_c99(lib, xb, include_homology=1)
            f20_d, inv16_d = f20.to(dev), inv16.to(dev)
            ls1_list.append(s1.forward_from_fields20(f20_d, inv16_d).cpu())
            ls2_list.append(s2.forward_from_fields20(f20_d, inv16_d).cpu())
    return {
        "pure": torch.cat(lp_list, dim=0).numpy(),
        "s1": torch.cat(ls1_list, dim=0).numpy(),
        "s2": torch.cat(ls2_list, dim=0).numpy(),
    }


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


def make_corruptions(x: torch.Tensor, seed: int = 42) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    imgs = x.numpy().copy()
    n = imgs.shape[0]
    out = {}

    sp = imgs.copy()
    mask = rng.random(sp.shape) < 0.10
    vals = rng.integers(0, 2, size=sp.shape).astype(np.float32)
    sp[mask] = vals[mask]
    out["salt_pepper_10pct"] = torch.from_numpy(sp)

    hole = imgs.copy()
    rs = rng.integers(6, 17, size=n)
    cs = rng.integers(6, 17, size=n)
    for i in range(n):
        hole[i, 0, rs[i] : rs[i] + 6, cs[i] : cs[i] + 6] = 0.0
    out["occluded_6x6_hole"] = torch.from_numpy(hole)

    out["dim_ink_25pct"] = torch.from_numpy(np.clip(imgs * 0.25 + 0.05, 0.0, 1.0).astype(np.float32))

    sh = np.zeros_like(imgs)
    sh[:, :, 2:, 2:] = imgs[:, :, :-2, :-2]
    out["shifted_2px"] = torch.from_numpy(sh)
    return out


def build_html(summary: dict, out_path: Path) -> None:
    embedded = json.dumps(summary)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Tardigrade-MNIST: 3 AI Brains in One 32 KB L1 Cache</title>
<style>
  :root {{
    --bg: #0b1020; --card: #131a30; --card2: #192340; --text: #eef2ff;
    --muted: #9aa7c7; --accent: #38bdf8; --green: #34d399; --amber: #fbbf24;
    --red: #fb7185; --border: rgba(255,255,255,0.09);
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top, #152042 0%, var(--bg) 60%); color: var(--text); line-height: 1.55; }}
  .wrap {{ max-width: 1000px; margin: 0 auto; padding: 36px 20px 64px; }}
  .badge {{ display: inline-block; padding: 4px 12px; border-radius: 999px; background: rgba(56,189,248,0.14);
    color: var(--accent); font-size: 12px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }}
  h1 {{ font-size: clamp(26px, 4.5vw, 42px); line-height: 1.12; margin: 14px 0 12px; }}
  .lead {{ font-size: 17px; color: var(--muted); max-width: 760px; margin-bottom: 28px; }}
  .grid {{ display: grid; gap: 18px; }}
  .g2 {{ grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); }}
  .g3 {{ grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 20px; }}
  .stat-num {{ font-size: 34px; font-weight: 800; line-height: 1.1; margin: 6px 0; }}
  .stat-lbl {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }}
  .green {{ color: var(--green); }} .amber {{ color: var(--amber); }} .red {{ color: var(--red); }} .blue {{ color: var(--accent); }}
  h2 {{ font-size: 21px; margin: 34px 0 10px; }}
  p.sub {{ color: var(--muted); margin-top: 0; margin-bottom: 16px; }}
  .btn-row {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 12px 0; }}
  button {{ cursor: pointer; border: 1px solid var(--border); background: var(--card2); color: var(--text);
    padding: 9px 15px; border-radius: 10px; font-weight: 600; font-size: 14px; }}
  button.active {{ background: rgba(56,189,248,0.2); border-color: var(--accent); color: var(--accent); }}
  button.danger.active {{ background: rgba(251,113,133,0.2); border-color: var(--red); color: var(--red); }}
  .digit-card {{ background: var(--card2); border: 1px solid var(--border); border-radius: 14px; padding: 15px; display: flex; flex-direction: column; gap: 12px; }}
  .digit-head {{ display: flex; gap: 14px; align-items: center; }}
  canvas.glyph {{ width: 84px; height: 84px; image-rendering: pixelated; border-radius: 10px; border: 1px solid var(--border); background: #000; }}
  .votes {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; text-align: center; }}
  .vote-box {{ background: rgba(0,0,0,0.28); border-radius: 10px; padding: 8px 6px; border: 1px solid var(--border); font-size: 12px; }}
  .vote-val {{ font-size: 20px; font-weight: 800; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }}
</style>
</head>
<body>
<div class="wrap">
  <span class="badge">Tardigrade-MNIST • 29.3 KiB Total Weights</span>
  <h1>Three Tiny AI Brains Inside One 32 KB L1 Cache</h1>
  <p class="lead">
    All three public Tardigrade models (<strong>Pure 6.6 KB</strong> + <strong>S1 7.4 KB</strong> + <strong>S2-k3 16.0 KB</strong> = <strong>29,980 bytes</strong>)
    fit together inside a single 32 KB CPU L1 cache—catching their own mistakes via disagreement and surviving a hacked peer.
  </p>
  <div class="grid g3">
    <div class="card"><div class="stat-lbl">3-Brain Total Weights</div><div class="stat-num blue">29.3 KiB</div><div>29,980 B (fits inside 32 KiB L1d)</div></div>
    <div class="card"><div class="stat-lbl">Unanimous Agreement</div><div class="stat-num green" id="stat-unan">—</div><div id="stat-unan-sub">—</div></div>
    <div class="card"><div class="stat-lbl">If 1 Brain Is Hacked</div><div class="stat-num amber" id="stat-byz">—</div><div>Single hacked brain collapses to <span id="stat-hack">—</span></div></div>
  </div>

  <h2>1. Adversarial Resilience: "What If One Brain Gets Hacked?"</h2>
  <p class="sub">Toggle between healthy operation, a silently poisoned model, and a noise-spoofed sensor on 10,000 MNIST digits.</p>
  <div class="card">
    <div class="btn-row">
      <button id="btn-clean" class="active" onclick="setByz('clean')">Healthy (All 3)</button>
      <button id="btn-hack" class="danger" onclick="setByz('hack')">Attack A: S1 Poisoned</button>
      <button id="btn-spoof" class="danger" onclick="setByz('spoof')">Attack B: S1 Fed Static Noise</button>
    </div>
    <div id="byz-panel" class="grid g3" style="margin-top:12px;"></div>
  </div>

  <h2>2. Real Handwritten Digits Where Tiny Brains Rescue Each Other</h2>
  <p class="sub">Actual 28×28 MNIST test digits evaluated by all three models.</p>
  <div id="samples-grid" class="grid g2"></div>

  <h2>3. Messy Real-World Corruptions (10,000 Digits Each)</h2>
  <div class="card">
    <table>
      <thead><tr><th>Corruption</th><th>Pure (6.6 KB)</th><th>S1 (7.4 KB)</th><th>S2-k3 (16.0 KB)</th><th>3-Brain Jury</th><th>Unanimous</th></tr></thead>
      <tbody id="corr-tbody"></tbody>
    </table>
  </div>
</div>
<script>
const DATA = {embedded};
document.getElementById('stat-unan').textContent = DATA.clean_jury.unanimous_acc_pct.toFixed(2) + '%';
document.getElementById('stat-unan-sub').textContent = DATA.clean_jury.unanimous_errors + ' errors in ' + DATA.clean_jury.unanimous_count + ' agreed digits';
document.getElementById('stat-byz').textContent = DATA.byzantine.hacked_jury.vote_all_acc_pct.toFixed(2) + '%';
document.getElementById('stat-hack').textContent = DATA.byzantine.hacked_single_acc_pct.toFixed(2) + '%';

function setByz(m) {{
  ['clean','hack','spoof'].forEach(k => document.getElementById('btn-'+k).classList.toggle('active', k===m));
  let sAcc, sErr, jAcc, jErr, note;
  if (m==='clean') {{
    sAcc = DATA.single.s1.acc_pct; sErr = DATA.single.s1.errors;
    jAcc = DATA.clean_jury.vote_all_acc_pct; jErr = DATA.clean_jury.vote_all_errors;
    note = 'All 3 brains healthy. Unanimous agreement reaches ' + DATA.clean_jury.unanimous_acc_pct.toFixed(2) + '%.';
  }} else if (m==='hack') {{
    sAcc = DATA.byzantine.hacked_single_acc_pct; sErr = DATA.byzantine.hacked_single_errors;
    jAcc = DATA.byzantine.hacked_jury.vote_all_acc_pct; jErr = DATA.byzantine.hacked_jury.vote_all_errors;
    note = 'S1 was silently poisoned. The 3-brain jury outvotes it and holds ' + jAcc.toFixed(2) + '%.';
  }} else {{
    sAcc = DATA.byzantine.spoofed_single_acc_pct; sErr = DATA.byzantine.spoofed_single_errors;
    jAcc = DATA.byzantine.spoofed_jury.vote_all_acc_pct; jErr = DATA.byzantine.spoofed_jury.vote_all_errors;
    note = 'S1 was fed pure static noise. The other two brains ignore it and hold ' + jAcc.toFixed(2) + '%.';
  }}
  document.getElementById('byz-panel').innerHTML = `
    <div class="card" style="background:var(--card2)"><div class="stat-lbl">Single Model</div><div class="stat-num ${{sAcc<50?'red':'blue'}}">${{sAcc.toFixed(2)}}%</div><div>${{sErr.toLocaleString()}} errors</div></div>
    <div class="card" style="background:var(--card2)"><div class="stat-lbl">3-Brain Jury (29.3 KiB)</div><div class="stat-num green">${{jAcc.toFixed(2)}}%</div><div>${{jErr.toLocaleString()}} errors</div></div>
    <div class="card" style="background:var(--card2)"><div class="stat-lbl">Summary</div><div style="font-size:14px;margin-top:8px;">${{note}}</div></div>`;
}}

const labels = {{pure_fooled_jury_saves:'Pure Fooled — S1+S2 Save It', s1_fooled_jury_saves:'S1 Fooled — Pure+S2 Save It', disagreement_catches_error:'Disagreement Flags Ambiguity', unanimous_confident:'All 3 Agree'}};
DATA.samples.forEach((s, i) => {{
  const card = document.createElement('div'); card.className = 'digit-card';
  const cid = 'g-'+i;
  card.innerHTML = `
    <div class="digit-head"><canvas id="${{cid}}" class="glyph" width="28" height="28"></canvas>
      <div><div style="font-size:12px;color:var(--accent);font-weight:700;text-transform:uppercase;">${{labels[s.tag]||s.tag}}</div>
      <div style="font-size:20px;font-weight:800;margin:4px 0;">True Digit: ${{s.true_label}}</div>
      <div style="font-size:12px;color:var(--muted);">MNIST #${{s.index}}</div></div></div>
    <div class="votes">
      <div class="vote-box"><div>Pure (6.6K)</div><div class="vote-val ${{s.pred_pure===s.true_label?'green':'red'}}">${{s.pred_pure}}</div></div>
      <div class="vote-box"><div>S1 (7.4K)</div><div class="vote-val ${{s.pred_s1===s.true_label?'green':'red'}}">${{s.pred_s1}}</div></div>
      <div class="vote-box"><div>S2 (16.0K)</div><div class="vote-val ${{s.pred_s2===s.true_label?'green':'red'}}">${{s.pred_s2}}</div></div>
    </div>`;
  document.getElementById('samples-grid').appendChild(card);
  const ctx = document.getElementById(cid).getContext('2d');
  const img = ctx.createImageData(28, 28);
  for (let r=0; r<28; r++) for (let c=0; c<28; c++) {{
    const v = s.pixels_u8[r][c], p = (r*28+c)*4;
    img.data[p]=v; img.data[p+1]=v; img.data[p+2]=v; img.data[p+3]=255;
  }}
  ctx.putImageData(img, 0, 0);
}});

const cnames = {{salt_pepper_10pct:'10% Static Snow', occluded_6x6_hole:'6×6 Occlusion Hole', dim_ink_25pct:'Dim Ink (25% Contrast)', shifted_2px:'2-Pixel Shift'}};
for (const [k, v] of Object.entries(DATA.corruptions)) {{
  const tr = document.createElement('tr');
  tr.innerHTML = `<td><strong>${{cnames[k]||k}}</strong></td><td>${{v.pure_acc_pct.toFixed(2)}}%</td><td>${{v.s1_acc_pct.toFixed(2)}}%</td><td>${{v.s2_acc_pct.toFixed(2)}}%</td>
    <td class="green"><strong>${{v.jury_fused_acc_pct.toFixed(2)}}%</strong></td><td class="blue">${{v.jury_unanimous_acc_pct.toFixed(2)}}% (${{v.jury_unanimous_pct.toFixed(1)}}%)</td>`;
  document.getElementById('corr-tbody').appendChild(tr);
}}
setByz('clean');
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=HERE / "data")
    args = ap.parse_args()

    test_x, test_y = load_mnist_test(args.data_dir)
    y_np = test_y.numpy()
    lib = compile_organ()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    pure = TardigradePureMicro().to(dev).eval()
    b_pure = load_nf4_binary(pure, HERE / "weights" / "tardigrade_pure_micro_nf4.bin")
    s1 = TardigradeS1().to(dev).eval()
    b_s1 = load_s1_int4_binary(s1, HERE / "weights" / "tardigrade_s1_int4.bin")
    s2 = TardigradeS2(stem_kernel=3).to(dev).eval()
    b_s2 = load_nf4_binary(s2, HERE / "weights" / "tardigrade_s2_zp_k3_nf4.bin")

    res = infer_all_3(pure, s1, s2, lib, test_x, dev)
    preds = {k: v.argmax(axis=1) for k, v in res.items()}
    lps = {k: log_softmax(v) for k, v in res.items()}

    single = {
        k: {"bytes": b, "errors": int((preds[k] != y_np).sum()), "acc_pct": round(100.0 * (1.0 - int((preds[k] != y_np).sum()) / 10000.0), 2)}
        for k, b in [("pure", b_pure), ("s1", b_s1), ("s2", b_s2)]
    }
    clean_jury = jury_stats([preds["pure"], preds["s1"], preds["s2"]], [lps["pure"], lps["s1"], lps["s2"]], y_np)

    # Byzantine controls
    hacked_lg = np.roll(res["s1"], shift=1, axis=1)
    hacked_pr, hacked_lp = hacked_lg.argmax(axis=1), log_softmax(hacked_lg)
    hacked_single_err = int((hacked_pr != y_np).sum())
    hacked_jury = jury_stats([preds["pure"], hacked_pr, preds["s2"]], [lps["pure"], hacked_lp, lps["s2"]], y_np)

    rng = np.random.default_rng(999)
    noise_x = torch.from_numpy(np.clip(rng.normal(0.5, 0.3, size=test_x.shape), 0.0, 1.0).astype(np.float32))
    with torch.no_grad():
        f20_n, inv16_n = extract_c99(lib, noise_x, include_homology=0)
        spoof_lg = s1.forward_from_fields20(f20_n.to(dev), inv16_n.to(dev)).cpu().numpy()
    spoof_pr, spoof_lp = spoof_lg.argmax(axis=1), log_softmax(spoof_lg)
    spoof_single_err = int((spoof_pr != y_np).sum())
    spoof_jury = jury_stats([preds["pure"], spoof_pr, preds["s2"]], [lps["pure"], spoof_lp, lps["s2"]], y_np)

    # Real-world corruptions
    corruptions = {}
    for cname, cx in make_corruptions(test_x).items():
        cres = infer_all_3(pure, s1, s2, lib, cx, dev)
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

    # Sample digits
    disagreed = ~((preds["pure"] == preds["s1"]) & (preds["s1"] == preds["s2"]))
    samples = []
    for tag, arr in [
        ("pure_fooled_jury_saves", np.where((preds["pure"] != y_np) & (preds["s1"] == y_np) & (preds["s2"] == y_np))[0]),
        ("s1_fooled_jury_saves", np.where((preds["s1"] != y_np) & (preds["pure"] == y_np) & (preds["s2"] == y_np))[0]),
        ("disagreement_catches_error", np.where(disagreed & (preds["s1"] != y_np))[0]),
        ("unanimous_confident", np.where((~disagreed) & (preds["s1"] == y_np))[0]),
    ]:
        if len(arr) > 0:
            i = int(arr[0])
            samples.append({
                "tag": tag, "index": i, "true_label": int(y_np[i]),
                "pred_pure": int(preds["pure"][i]), "pred_s1": int(preds["s1"][i]), "pred_s2": int(preds["s2"][i]),
                "pixels_u8": (test_x[i, 0].numpy() * 255.0).round().astype(int).tolist(),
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

    (HERE / "l1_jury_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_html(summary, HERE / "l1_jury_showcase.html")
    print(f"[l1_jury_demo] total_weight_bytes={summary['total_weight_bytes']} B")
    print(f"[l1_jury_demo] clean_jury={clean_jury}")
    print(f"[l1_jury_demo] hacked_jury={hacked_jury}")
    print(f"[l1_jury_demo] wrote l1_jury_results.json & l1_jury_showcase.html")


if __name__ == "__main__":
    main()
