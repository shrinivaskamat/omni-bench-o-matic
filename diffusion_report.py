"""Executive HTML TCO & Diffusion Scaling Report Generator for Omni-Bench-O-Matic."""

from __future__ import annotations

import html
import pathlib
from typing import Any, Mapping, Sequence


def generate_diffusion_html_report(
    rows: Sequence[Mapping[str, Any]],
    output_path: pathlib.Path,
    title: str = "Omni-Bench-O-Matic | Video & Image Diffusion TCO Report",
) -> pathlib.Path:
  """Generates a standalone executive HTML report comparing TPU v6e-8/v7x-8 vs 4x B200."""
  best_row = min(rows, key=lambda r: float(r["cost_per_1k_clips_usd"])) if rows else None
  b200_baseline_cost = 48.00  # Reference 4x NVIDIA B200 $/1k 720p clips baseline
  best_tpu_cost = float(best_row["cost_per_1k_clips_usd"]) if best_row else 0.0
  savings_pct = (
      round((1.0 - best_tpu_cost / b200_baseline_cost) * 100.0, 1)
      if best_row and b200_baseline_cost > 0
      else 0.0
  )

  table_rows_html = []
  for r in rows:
    table_rows_html.append(
        "<tr>"
        f"<td><strong>{html.escape(str(r['model']))}</strong></td>"
        f"<td>{html.escape(str(r['hardware']))}</td>"
        f"<td>{html.escape(str(r['resolution']))} ({r['num_frames']}f)</td>"
        f"<td>CFG={r['cfg_parallel']} &times; Ulysses={r['ulysses_degree']}</td>"
        f"<td>{'ON' if r['vae_slicing'] else 'OFF'}</td>"
        f"<td>{float(r['cold_xla_compile_sec']):.1f}s</td>"
        f"<td>{float(r['warm_step_sec']):.3f}s/step</td>"
        f"<td>{float(r['vae_decode_sec']):.2f}s</td>"
        f"<td><strong>{float(r['e2e_clip_sec']):.2f}s</strong></td>"
        f"<td>{float(r['clips_per_hour']):.1f}</td>"
        f"<td><strong>${float(r['cost_per_1k_clips_usd']):.2f}</strong></td>"
        f"<td>{float(r['psnr_db']):.1f} dB / {float(r['ssim']):.4f}</td>"
        "</tr>"
    )

  html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 32px; background: #0f172a; color: #e2e8f0; }}
    h1 {{ color: #38bdf8; margin-bottom: 4px; }}
    .subtitle {{ color: #94a3b8; margin-bottom: 24px; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-bottom: 28px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
    .card-label {{ font-size: 12px; text-transform: uppercase; color: #94a3b8; }}
    .card-val {{ font-size: 26px; font-weight: 700; color: #38bdf8; margin-top: 6px; }}
    .card-val.green {{ color: #4ade80; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; font-size: 13px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; }}
    th {{ background: #0b1220; color: #94a3b8; font-weight: 600; }}
    tr:hover {{ background: #26354d; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">CFG &times; Ulysses Scaling, Cold XLA Compile vs. Warm s/step vs. VAE Decode, and $/1,000 Clips TCO vs. 4&times; NVIDIA B200</div>
  <div class="cards">
    <div class="card">
      <div class="card-label">Best TPU Cost / 1k Clips</div>
      <div class="card-val green">${best_tpu_cost:.2f}</div>
    </div>
    <div class="card">
      <div class="card-label">4&times; B200 Baseline / 1k Clips</div>
      <div class="card-val">${b200_baseline_cost:.2f}</div>
    </div>
    <div class="card">
      <div class="card-label">Projected TCO Savings</div>
      <div class="card-val green">{savings_pct:.1f}%</div>
    </div>
    <div class="card">
      <div class="card-label">Configurations Swept</div>
      <div class="card-val">{len(rows)}</div>
    </div>
  </div>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th>Hardware</th>
        <th>Resolution</th>
        <th>Parallelism</th>
        <th>VAE Slicing</th>
        <th>Cold XLA</th>
        <th>Warm s/step</th>
        <th>VAE Decode</th>
        <th>E2E Clip</th>
        <th>Clips/hr</th>
        <th>$/1k Clips</th>
        <th>PSNR / SSIM</th>
      </tr>
    </thead>
    <tbody>
      {"".join(table_rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
  output_path.parent.mkdir(parents=True, exist_ok=True)
  output_path.write_text(html_doc, encoding="utf-8")
  return output_path
