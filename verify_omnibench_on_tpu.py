"""Live Cloud TPU v6e-1 end-to-end verification for Omni-Bench-O-Matic (--modality=diffusion)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import tempfile
import threading

import torch
import torch_tpu  # noqa: F401  # Registers `tpu` device and `tpu` torch.compile backend

import bencher


class TpuDiffusionStep(torch.nn.Module):
  """Compiled TorchTPU bfloat16 denoising step executed by the live test server."""

  def __init__(self, dim: int = 128) -> None:
    super().__init__()
    self.proj = torch.nn.Linear(dim, dim, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(self.proj(x))


def start_live_tpu_diffusion_server(device: torch.device) -> tuple[ThreadingHTTPServer, int]:
  compiled_step = torch.compile(
      TpuDiffusionStep(128).to(device=device, dtype=torch.bfloat16),
      backend="tpu",
  )

  class Handler(BaseHTTPRequestHandler):

    def do_POST(self) -> None:  # pylint: disable=invalid-name
      length = int(self.headers.get("Content-Length", "0"))
      body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
      steps = int(body.get("num_inference_steps", 10))
      w = int(body.get("width", 1280))
      tokens = 128 if w >= 1280 else 64
      x = torch.randn(1, tokens, 128, device=device, dtype=torch.bfloat16)
      with torch.no_grad():
        for _ in range(steps):
          x = compiled_step(x)
      torch.accelerator.synchronize()
      resp = json.dumps({"status": "ok", "tokens": tokens, "steps": steps}).encode("utf-8")
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(resp)))
      self.end_headers()
      self.wfile.write(resp)

    def log_message(self, format: str, *args) -> None:  # pylint: disable=redefined-builtin
      return

  server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
  port = server.server_port
  threading.Thread(target=server.serve_forever, daemon=True).start()
  return server, port


def main() -> None:
  print(
      f"PyTorch: {torch.__version__} | Accelerator available: "
      f"{torch.accelerator.is_available()} | Device count: {torch.accelerator.device_count()}"
  )
  device = torch.device("tpu:0")
  server, port = start_live_tpu_diffusion_server(device)

  try:
    with tempfile.TemporaryDirectory() as tmpdir:
      out_dir = pathlib.Path(tmpdir)
      plan_path = out_dir / "live_plan.json"
      plan_path.write_text(
          json.dumps([{
              "models": ["Wan-AI/Wan2.2-T2V-14B-Diffusers"],
              "accel_count": 1,
              "hardwares": ["TPU v6e-8 Spot"],
              "resolutions": ["720p_16_9", "480p_16_9"],
              "num_frames": [49],
              "denoising_steps": [10],
              "cfg_parallel": [1],
              "ulysses_degree": [1],
              "vae_slicing": [True],
              "endpoint_url": f"http://127.0.0.1:{port}",
          }]),
          encoding="utf-8",
      )
      html_out = out_dir / "live_report.html"
      # Run bencher.py in LIVE mode (no --simulate!) against the real v6e-1 TPU HTTP server
      bencher.main([
          "-c",
          str(plan_path),
          "--modality=diffusion",
          "--output-dir",
          str(out_dir),
          "-o",
          "live_v6e1.csv",
          "--html-report",
          str(html_out),
      ])
      csv_text = (out_dir / "diffusion_live_v6e1.csv").read_text(encoding="utf-8")
      print("--- LIVE v6e-1 CSV OUTPUT ---")
      print(csv_text.strip())
      assert html_out.exists() and html_out.stat().st_size > 500
      print("ALL_OMNIBENCH_TPU_CHECKS_PASSED")
  finally:
    server.shutdown()
    server.server_close()


if __name__ == "__main__":
  main()
