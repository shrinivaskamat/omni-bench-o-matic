"""Unit and integration tests for Omni-Bench-O-Matic (--modality=diffusion)."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import bencher
import diffusion_bench


class DiffusionBenchTest(unittest.TestCase):

  def test_build_diffusion_matrix_enforces_cfg_times_ulysses_limit(self) -> None:
    plan = {
        "models": ["Wan-AI/Wan2.2-T2V-14B-Diffusers"],
        "accel_count": 8,
        "hardwares": ["TPU v6e-8 Spot"],
        "resolutions": ["720p_16_9"],
        "num_frames": [49],
        "denoising_steps": [30],
        "cfg_parallel": [1, 2],
        "ulysses_degree": [1, 2, 4, 8],
        "vae_slicing": [True],
    }
    specs = diffusion_bench.build_diffusion_matrix(plan)
    # Valid (cfg, ulysses) <= 8: (1,1), (1,2), (1,4), (1,8), (2,1), (2,2), (2,4) => 7 combos
    self.assertEqual(len(specs), 7)
    for spec in specs:
      self.assertLessEqual(spec.cfg_parallel * spec.ulysses_degree, 8)

  def test_evaluate_diffusion_run_computes_tco_and_latency_breakdown(self) -> None:
    spec_spot = diffusion_bench.DiffusionRunSpec(
        model="Wan-AI/Wan2.2-T2V-14B-Diffusers",
        hardware="TPU v6e-8 Spot",
        accel_count=8,
        resolution="720p_16_9",
        num_frames=49,
        denoising_steps=30,
        cfg_parallel=2,
        ulysses_degree=4,
        vae_slicing=True,
    )
    spec_b200 = diffusion_bench.DiffusionRunSpec(
        model="Wan-AI/Wan2.2-T2V-14B-Diffusers",
        hardware="4x NVIDIA B200 (fal.ai baseline)",
        accel_count=4,
        resolution="720p_16_9",
        num_frames=49,
        denoising_steps=30,
        cfg_parallel=2,
        ulysses_degree=2,
        vae_slicing=True,
    )
    res_spot = diffusion_bench.evaluate_diffusion_run(spec_spot, simulate=True)
    res_b200 = diffusion_bench.evaluate_diffusion_run(spec_b200, simulate=True)

    self.assertGreater(res_spot["clips_per_hour"], 0)
    self.assertGreater(res_spot["cold_xla_compile_sec"], res_spot["e2e_clip_sec"])
    # TPU v6e-8 Spot should beat 4x NVIDIA B200 on $/1,000 clips
    self.assertLess(res_spot["cost_per_1k_clips_usd"], res_b200["cost_per_1k_clips_usd"])

  def test_bencher_cli_modality_diffusion_generates_csv_and_html_report(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      out_dir = pathlib.Path(tmpdir)
      cfg_path = out_dir / "plan.json"
      cfg_path.write_text(
          json.dumps([{
              "models": ["Wan-AI/Wan2.2-T2V-14B-Diffusers"],
              "accel_count": 8,
              "hardwares": ["TPU v6e-8 Spot", "4x NVIDIA B200 (fal.ai baseline)"],
              "resolutions": ["720p_16_9"],
              "num_frames": [49],
              "denoising_steps": [30],
              "cfg_parallel": [2],
              "ulysses_degree": [4],
              "vae_slicing": [True],
          }]),
          encoding="utf-8",
      )
      html_path = out_dir / "report.html"
      bencher.main([
          "-c",
          str(cfg_path),
          "--modality=diffusion",
          "--simulate",
          "--output-dir",
          str(out_dir),
          "-o",
          "test.csv",
          "--html-report",
          str(html_path),
      ])
      self.assertTrue((out_dir / "diffusion_test.csv").exists())
      self.assertTrue(html_path.exists())
      html_text = html_path.read_text(encoding="utf-8")
      self.assertIn("TPU v6e-8 Spot", html_text)
      self.assertIn("$/1k Clips", html_text)


if __name__ == "__main__":
  unittest.main()
