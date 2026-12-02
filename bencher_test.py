"""Unit tests for bencher."""

from __future__ import annotations

import csv
import http.client
import io
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

import bencher

_REAL_POPEN = subprocess.Popen


def _make_sample_result() -> dict[str, float | int]:
  """Returns a valid benchmark result dictionary with all standard fields."""
  return {
    field: float(idx + 1) for idx, field in enumerate(bencher.STANDARD_FIELDS)
  }


class BencherTest(unittest.TestCase):
  """Unit tests for the vLLM benchmarking orchestrator."""

  def setUp(self) -> None:
    super().setUp()
    self.temp_dir = self.enterContext(tempfile.TemporaryDirectory())
    self.working_dir = pathlib.Path(self.temp_dir) / 'work'
    self.output_dir = pathlib.Path(self.temp_dir) / 'out'
    self.working_dir.mkdir()
    self.output_dir.mkdir()

  def test_parse_args_defaults_and_flags(self) -> None:
    args = bencher.parse_args(
      [
        '-c',
        'config.json',
        '-o',
        'results.csv',
        '-w',
        str(self.working_dir),
        '--output-dir',
        str(self.output_dir),
        '-d',
        '-k',
        '-i',
        '-t',
        '15',
        '-b',
        '30',
        '-l',
        'mean_ttft_ms',
      ]
    )
    self.assertEqual(args.config_file, 'config.json')
    self.assertEqual(args.output_file, 'results.csv')
    self.assertTrue(args.display)
    self.assertTrue(args.keep_individual_logs)
    self.assertTrue(args.ignore_errors)
    self.assertEqual(args.vllm_startup_timeout, 15)
    self.assertEqual(args.benchmark_timeout, 30)
    self.assertEqual(args.lowest, 'mean_ttft_ms')
    self.assertIsNone(args.highest)

  def test_is_port_in_use(self) -> None:
    mock_socket_cls = self.enterContext(
      mock.patch.object(bencher.socket, 'socket', autospec=True)
    )
    mock_sock = mock_socket_cls.return_value.__enter__.return_value
    mock_sock.connect_ex.return_value = 0
    self.assertTrue(bencher.is_port_in_use(8000))

    mock_sock.connect_ex.return_value = 111
    self.assertFalse(bencher.is_port_in_use(8000))

  def test_is_server_healthy(self) -> None:
    mock_urlopen = self.enterContext(
      mock.patch.object(urllib.request, 'urlopen', autospec=True)
    )
    mock_resp = mock.create_autospec(http.client.HTTPResponse, instance=True)
    mock_resp.status = 200
    mock_urlopen.return_value.__enter__.return_value = mock_resp
    self.assertTrue(bencher.is_server_healthy(8000))

    mock_resp.status = 503
    self.assertFalse(bencher.is_server_healthy(8000))

    mock_urlopen.side_effect = urllib.error.URLError('connection refused')
    self.assertFalse(bencher.is_server_healthy(8000))

  def test_build_combinations_and_non_list_warning(self) -> None:
    self.assertEqual(bencher.build_combinations([], {'a': [1]}), [])

    stdout = io.StringIO()
    with mock.patch('sys.stdout', stdout):
      combos = bencher.build_combinations(
        ['org/model-a', 'org/model-b'],
        {
          'fixed_arguments': '--trust-remote-code',
          'env': {'CUDA_VISIBLE_DEVICES': '0'},
          'max-num-seqs': [16, 32],
          'invalid_scalar': 42,
        },
      )
    self.assertIn(
      "Warning: Value of key 'invalid_scalar' configuration isn't a list",
      stdout.getvalue(),
    )
    self.assertEqual(len(combos), 4)
    self.assertEqual(
      combos[0],
      {'model': 'org/model-a', 'max-num-seqs': 16},
    )

  def test_extract_port(self) -> None:
    self.assertEqual(bencher.extract_port(['vllm', 'serve', 'm']), 8000)
    self.assertEqual(
      bencher.extract_port(['vllm', 'serve', 'm', '--port', '8081']),
      8081,
    )
    self.assertEqual(
      bencher.extract_port(['vllm', 'serve', 'm', '--port=9090']),
      9090,
    )

  def test_build_experiment_plan_requires_accel_count(self) -> None:
    with self.assertRaisesRegex(ValueError, 'accel_count'):
      bencher.build_experiment_plan({'models': ['m1']}, '/usr/bin/vllm')

  def test_build_experiment_plan_groups_by_model_and_server(self) -> None:
    plan_config = {
      'models': ['meta/llama-3', 'google/gemma-2'],
      'accel_count': 4,
      'server': {
        'max-num-seqs': [16, 32],
      },
      'request': {
        'fixed_arguments': '--num-prompts 100',
        'request-rate': [1, 2],
      },
    }
    specs = bencher.build_experiment_plan(plan_config, '/usr/bin/vllm')
    self.assertEqual(len(specs), 8)
    # First 4 experiments should be meta/llama-3 (2 server * 2 request)
    self.assertEqual(specs[0].model, 'meta/llama-3')
    self.assertEqual(specs[0].model_short_name, 'llama-3')
    self.assertEqual(specs[0].port, 8000)
    self.assertIn('--port=8000', specs[0].server_cmdline)
    self.assertIn('--tensor-parallel-size=4', specs[0].server_cmdline)
    self.assertEqual(specs[0].server_cmdline, specs[1].server_cmdline)
    self.assertNotEqual(
      specs[0].request_base_cmdline,
      specs[1].request_base_cmdline,
    )

  def test_build_experiment_plan_respects_custom_port(self) -> None:
    plan_config = {
      'models': ['meta/llama-3'],
      'accel_count': 2,
      'server': {
        'fixed_arguments': '--port 8123',
      },
      'request': {},
    }
    specs = bencher.build_experiment_plan(plan_config, 'vllm')
    self.assertEqual(len(specs), 1)
    self.assertEqual(specs[0].port, 8123)
    self.assertNotIn('--port=8000', specs[0].server_cmdline)

  def test_build_environment(self) -> None:
    env = bencher.build_environment(
      {'env': {'MY_VAR': 123}},
      startup_timeout_minutes=5,
    )
    self.assertEqual(env['MY_VAR'], '123')
    self.assertEqual(env['VLLM_ENGINE_READY_TIMEOUT_S'], '300')

  def test_stop_process_graceful_and_force_kill(self) -> None:
    proc = mock.create_autospec(_REAL_POPEN, instance=True)
    proc.poll.return_value = 0
    bencher.stop_process(proc, 'VLLM')
    proc.terminate.assert_not_called()

    proc.poll.return_value = None
    bencher.stop_process(proc, 'VLLM')
    proc.terminate.assert_called_once()
    proc.wait.assert_called_once_with(timeout=20)

    proc.reset_mock()
    proc.poll.return_value = None
    proc.wait.side_effect = [
      subprocess.TimeoutExpired(cmd='vllm', timeout=20),
      0,
    ]
    bencher.stop_process(proc, 'VLLM')
    proc.kill.assert_called_once()

  def test_wait_for_server_ready_timeout_and_crash(self) -> None:
    self.enterContext(
      mock.patch.object(bencher.time, 'sleep', autospec=True)
    )
    mock_healthy = self.enterContext(
      mock.patch.object(
        bencher, 'is_server_healthy', autospec=True, return_value=False
      )
    )
    proc = mock.create_autospec(_REAL_POPEN, instance=True)
    proc.poll.return_value = None

    # Simulate immediate timeout (timeout_minutes = -1)
    (self.working_dir / 'vllm.log').write_text('server log', encoding='utf-8')
    (self.working_dir / 'vllm.err').write_text('server err', encoding='utf-8')
    self.assertFalse(
      bencher.wait_for_server_ready(
        server_process=proc,
        port=8000,
        timeout_minutes=-1,
        server_cmdline='vllm serve m',
        working_dir=self.working_dir,
        display=True,
        ignore_errors=True,
      )
    )
    with self.assertRaises(SystemExit) as ctx:
      bencher.wait_for_server_ready(
        server_process=proc,
        port=8000,
        timeout_minutes=-1,
        server_cmdline='vllm serve m',
        working_dir=self.working_dir,
        display=False,
        ignore_errors=False,
      )
    self.assertEqual(ctx.exception.code, 1)

    # Simulate process crash during startup
    proc.poll.return_value = 137
    self.assertFalse(
      bencher.wait_for_server_ready(
        server_process=proc,
        port=8000,
        timeout_minutes=10,
        server_cmdline='vllm serve m',
        working_dir=self.working_dir,
        display=True,
        ignore_errors=True,
      )
    )
    with self.assertRaises(SystemExit) as ctx:
      bencher.wait_for_server_ready(
        server_process=proc,
        port=8000,
        timeout_minutes=10,
        server_cmdline='vllm serve m',
        working_dir=self.working_dir,
        display=False,
        ignore_errors=False,
      )
    self.assertEqual(ctx.exception.code, 2)

    # Healthy on first check
    mock_healthy.return_value = True
    self.assertTrue(
      bencher.wait_for_server_ready(
        server_process=proc,
        port=8000,
        timeout_minutes=10,
        server_cmdline='vllm serve m',
        working_dir=self.working_dir,
        display=False,
        ignore_errors=False,
      )
    )

  def test_finalize_model_results_sorting_and_missing_keys(self) -> None:
    row_slow = _make_sample_result()
    row_slow['vllm_cmdline'] = 'vllm slow'
    row_slow['request_cmdline'] = 'req slow'
    row_slow['mean_ttft_ms'] = 50.0
    row_slow['output_throughput'] = 100.0

    row_fast = _make_sample_result()
    row_fast['vllm_cmdline'] = 'vllm fast'
    row_fast['request_cmdline'] = 'req fast'
    row_fast['mean_ttft_ms'] = 10.0
    row_fast['output_throughput'] = 500.0

    results_by_model = {'llama': [row_slow, row_fast]}

    # Sort by lowest mean_ttft_ms
    bencher.finalize_model_results(
      models=['meta/llama', 'meta/empty-model'],
      results_by_model=results_by_model,
      plan_index=1,
      output_dir=self.output_dir,
      output_file='out.csv',
      lowest='mean_ttft_ms',
      highest=None,
    )
    csv_path = self.output_dir / 'llama_1_out.csv'
    self.assertTrue(csv_path.exists())
    with csv_path.open('r', encoding='utf-8') as f:
      rows = list(csv.DictReader(f))
    self.assertEqual(rows[0]['vllm_cmdline'], 'vllm fast')

    # Sort by highest output_throughput
    bencher.finalize_model_results(
      models=['meta/llama'],
      results_by_model={'llama': [row_slow, row_fast]},
      plan_index=1,
      output_dir=self.output_dir,
      output_file='out_high.csv',
      lowest=None,
      highest='output_throughput',
    )
    csv_high = self.output_dir / 'llama_1_out_high.csv'
    with csv_high.open('r', encoding='utf-8') as f:
      rows = list(csv.DictReader(f))
    self.assertEqual(rows[0]['vllm_cmdline'], 'vllm fast')

    # Missing key for lowest -> exit(4)
    with self.assertRaises(SystemExit) as ctx:
      bencher.finalize_model_results(
        models=['meta/llama'],
        results_by_model={'llama': [row_slow]},
        plan_index=1,
        output_dir=self.output_dir,
        output_file='out.csv',
        lowest='nonexistent_key',
        highest=None,
      )
    self.assertEqual(ctx.exception.code, 4)

    # Missing key for highest -> exit(5)
    with self.assertRaises(SystemExit) as ctx:
      bencher.finalize_model_results(
        models=['meta/llama'],
        results_by_model={'llama': [row_slow]},
        plan_index=1,
        output_dir=self.output_dir,
        output_file='out.csv',
        lowest=None,
        highest='nonexistent_key',
      )
    self.assertEqual(ctx.exception.code, 5)

  def test_end_to_end_benchmark_suite_success(self) -> None:
    self.enterContext(
      mock.patch.object(bencher.time, 'sleep', autospec=True)
    )
    self.enterContext(
      mock.patch.object(
        bencher, 'is_port_in_use', autospec=True, return_value=False
      )
    )
    self.enterContext(
      mock.patch.object(
        bencher, 'is_server_healthy', autospec=True, return_value=True
      )
    )
    mock_popen = self.enterContext(
      mock.patch.object(bencher.subprocess, 'Popen', autospec=True)
    )

    def fake_popen(cmd_tokens: list[str], **kwargs: object) -> mock.MagicMock:
      del kwargs
      proc = mock.create_autospec(_REAL_POPEN, instance=True)
      proc.returncode = 0
      if 'bench' in cmd_tokens:
        for token in cmd_tokens:
          if token.startswith('--result-filename='):
            res_path = pathlib.Path(token.split('=', 1)[1])
            res_path.write_text(
              json.dumps(_make_sample_result()),
              encoding='utf-8',
            )
        proc.poll.return_value = 0
      else:
        proc.poll.return_value = None
      proc.communicate.return_value = (b'', b'')
      return proc

    mock_popen.side_effect = fake_popen

    config_file = pathlib.Path(self.temp_dir) / 'plan.json'
    config_file.write_text(
      json.dumps(
        [
          {
            'models': ['org/test-model'],
            'accel_count': 1,
            'server': {'max-num-seqs': [8]},
            'request': {'request-rate': [1]},
          }
        ]
      ),
      encoding='utf-8',
    )

    bencher.main(
      [
        '-c',
        str(config_file),
        '-o',
        'synth.csv',
        '-w',
        str(self.working_dir),
        '--output-dir',
        str(self.output_dir),
        '-d',
      ]
    )

    expected_csv = self.output_dir / 'test-model_1_synth.csv'
    self.assertTrue(expected_csv.exists())
    with expected_csv.open('r', encoding='utf-8') as f:
      rows = list(csv.DictReader(f))
    self.assertEqual(len(rows), 1)
    self.assertIn('--tensor-parallel-size=1', rows[0]['vllm_cmdline'])
    self.assertFalse((self.working_dir / 'vllm.log').exists())

  def test_run_single_experiment_error_paths(self) -> None:
    self.enterContext(
      mock.patch.object(bencher.time, 'sleep', autospec=True)
    )
    spec = bencher.ExperimentSpec(
      model='org/m',
      model_short_name='m',
      server_cmdline='vllm serve org/m --tensor-parallel-size=1 --port=8000',
      request_base_cmdline='vllm bench serve --model org/m --save-result',
      port=8000,
    )
    args = bencher.parse_args(
      [
        '-c',
        'dummy.json',
        '-w',
        str(self.working_dir),
        '--output-dir',
        str(self.output_dir),
        '-i',
        '-d',
        '-b',
        '1',
      ]
    )

    # 1. Port already in use
    with mock.patch.object(
      bencher, 'is_port_in_use', autospec=True, return_value=True
    ):
      res = bencher.run_single_experiment(
        spec=spec,
        plan_index=1,
        total_plans=1,
        exp_index=1,
        total_exps=1,
        env={},
        args=args,
        working_dir=self.working_dir,
      )
      self.assertIsNone(res)

    # 2. Benchmark timeout and non-zero exit code
    self.enterContext(
      mock.patch.object(
        bencher, 'is_port_in_use', autospec=True, return_value=False
      )
    )
    self.enterContext(
      mock.patch.object(
        bencher, 'is_server_healthy', autospec=True, return_value=True
      )
    )
    mock_popen = self.enterContext(
      mock.patch.object(bencher.subprocess, 'Popen', autospec=True)
    )
    server_proc = mock.create_autospec(_REAL_POPEN, instance=True)
    server_proc.poll.return_value = None
    bench_proc = mock.create_autospec(_REAL_POPEN, instance=True)
    bench_proc.poll.return_value = None
    bench_proc.communicate.side_effect = subprocess.TimeoutExpired(
      cmd='vllm bench', timeout=60
    )
    mock_popen.side_effect = [server_proc, bench_proc]

    res = bencher.run_single_experiment(
      spec=spec,
      plan_index=1,
      total_plans=1,
      exp_index=1,
      total_exps=1,
      env={},
      args=args,
      working_dir=self.working_dir,
    )
    self.assertIsNone(res)

    # 3. Non-zero benchmark returncode
    bench_proc_fail = mock.create_autospec(_REAL_POPEN, instance=True)
    bench_proc_fail.returncode = 1
    bench_proc_fail.communicate.return_value = (b'', b'')
    mock_popen.side_effect = [server_proc, bench_proc_fail]

    res = bencher.run_single_experiment(
      spec=spec,
      plan_index=1,
      total_plans=1,
      exp_index=1,
      total_exps=1,
      env={},
      args=args,
      working_dir=self.working_dir,
    )
    self.assertIsNone(res)

    # 4. Missing result file when returncode == 0
    bench_proc_ok = mock.create_autospec(_REAL_POPEN, instance=True)
    bench_proc_ok.returncode = 0
    bench_proc_ok.communicate.return_value = (b'', b'')
    mock_popen.side_effect = [server_proc, bench_proc_ok]

    res = bencher.run_single_experiment(
      spec=spec,
      plan_index=1,
      total_plans=1,
      exp_index=1,
      total_exps=1,
      env={},
      args=args,
      working_dir=self.working_dir,
    )
    self.assertIsNone(res)


if __name__ == '__main__':
  unittest.main()
