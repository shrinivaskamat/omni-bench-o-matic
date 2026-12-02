"""Benchmarking orchestrator for vLLM server and client configurations."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
import dataclasses
import datetime
import glob
import itertools
import json
import os
import pathlib
import shlex
import shutil
import socket
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

STANDARD_FIELDS: tuple[str, ...] = (
  'completed',
  'duration',
  'total_input_tokens',
  'total_output_tokens',
  'request_throughput',
  'output_throughput',
  'total_token_throughput',
  'mean_ttft_ms',
  'median_ttft_ms',
  'p95_ttft_ms',
  'mean_tpot_ms',
  'median_tpot_ms',
  'p95_tpot_ms',
  'mean_itl_ms',
  'median_itl_ms',
  'p95_itl_ms',
  'mean_e2el_ms',
  'median_e2el_ms',
  'p95_e2el_ms',
)

_CSV_FIELDNAMES: tuple[str, ...] = (
  'vllm_cmdline',
  'request_cmdline',
  *STANDARD_FIELDS,
)

_DEFAULT_PORT = 8000
_HEALTH_TIMEOUT_SECONDS = 2
_POLL_INTERVAL_SECONDS = 5
_READY_SETTLE_SECONDS = 5
_COOLDOWN_SECONDS = 10
_TERMINATE_TIMEOUT_SECONDS = 20
_GIB = 2**30
_LOG_FILENAMES: tuple[str, ...] = (
  'vllm.log',
  'vllm.err',
  'bench.log',
  'bench.err',
)


@dataclasses.dataclass(frozen=True)
class ExperimentSpec:
  """A single vLLM server and client benchmark experiment specification.

  Attributes:
    model: Full model identifier from the configuration.
    model_short_name: Short model name used in result filenames.
    server_cmdline: Command string used to launch the vLLM server.
    request_base_cmdline: Command string used to launch the benchmark client,
      excluding the per-run `--result-filename` flag.
    port: TCP port on which the vLLM server listens.
  """

  model: str
  model_short_name: str
  server_cmdline: str
  request_base_cmdline: str
  port: int


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses command-line arguments for the vLLM benchmarker.

  Args:
    argv: Optional sequence of command-line argument strings.

  Returns:
    Parsed argument namespace.
  """
  timestamp = datetime.datetime.now().strftime('%y%m%d%H%M%S')
  parser = argparse.ArgumentParser(description='VLLM Benchmarking-o-matic')
  parser.add_argument('-c', '--config-file', required=True, type=str)
  parser.add_argument(
    '-o',
    '--output-file',
    default=f'synthesis_{timestamp}.csv',
    type=str,
  )
  parser.add_argument('-w', '--working-dir', default='./', type=str)
  parser.add_argument('--output-dir', default='./', type=str)
  parser.add_argument('-d', '--display', action='store_true')
  parser.add_argument('-k', '--keep-individual-logs', action='store_true')
  parser.add_argument('-i', '--ignore-errors', action='store_true')
  parser.add_argument(
    '-t',
    '--vllm-startup-timeout',
    type=int,
    default=10,
    help='in minutes',
  )
  parser.add_argument(
    '-b',
    '--benchmark-timeout',
    type=int,
    default=None,
    help='in minutes',
  )
  group = parser.add_mutually_exclusive_group()
  group.add_argument('-l', '--lowest', type=str, choices=STANDARD_FIELDS)
  group.add_argument('--highest', type=str, choices=STANDARD_FIELDS)
  parser.add_argument(
    '--modality',
    choices=('llm', 'diffusion'),
    default='llm',
    help='Benchmark modality: text LLM (default) or Video/Image Diffusion (vllm-omni)',
  )
  parser.add_argument(
    '--simulate',
    action='store_true',
    help='Use analytical scaling model for --modality=diffusion dry-run & TCO report preview',
  )
  parser.add_argument(
    '--html-report',
    type=str,
    default='',
    help='Output path for the executive HTML TCO report (--modality=diffusion)',
  )
  return parser.parse_args(argv)


def is_port_in_use(port: int) -> bool:
  """Returns whether the local TCP port is currently accepting connections."""
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    return sock.connect_ex(('localhost', port)) == 0


def is_server_healthy(port: int) -> bool:
  """Polls the vLLM HTTP `/health` endpoint and returns True on HTTP 200."""
  url = f'http://localhost:{port}/health'
  try:
    with urllib.request.urlopen(url, timeout=_HEALTH_TIMEOUT_SECONDS) as resp:
      return resp.status == 200
  except (urllib.error.URLError, OSError, ValueError):
    return False


def build_combinations(
  models: Sequence[str],
  section_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
  """Builds the Cartesian product of models and list-valued config parameters.

  Args:
    models: Model names to benchmark.
    section_config: Server or request configuration mapping from the JSON plan.

  Returns:
    List of parameter dictionaries, each containing `'model'` and the expanded
    parameter values.
  """
  if not models:
    return []
  variable_params: list[list[Any]] = []
  param_keys_ordered: list[str] = []
  for key, values in section_config.items():
    if key in ('fixed_arguments', 'env'):
      continue
    if isinstance(values, list):
      variable_params.append(values)
      param_keys_ordered.append(key)
    else:
      print(
        f"Warning: Value of key '{key}' configuration isn't a list, it is"
        ' ignored.'
      )

  iterables_for_product: list[Sequence[Any]] = [models, *variable_params]
  all_combinations: list[dict[str, Any]] = []
  for combo_tuple in itertools.product(*iterables_for_product):
    combination_dict: dict[str, Any] = {'model': combo_tuple[0]}
    for key, value in zip(param_keys_ordered, combo_tuple[1:]):
      combination_dict[key] = value
    all_combinations.append(combination_dict)
  return all_combinations


def extract_port(cmdline_tokens: Sequence[str]) -> int:
  """Extracts the `--port` value from tokens, or returns default 8000."""
  for i, token in enumerate(cmdline_tokens):
    if token == '--port' and i + 1 < len(cmdline_tokens):
      return int(cmdline_tokens[i + 1])
    if token.startswith('--port='):
      return int(token.split('=', 1)[1])
  return _DEFAULT_PORT


def _format_server_cmdline(
  *,
  vllm_bin: str,
  accel_count: int,
  fixed_arguments: str,
  combo: Mapping[str, Any],
) -> str:
  """Formats the `vllm serve` command line for a single configuration."""
  parts = [
    f'{vllm_bin} serve {combo["model"]}',
    f'--tensor-parallel-size={accel_count}',
  ]
  if fixed_arguments:
    parts.append(fixed_arguments)
  for key, value in combo.items():
    if key != 'model':
      parts.append(f'--{key}={value}')

  preliminary = ' '.join(parts)
  tokens = shlex.split(preliminary)
  has_port = any(t == '--port' or t.startswith('--port=') for t in tokens)
  if not has_port:
    parts.append(f'--port={_DEFAULT_PORT}')
  return ' '.join(parts)


def _format_request_cmdline(
  *,
  fixed_arguments: str,
  combo: Mapping[str, Any],
) -> str:
  """Formats the base `vllm bench serve` command line without result path."""
  parts = [f'vllm bench serve --model {combo["model"]} --save-result']
  if fixed_arguments:
    parts.append(fixed_arguments)
  for key, value in combo.items():
    if key != 'model':
      parts.append(f'--{key}={value}')
  return ' '.join(parts)


def build_experiment_plan(
  plan_config: Mapping[str, Any],
  vllm_bin: str,
) -> list[ExperimentSpec]:
  """Builds all valid `(model, server, request)` experiment specifications.

  Args:
    plan_config: Single plan dictionary loaded from the JSON config file.
    vllm_bin: Executable path or name for `vllm`.

  Returns:
    Ordered list of `ExperimentSpec` instances grouped by `(model, server)`.

  Raises:
    ValueError: If `accel_count` is missing from `plan_config`.
  """
  if 'accel_count' not in plan_config or plan_config['accel_count'] is None:
    raise ValueError("Missing mandatory 'accel_count' in plan configuration.")

  accel_count = int(plan_config['accel_count'])
  models: Sequence[str] = plan_config.get('models', [])
  server_configs: Mapping[str, Any] = plan_config.get('server', {})
  request_configs: Mapping[str, Any] = plan_config.get('request', {})

  server_fixed = str(server_configs.get('fixed_arguments', '')).strip()
  request_fixed = str(request_configs.get('fixed_arguments', '')).strip()

  server_combos = build_combinations(models, server_configs)
  request_combos = build_combinations(models, request_configs)

  requests_by_model: dict[str, list[dict[str, Any]]] = {}
  for req_combo in request_combos:
    requests_by_model.setdefault(req_combo['model'], []).append(req_combo)

  experiments: list[ExperimentSpec] = []
  for srv_combo in server_combos:
    model = srv_combo['model']
    model_short = model.split('/')[-1]
    server_cmdline = _format_server_cmdline(
      vllm_bin=vllm_bin,
      accel_count=accel_count,
      fixed_arguments=server_fixed,
      combo=srv_combo,
    )
    port = extract_port(shlex.split(server_cmdline))
    for req_combo in requests_by_model.get(model, []):
      request_base_cmdline = _format_request_cmdline(
        fixed_arguments=request_fixed,
        combo=req_combo,
      )
      experiments.append(
        ExperimentSpec(
          model=model,
          model_short_name=model_short,
          server_cmdline=server_cmdline,
          request_base_cmdline=request_base_cmdline,
          port=port,
        )
      )
  return experiments


def build_environment(
  server_configs: Mapping[str, Any],
  startup_timeout_minutes: int,
) -> dict[str, str]:
  """Builds the subprocess environment dictionary for a plan."""
  env = os.environ.copy()
  custom_env = server_configs.get('env')
  if isinstance(custom_env, Mapping):
    for key, value in custom_env.items():
      env[str(key)] = str(value)
  env['VLLM_ENGINE_READY_TIMEOUT_S'] = str(startup_timeout_minutes * 60)
  return env


def stop_process(process: subprocess.Popen[Any], name: str) -> None:
  """Gracefully terminates a process, force-killing it if unresponsive."""
  if process.poll() is not None:
    return
  print(f'Stopping {name}...')
  process.terminate()
  try:
    process.wait(timeout=_TERMINATE_TIMEOUT_SECONDS)
    print(f'{name} terminated successfully.')
  except subprocess.TimeoutExpired:
    print(f'{name} unresponsive. Forcing kill...')
    process.kill()
    process.wait()
    print(f'{name} force killed.')


def _print_disk_usage(path: str = '/') -> None:
  """Prints disk usage statistics in GiB for the given filesystem path."""
  total, used, free = shutil.disk_usage(path)
  print('Disk usage:')
  print(f'Total: {total // _GIB} GiB')
  print(f'Used: {used // _GIB} GiB')
  print(f'Free: {free // _GIB} GiB')


def _print_log_files(
  working_dir: pathlib.Path,
  log_name: str,
  err_name: str,
) -> None:
  """Prints stdout and stderr log files when `--display` is set."""
  for filename in (log_name, err_name):
    print(f'ERROR: {filename}:')
    file_path = working_dir / filename
    if file_path.exists():
      print(file_path.read_text(encoding='utf-8', errors='replace'))


def wait_for_server_ready(
  *,
  server_process: subprocess.Popen[Any],
  port: int,
  timeout_minutes: int,
  server_cmdline: str,
  working_dir: pathlib.Path,
  display: bool,
  ignore_errors: bool,
) -> bool:
  """Waits for the vLLM server `/health` endpoint to become ready.

  Args:
    server_process: Running `vllm serve` Popen instance.
    port: Local TCP port to poll.
    timeout_minutes: Maximum startup time in minutes.
    server_cmdline: Command string used to launch the server (for diagnostics).
    working_dir: Directory containing `vllm.log` and `vllm.err`.
    display: Whether to dump log files on error.
    ignore_errors: Whether to return False instead of calling `sys.exit`.

  Returns:
    True if the server became healthy, or False if it failed and `ignore_errors`
    is True.
  """
  start_time = datetime.datetime.now()
  timeout_seconds = timeout_minutes * 60
  print('Waiting for VLLM to start...')
  while not is_server_healthy(port):
    time.sleep(_POLL_INTERVAL_SECONDS)
    elapsed = (datetime.datetime.now() - start_time).total_seconds()
    if elapsed > timeout_seconds:
      print(
        f"ERROR: VLLM didn't start after {timeout_minutes} minutes, timeout!"
      )
      print(f'ERROR: VLLM cmdline: {server_cmdline}')
      if display:
        _print_log_files(working_dir, 'vllm.log', 'vllm.err')
      stop_process(server_process, 'VLLM')
      if not ignore_errors:
        sys.exit(1)
      return False

    return_code = server_process.poll()
    if return_code is not None:
      print(
        'ERROR: VLLM crashed on startup! server_process.poll(): '
        f'{return_code}'
      )
      print(f'ERROR: VLLM cmdline: {server_cmdline}')
      if display:
        _print_log_files(working_dir, 'vllm.log', 'vllm.err')
      if not ignore_errors:
        sys.exit(2)
      return False

  return True


def _cleanup_mp4_temp_files() -> None:
  """Removes temporary `/tmp/tmp*.mp4` files, ignoring OS errors."""
  for mp4_path in glob.glob('/tmp/tmp*.mp4'):
    try:
      os.remove(mp4_path)
    except OSError:
      pass


def _cleanup_plan_logs(working_dir: pathlib.Path) -> None:
  """Removes intermediate log files at the end of a clean plan."""
  for filename in _LOG_FILENAMES:
    try:
      (working_dir / filename).unlink(missing_ok=True)
    except OSError:
      pass


def write_csv_results(
  csv_path: pathlib.Path,
  rows: Sequence[Mapping[str, Any]],
) -> None:
  """Writes benchmark synthesis rows to a CSV file in `output_dir`."""
  csv_path.parent.mkdir(parents=True, exist_ok=True)
  with csv_path.open('w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=_CSV_FIELDNAMES)
    writer.writeheader()
    writer.writerows(rows)


def run_single_experiment(
  *,
  spec: ExperimentSpec,
  plan_index: int,
  total_plans: int,
  exp_index: int,
  total_exps: int,
  env: Mapping[str, str],
  args: argparse.Namespace,
  working_dir: pathlib.Path,
) -> dict[str, Any] | None:
  """Executes a single server + benchmark run and returns the parsed result row.

  Args:
    spec: Experiment specification to execute.
    plan_index: 1-based index of the current plan.
    total_plans: Total number of plans in the config file.
    exp_index: 1-based index of the experiment within the current plan.
    total_exps: Total number of experiments in the current plan.
    env: Environment variables for subprocess execution.
    args: Parsed CLI arguments.
    working_dir: Working directory path for logs and temporary result files.

  Returns:
    Parsed synthesis dictionary on success, or None if an error occurred and
    `args.ignore_errors` is True.
  """
  timestamp = datetime.datetime.now().strftime('%y%m%d%H%M%S')
  result_path = (
    working_dir
    / f'result_{spec.model_short_name}_{plan_index}_{timestamp}.json'
  )
  request_cmdline = (
    f'{spec.request_base_cmdline} --result-filename={result_path}'
  )

  print('*' * 100)
  now_str = datetime.datetime.now().strftime('%H:%M:%S')
  print(
    f'Plan {plan_index}/{total_plans}, Experiment number '
    f'{exp_index}/{total_exps} starting at {now_str}'
  )
  _print_disk_usage('/')

  if is_port_in_use(spec.port):
    print(
      f'ERROR: Port {spec.port} is already in use before launching VLLM!'
    )
    print(f'ERROR: VLLM cmdline: {spec.server_cmdline}')
    if not args.ignore_errors:
      sys.exit(2)
    return None

  vllm_log_path = working_dir / 'vllm.log'
  vllm_err_path = working_dir / 'vllm.err'
  bench_log_path = working_dir / 'bench.log'
  bench_err_path = working_dir / 'bench.err'

  for path in (vllm_log_path, vllm_err_path):
    with path.open('a', encoding='utf-8') as f:
      f.write(f'Launching VLLM with: {spec.server_cmdline}\n')
  print(f'Launching VLLM with: {spec.server_cmdline}')

  server_tokens = shlex.split(spec.server_cmdline)
  with (
    vllm_log_path.open('a', encoding='utf-8') as stdout_server,
    vllm_err_path.open('a', encoding='utf-8') as stderr_server,
  ):
    server_process = subprocess.Popen(
      server_tokens,
      env=env,
      executable=server_tokens[0],
      shell=False,
      stdout=stdout_server,
      stderr=stderr_server,
    )
    try:
      if not wait_for_server_ready(
        server_process=server_process,
        port=spec.port,
        timeout_minutes=args.vllm_startup_timeout,
        server_cmdline=spec.server_cmdline,
        working_dir=working_dir,
        display=args.display,
        ignore_errors=args.ignore_errors,
      ):
        return None

      print(f'VLLM is ready, go in {_READY_SETTLE_SECONDS}s!')
      time.sleep(_READY_SETTLE_SECONDS)

      for path in (bench_log_path, bench_err_path):
        with path.open('a', encoding='utf-8') as f:
          f.write(f'Launching benchmark with: {request_cmdline}\n')
      print(f'Launching benchmark with: {request_cmdline}')

      request_tokens = shlex.split(request_cmdline)
      with (
        bench_log_path.open('a', encoding='utf-8') as stdout_request,
        bench_err_path.open('a', encoding='utf-8') as stderr_request,
      ):
        request_process = subprocess.Popen(
          request_tokens,
          env=env,
          shell=False,
          stdout=stdout_request,
          stderr=stderr_request,
        )
        timeout_sec = (
          60 * args.benchmark_timeout
          if args.benchmark_timeout is not None
          else None
        )
        try:
          request_process.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
          print(
            'ERROR: Benchmarking script timeout after '
            f'{timeout_sec} seconds'
          )
          print(f'ERROR: Benchmarking script cmdline: {request_cmdline}')
          stop_process(request_process, 'Benchmarking')
          if not args.ignore_errors:
            sys.exit(3)
          return None

      if request_process.returncode != 0:
        print(
          'ERROR: Benchmarking script failed with exit code '
          f'{request_process.returncode}'
        )
        print(f'ERROR: Benchmarking script cmdline: {request_cmdline}')
        if args.display:
          _print_log_files(working_dir, 'bench.log', 'bench.err')
        if not args.ignore_errors:
          sys.exit(3)
        return None

      print('Done!')
    finally:
      stop_process(server_process, 'VLLM')

  try:
    with result_path.open('r', encoding='utf-8') as f:
      result_data = json.load(f)
  except (OSError, ValueError) as err:
    print(f'ERROR: Failed to read benchmark result file {result_path}: {err}')
    if not args.ignore_errors:
      sys.exit(3)
    return None

  parsed_result: dict[str, Any] = {
    'vllm_cmdline': spec.server_cmdline,
    'request_cmdline': request_cmdline,
  }
  for field in STANDARD_FIELDS:
    parsed_result[field] = result_data[field]

  if args.display:
    print('=' * 100)
    print('Results:')
    for key, val in parsed_result.items():
      print(f'{key}: {val}')
    print('=' * 100)

  if args.keep_individual_logs:
    result_data['vllm_cmdline'] = parsed_result['vllm_cmdline']
    result_data['request_cmdline'] = parsed_result['request_cmdline']
    with result_path.open('w', encoding='utf-8') as f:
      json.dump(result_data, f)
  else:
    result_path.unlink(missing_ok=True)

  _cleanup_mp4_temp_files()

  print(f'Wait for {_COOLDOWN_SECONDS}s')
  time.sleep(_COOLDOWN_SECONDS)
  print('*' * 100)
  return parsed_result


def finalize_model_results(
  *,
  models: Sequence[str],
  results_by_model: Mapping[str, list[dict[str, Any]]],
  plan_index: int,
  output_dir: pathlib.Path,
  output_file: str,
  lowest: str | None,
  highest: str | None,
) -> None:
  """Sorts, displays best case if requested, and writes final CSVs per model."""
  for model in models:
    model_short = model.split('/')[-1]
    synthesis = list(results_by_model.get(model_short, []))
    if not synthesis:
      print(
        f'WARNING: No successful results for model {model_short}, '
        'skipping CSV export.'
      )
      continue

    if lowest is not None or highest is not None:
      print('=' * 100)
      if lowest is not None:
        if lowest not in synthesis[0]:
          keys_str = ', '.join(synthesis[0].keys())
          print(
            f'ERROR: Lowest key {lowest} not found! Should be in {keys_str}'
          )
          sys.exit(4)
        synthesis.sort(key=lambda row: row[lowest])
        print(
          f'Best case with minimum value of {lowest} for model '
          f'{model_short}:'
        )
      elif highest is not None:
        if highest not in synthesis[0]:
          keys_str = ', '.join(synthesis[0].keys())
          print(
            f'ERROR: Highest key {highest} not found! Should be in {keys_str}'
          )
          sys.exit(5)
        synthesis.sort(key=lambda row: row[highest], reverse=True)
        print(
          f'Best case with maximum value of {highest} for model '
          f'{model_short}:'
        )

      best_case = synthesis[0]
      for key, val in best_case.items():
        print(f'{key}: {val}')
      print('=' * 100)

    csv_path = output_dir / f'{model_short}_{plan_index}_{output_file}'
    write_csv_results(csv_path, synthesis)


def run_benchmark_suite(args: argparse.Namespace) -> None:
  """Loads the JSON configuration and executes all benchmark plans."""
  working_dir = pathlib.Path(args.working_dir)
  output_dir = pathlib.Path(args.output_dir)
  working_dir.mkdir(parents=True, exist_ok=True)
  output_dir.mkdir(parents=True, exist_ok=True)

  config_path = pathlib.Path(args.config_file)
  with config_path.open('r', encoding='utf-8') as f:
    config_list: list[dict[str, Any]] = json.load(f)

  vllm_bin = shutil.which('vllm') or 'vllm'
  total_plans = len(config_list)

  for plan_index, plan_config in enumerate(config_list, start=1):
    print(f'Starting plan {plan_index}/{total_plans}')
    experiments = build_experiment_plan(plan_config, vllm_bin)
    server_configs = plan_config.get('server', {})
    env = build_environment(server_configs, args.vllm_startup_timeout)

    for exp_num, spec in enumerate(experiments, start=1):
      timestamp = datetime.datetime.now().strftime('%y%m%d%H%M%S')
      preview_result = (
        working_dir
        / f'result_{spec.model_short_name}_{plan_index}_{timestamp}.json'
      )
      preview_req = (
        f'{spec.request_base_cmdline} --result-filename={preview_result}'
      )
      print(f'Experiment number {exp_num}')
      print(f'VLLM command line: {spec.server_cmdline}')
      print(f'Benchmarking command line: {preview_req}')
      print('#' * 100)

    total_exps = len(experiments)
    print(f"We have {total_exps} experiments to run, let's go!")

    results_by_model: dict[str, list[dict[str, Any]]] = {}
    plan_had_crash = False

    for exp_num, spec in enumerate(experiments, start=1):
      parsed_result = run_single_experiment(
        spec=spec,
        plan_index=plan_index,
        total_plans=total_plans,
        exp_index=exp_num,
        total_exps=total_exps,
        env=env,
        args=args,
        working_dir=working_dir,
      )
      if parsed_result is None:
        plan_had_crash = True
        continue

      model_rows = results_by_model.setdefault(spec.model_short_name, [])
      model_rows.append(parsed_result)
      csv_path = (
        output_dir / f'{spec.model_short_name}_{plan_index}_{args.output_file}'
      )
      write_csv_results(csv_path, model_rows)

    if not args.keep_individual_logs and not plan_had_crash:
      _cleanup_plan_logs(working_dir)

    if plan_had_crash:
      print(
        'WARNING: There were crashes, so keeping vllm.* and bench.* logs, '
        'please have a look!'
      )

    finalize_model_results(
      models=plan_config.get('models', []),
      results_by_model=results_by_model,
      plan_index=plan_index,
      output_dir=output_dir,
      output_file=args.output_file,
      lowest=args.lowest,
      highest=args.highest,
    )
    print(f'Finished experiment {plan_index} of {total_plans}')

  print('Et voila!')


def main(argv: Sequence[str] | None = None) -> None:
  """CLI entrypoint."""
  args = parse_args(argv)
  if getattr(args, 'modality', 'llm') == 'diffusion':
    import diffusion_bench  # pylint: disable=g-import-not-at-top

    diffusion_bench.run_diffusion_suite(args)
    return
  run_benchmark_suite(args)


if __name__ == '__main__':
  main()
