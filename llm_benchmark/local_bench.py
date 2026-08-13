"""Benchmark an explicit list of locally-installed models and dump the results to a file.

Unlike run_benchmark.py, this module does not shell out to `ollama run --verbose` and
scrape stderr. It calls the Ollama HTTP API directly, so the timing counters
(eval_count, eval_duration, ...) come back as structured numbers.
"""

import datetime
import json
import platform
import statistics
import time
from importlib.resources import files

import ollama
import yaml

DEFAULT_PROMPT_TYPE = 'custom-model'
NS_PER_S = 1_000_000_000


def parse_yaml(yaml_file_path):
    with open(yaml_file_path, 'r', encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def get_client(host=None):
    return ollama.Client(host=host) if host else ollama.Client()


def list_local_models(client):
    """Names of every model installed on this machine, e.g. ['gemma3:1b', ...]."""
    listed = client.list()
    names = []
    for m in listed.get('models', []) if isinstance(listed, dict) else listed.models:
        name = m.get('model') or m.get('name') if isinstance(m, dict) else (m.model or m.name)
        if name:
            names.append(name)
    return names


def resolve_models(requested, available):
    """Match each requested model against what is installed.

    Accepts an exact match first, then a unique ':latest'-less or prefix match, so
    `-m gemma3` finds `gemma3:1b` when that is the only gemma3 installed.
    Returns (resolved_names, unresolved_requests).
    """
    resolved, missing = [], []
    for want in requested:
        if want in available:
            resolved.append(want)
            continue
        candidates = [a for a in available if a == f"{want}:latest" or a.startswith(f"{want}:")]
        if len(candidates) == 1:
            resolved.append(candidates[0])
        else:
            missing.append(want)
    return resolved, missing


def load_prompts(prompts_file_path=None, prompt_type=DEFAULT_PROMPT_TYPE):
    """Return the prompt dicts for one modeltype out of a benchmark YAML file."""
    if prompts_file_path is None:
        prompts_file_path = str(files('llm_benchmark').joinpath('data/benchmark2.yml'))
    benchmark_dict = parse_yaml(prompts_file_path)
    for one_model_type in benchmark_dict['modeltypes']:
        if one_model_type['type'] == prompt_type:
            return one_model_type.get('prompts') or [], prompts_file_path
    raise ValueError(
        f"modeltype '{prompt_type}' not found in {prompts_file_path}. "
        f"Available: {[t['type'] for t in benchmark_dict['modeltypes']]}"
    )


def is_vision_model(model_name, client=None):
    if model_name.split(':')[0].lower() in ('llava', 'bakllava', 'llava-llama3', 'llava-phi3'):
        return True
    if client is not None:
        try:
            caps = client.show(model_name).get('capabilities') or []
            return 'vision' in caps
        except Exception:
            pass
    return False


def sample_images(keywords):
    """Resolve a comma-separated `keywords` field into packaged data/img paths."""
    paths = []
    for name in (keywords or '').split(','):
        name = name.strip()
        if name.endswith(('.jpg', '.jpeg', '.png')):
            paths.append(str(files('llm_benchmark').joinpath(f'data/img/{name}')))
    return paths


def run_one_prompt(client, model_name, prompt, images=None, keep_alive=None):
    """Single generate call; returns the metrics dict for it."""
    started = time.perf_counter()
    kwargs = {'model': model_name, 'prompt': prompt, 'stream': False}
    if images:
        kwargs['images'] = images
    if keep_alive is not None:
        kwargs['keep_alive'] = keep_alive
    response = client.generate(**kwargs)
    wall_s = time.perf_counter() - started

    r = dict(response)
    eval_count = int(r.get('eval_count') or 0)
    eval_duration = int(r.get('eval_duration') or 0)
    prompt_eval_count = int(r.get('prompt_eval_count') or 0)
    prompt_eval_duration = int(r.get('prompt_eval_duration') or 0)
    load_duration = int(r.get('load_duration') or 0)
    total_duration = int(r.get('total_duration') or 0)

    return {
        'prompt': prompt,
        'images': images or [],
        'response_chars': len(r.get('response') or ''),
        'wall_seconds': round(wall_s, 3),
        'load_seconds': round(load_duration / NS_PER_S, 3),
        'total_seconds': round(total_duration / NS_PER_S, 3),
        'prompt_tokens': prompt_eval_count,
        'prompt_eval_seconds': round(prompt_eval_duration / NS_PER_S, 3),
        'prompt_eval_rate_tps': round(prompt_eval_count / (prompt_eval_duration / NS_PER_S), 3)
        if prompt_eval_duration else None,
        'eval_tokens': eval_count,
        'eval_seconds': round(eval_duration / NS_PER_S, 3),
        'eval_rate_tps': round(eval_count / (eval_duration / NS_PER_S), 3) if eval_duration else None,
        'time_to_first_token_seconds': round((load_duration + prompt_eval_duration) / NS_PER_S, 3),
    }


def summarize(runs):
    rates = [r['eval_rate_tps'] for r in runs if r['eval_rate_tps']]
    prompt_rates = [r['prompt_eval_rate_tps'] for r in runs if r['prompt_eval_rate_tps']]
    ttfts = [r['time_to_first_token_seconds'] for r in runs if r['time_to_first_token_seconds'] is not None]
    if not rates:
        return {'prompts_run': len(runs), 'eval_rate_tps_avg': None}
    return {
        'prompts_run': len(runs),
        'eval_rate_tps_avg': round(statistics.fmean(rates), 3),
        'eval_rate_tps_median': round(statistics.median(rates), 3),
        'eval_rate_tps_min': round(min(rates), 3),
        'eval_rate_tps_max': round(max(rates), 3),
        'eval_rate_tps_stdev': round(statistics.stdev(rates), 3) if len(rates) > 1 else 0.0,
        'prompt_eval_rate_tps_avg': round(statistics.fmean(prompt_rates), 3) if prompt_rates else None,
        'time_to_first_token_seconds_avg': round(statistics.fmean(ttfts), 3) if ttfts else None,
        'total_eval_tokens': sum(r['eval_tokens'] for r in runs),
        'total_eval_seconds': round(sum(r['eval_seconds'] for r in runs), 3),
    }


def benchmark_models(model_names, prompts, client, runs_per_prompt=1, warmup=True,
                     keep_alive=None, on_event=print):
    """Run every prompt against every model. Returns {model_name: {...}}."""
    results = {}
    for model_name in model_names:
        on_event(f"\n=== {model_name} ===")
        vision = is_vision_model(model_name, client)
        runs, errors = [], []

        if warmup:
            on_event("  warmup ...")
            try:
                run_one_prompt(client, model_name, 'Say OK.', keep_alive=keep_alive)
            except Exception as e:
                on_event(f"  warmup failed: {e}")

        for one_prompt in prompts:
            prompt_text = one_prompt['prompt']
            images = sample_images(one_prompt.get('keywords')) if vision else []
            targets = [[img] for img in images] if images else [None]

            for image_set in targets:
                for _ in range(runs_per_prompt):
                    label = prompt_text if not image_set else f"{prompt_text} [{image_set[0].split('/')[-1]}]"
                    on_event(f"  prompt: {label[:90]}")
                    try:
                        run = run_one_prompt(client, model_name, prompt_text,
                                             images=image_set, keep_alive=keep_alive)
                    except Exception as e:
                        on_event(f"    ERROR: {e}")
                        errors.append({'prompt': prompt_text, 'error': str(e)})
                        continue
                    on_event(f"    {run['eval_rate_tps']} tokens/s "
                             f"({run['eval_tokens']} tokens in {run['eval_seconds']}s, "
                             f"ttft {run['time_to_first_token_seconds']}s)")
                    runs.append(run)

        summary = summarize(runs)
        results[model_name] = {'vision': vision, 'summary': summary, 'runs': runs, 'errors': errors}
        on_event(f"  -> average eval rate: {summary.get('eval_rate_tps_avg')} tokens/s")
    return results


def build_report(results, sys_info, prompts_file_path, prompt_type, runs_per_prompt, ollama_version):
    return {
        'schema': 'llm-benchmark/local-bench/1',
        'generated_at': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        'ollama_version': ollama_version,
        'python_version': platform.python_version(),
        'prompt_set': {'file': prompts_file_path, 'type': prompt_type,
                       'runs_per_prompt': runs_per_prompt},
        'system': sys_info,
        'leaderboard': sorted(
            [{'model': m, 'eval_rate_tps_avg': d['summary'].get('eval_rate_tps_avg')}
             for m, d in results.items()],
            key=lambda x: (x['eval_rate_tps_avg'] is None, -(x['eval_rate_tps_avg'] or 0)),
        ),
        'models': results,
    }


def render_markdown(report):
    lines = [
        f"# Local LLM benchmark — {report['generated_at']}",
        "",
        f"- Ollama: `{report['ollama_version']}`",
        f"- Prompts: `{report['prompt_set']['type']}` from `{report['prompt_set']['file']}` "
        f"({report['prompt_set']['runs_per_prompt']} run(s) per prompt)",
    ]
    sysinfo = report.get('system') or {}
    for key in ('cpu', 'gpu', 'os_version'):
        if sysinfo.get(key):
            lines.append(f"- {key}: {str(sysinfo[key]).strip()}")
    if sysinfo.get('memory'):
        lines.append(f"- memory: {sysinfo['memory']:.2f} GB")

    lines += [
        "",
        "| Model | Avg tok/s | Median | Min | Max | Stdev | Prompt tok/s | Avg TTFT (s) | Prompts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in report['leaderboard']:
        s = report['models'][entry['model']]['summary']

        def fmt(key):
            v = s.get(key)
            return '—' if v is None else f"{v:.2f}"

        lines.append(
            f"| `{entry['model']}` | {fmt('eval_rate_tps_avg')} | {fmt('eval_rate_tps_median')} | "
            f"{fmt('eval_rate_tps_min')} | {fmt('eval_rate_tps_max')} | {fmt('eval_rate_tps_stdev')} | "
            f"{fmt('prompt_eval_rate_tps_avg')} | {fmt('time_to_first_token_seconds_avg')} | "
            f"{s.get('prompts_run', 0)} |"
        )

    for model_name, data in report['models'].items():
        if data['errors']:
            lines += ["", f"### Errors — `{model_name}`"]
            lines += [f"- {e['error']}" for e in data['errors']]
    lines.append("")
    return '\n'.join(lines)


def write_report(report, out_dir, stem=None):
    """Write <stem>.json and <stem>.md into out_dir; returns both paths."""
    from pathlib import Path

    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)
    stem = stem or f"benchmark_{datetime.datetime.now().strftime('%Y-%m-%d-%H%M%S')}"

    json_path = out_path / f"{stem}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding='utf-8')

    md_path = out_path / f"{stem}.md"
    md_path.write_text(render_markdown(report), encoding='utf-8')
    return json_path, md_path
