# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`llm_benchmark` — a Typer CLI (PyPI: `llm-benchmark`) that measures tokens/sec throughput of local LLMs by shelling out to the `ollama` binary and parsing its `--verbose` timing output. Published to PyPI on `v*` tags via `.github/workflows/python-publish.yml`.

The git repo root is the directory containing this file (`~/repositories/ollama-benchmark` as
currently checked out). It has no parent wrapper directory — it was moved up out of one, so
treat any absolute path referencing `llmBenchmarking/` as stale.

## Commands

```bash
# dev environment — a local `.venv` with an editable install is what's in use here
python3 -m venv .venv && . ./.venv/bin/activate
pip install -U pip && pip install -e .

# `.venv` hardcodes absolute paths: if the repo folder is ever moved or renamed,
# `rm -rf .venv` and recreate it, or every entry point dies with "bad interpreter".

# poetry remains the upstream dependency source of truth
pip install poetry && poetry install

# run the CLI
llm_benchmark models                                # list models installed locally
llm_benchmark bench -m gemma3:1b -m granite4:3b     # benchmark named local models -> ./benchmark_results/
llm_benchmark run                                   # auto-select models by RAM, upload results
llm_benchmark run --no-sendinfo                     # skip upload to llm.aidatatools.com
llm_benchmark run --ollamabin=~/code/ollama/ollama  # custom ollama build
llm_benchmark run --custombenchmark=path/to/models.yml
llm_benchmark sysinfo

# tests (require a live Ollama on 127.0.0.1:11434)
pytest
pytest tests/test_pytest.py::test_hello_world

# individual modules are also runnable as scripts with argparse flags, e.g.
python llm_benchmark/run_benchmark.py -m llm_benchmark/data/benchmark_models_8gb_ram.yml \
  -b llm_benchmark/data/benchmark2.yml -t instruct
```

No linter or formatter is configured.

## Dependency versions live in three places

`pyproject.toml` (poetry, caret ranges), `setup.py` (`install_requires`, pinned `==`), and `requirements.txt` (fully pinned lock-style). The version string is duplicated in `pyproject.toml` and `setup.py`. A dependency or version bump must be applied to all of them consistently.

## Architecture

`main.py` is the only Typer app. It hosts two independent benchmark paths.

### Path A — `bench` / `models` (local, added on top of upstream)

`local_bench.py` benchmarks an explicit list of already-installed models. It talks to the
Ollama **HTTP API** via the `ollama` client (`client.generate(stream=False)`) instead of
scraping `ollama run --verbose`, so timings come back as structured nanosecond counters. It
never pulls and never uploads. Results go to `<outdir>/<stem>.json` (full per-prompt detail)
and `<outdir>/<stem>.md` (summary table). Prompts default to the `custom-model` modeltype of
the packaged `data/benchmark2.yml`, overridable with `--prompts` / `--prompt-type`.

Module layout: `resolve_models` (fuzzy tag matching against `list_local_models`) →
`load_prompts` → `benchmark_models` → `summarize` → `build_report` → `render_markdown` /
`write_report`. Each stage is independently callable, so new output formats or selection
rules should slot in rather than extend `main.py`.

### Path B — `run` (upstream behavior, unchanged)

`run` orchestrates:

1. `systeminfo/sysmain.get_extra()` — per-OS (Darwin/Linux/Windows) shellouts (`system_profiler`, `lscpu`, `rocminfo`, `nvidia-smi`, PowerShell `Get-WmiObject`) to produce `{memory, cpu, gpu, os_version, system_name}`. Wrapped in a bare `except`, so failures silently yield a partial dict.
2. Detected RAM picks one of `data/benchmark_models_{2,3,4,8,16,32}gb_ram.yml` (the tiering thresholds are hardcoded in `main.py`; the README documents them and must be updated together).
3. `check_models.pull_models()` — `ollama.pull()` for every model in that file.
4. `run_benchmark.run_benchmark()` is called once per *model type*: `instruct`, `question-answer`, `vision-image`, `instruction-question-answer-code-generation` (or the single `custom-model` type when `--custombenchmark` is given, which also forces `--no-sendinfo`).
5. `security_connection/connection.py` POSTs results and system info to `https://llm.aidatatools.com`, keyed by a UUIDv5 derived from `system|cpu|gpu|memory` (`sysmain.get_uuid()`), so the same hardware produces a stable anonymous ID.

### The two YAML axes

- **models files** (`data/benchmark_models_*gb_ram.yml`) — a flat `models:` list; acts as an *allow-list* of what may run on this machine.
- **benchmark file** (`data/benchmark2.yml`, the one `main.py` uses; `benchmark1.yml` is the older v1.0 kept for reference) — `modeltypes:` where each type carries its own `models:` list and `prompts:`.

`run_benchmark` intersects the two: a model runs only if it appears in *both* the RAM-tier models file and the requested modeltype. Adding a model therefore requires editing both files. For `custom-model`, the user's models are injected into the `custom-model` modeltype at runtime.

### Throughput measurement (path B only)

Each prompt is a `subprocess.run([ollamabin, 'run', model, prompt, '--verbose'])`; the eval rate is scraped from stderr with the fixed slice `float(line[-20:-8])` on lines containing `eval rate` but not `prompt`. This is brittle against any change in Ollama's verbose output formatting. Per-model results are averaged and returned as `{model_name: "12.34"}`. A new `log_<timestamp>.log` file is written into the *current working directory* for each model.

Models whose name starts with `llava` take the vision path: `keywords` is a comma-separated list of filenames under `data/img/`, resolved via `importlib.resources.files`. Note the resolved image path is built into a `prompt` variable that is then not passed to the subprocess — the vision prompt currently runs without the image.

### Vestigial modules

`query_llm.py` (direct `/api/generate` HTTP call) and `run_benchmark_one.py` are standalone scripts not imported by the CLI. `security_connection/security.py` is empty.
