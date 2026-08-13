# llm-benchmark (ollama-benchmark)

LLM Benchmark for Throughput via Ollama (Local LLMs)

Measure how fast your local LLMs _really_ are—with a simple, cross-platform CLI tool that tells you the tokens-per-second truth.

## Installation prerequisites

Working [Ollama](https://ollama.com) installation.

---

## Running from a local clone (no PyPI install)

If you already have this repo on disk, you don't need `pip install llm-benchmark` from PyPI.
You still need the dependencies in a virtual environment, but the package itself is installed
from the checkout in editable mode, so your edits take effect immediately with no reinstall.

### Full walkthrough — benchmarking two models, start to finish

Everything below is a single uninterrupted session, from entering the folder to reading the
results. Requires Ollama already running (`ollama serve`, or the desktop app).

**1. Enter the repo and create the environment (one time only)**

```bash
cd ~/repositories/ollama-benchmark   # wherever you cloned it — the folder holding pyproject.toml
python3 -m venv .venv
source .venv/bin/activate            # Windows: .\.venv\Scripts\activate
pip install -U pip
pip install -e .
```

> **Moved or renamed the repo folder? Delete `.venv` and rerun the block above.** A virtual
> environment bakes in absolute paths, so it breaks as soon as its parent directory moves —
> you'll see `bad interpreter: .../.venv/bin/python3.14: no such file or directory`. The fix is
> `rm -rf .venv` followed by those four commands. Nothing else in the repo cares where it
> lives; the packaged prompt and image files are resolved relative to the installed package.

**2. See which models are on the machine**

```bash
llm_benchmark models
```

```
gemma4:e4b-mlx
gemma4:e2b-mlx
qwen2.5:7b-instruct
granite4:3b
gemma4:e2b
qwen2.5:3b-instruct
gemma3:1b
nomic-embed-text:v1.5
```

**3. Benchmark the models you care about**

```bash
llm_benchmark bench -m gemma3:1b -m qwen2.5:3b-instruct
```

Repeat `-m` once per model, or pass them comma-separated as
`-m "gemma3:1b,qwen2.5:3b-instruct"`. Both forms are equivalent.

**4. Watch it run**

Each model is warmed up once (so model-load time is excluded from the timings), then every
prompt in the suite is timed:

**5. Read the summary and collect the files**

The same Markdown report that gets written to disk is printed at the end:

```
# Local LLM benchmark — 2026-08-13T10:39:03-04:00

- Ollama: `0.32.9`
- Prompts: `custom-model` from `.../llm_benchmark/data/benchmark2.yml` (1 run(s) per prompt)
- cpu: Apple M2
- gpu: Apple M2
- os_version: macOS 26.6.1 (25G76)
- memory: 16.00 GB

| Model | Avg tok/s | Median | Min | Max | Stdev | Prompt tok/s | Avg TTFT (s) | Prompts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma3:1b` | 63.41 | 63.95 | 61.93 | 64.31 | 1.09 | 346.08 | 0.41 | 5 |
| `qwen2.5:3b-instruct` | 37.45 | 37.86 | 35.77 | 37.95 | 0.95 | 341.84 | 0.28 | 5 |

Wrote benchmark_results/benchmark_2026-08-13-103903.json
Wrote benchmark_results/benchmark_2026-08-13-103903.md
```

Two files land in `./benchmark_results/` inside the repo folder:

```bash
ls benchmark_results/
# benchmark_2026-08-13-103903.json   benchmark_2026-08-13-103903.md
```

- The **`.md`** file is the table above — paste it into a doc or a PR.
- The **`.json`** file has every individual prompt run, for graphing or diffing across machines:

```json
{
  "prompt": "Summarize the key differences between classical and operant conditioning in psychology.",
  "response_chars": 2939,
  "wall_seconds": 9.247,
  "load_seconds": 0.343,
  "prompt_tokens": 24,
  "prompt_eval_rate_tps": 339.482,
  "eval_tokens": 583,
  "eval_seconds": 9.317,
  "eval_rate_tps": 62.573,
  "time_to_first_token_seconds": 0.411
}
```

Run it again later and pass `--name` to keep results side by side:
`llm_benchmark bench -m gemma3:1b -m qwen2.5:3b-instruct --name after-ollama-upgrade`

### Benchmark specific models you already have installed

The `bench` command benchmarks an explicit list of models that are **already on the machine**.
It never pulls a model and never uploads anything to a remote server. Results are written to a
folder as both JSON (full per-prompt detail) and Markdown (a summary table).

```bash
# what is installed on this machine?
llm_benchmark models

# benchmark three of them
llm_benchmark bench -m gemma3:1b -m qwen2.5:3b-instruct -m granite4:3b

# comma-separated works too
llm_benchmark bench -m "gemma3:1b,qwen2.5:3b-instruct,granite4:3b"

# no --model at all: benchmark everything installed (slow — it runs the whole suite per model)
llm_benchmark bench
```

By default the report lands in `./benchmark_results/benchmark_<timestamp>.{json,md}`.

If you'd rather not activate the venv, every command above also works as
`.venv/bin/llm_benchmark ...`, or as `.venv/bin/python -m llm_benchmark.main ...`.

#### `bench` options

| Flag | Default | Purpose |
|---|---|---|
| `-m`, `--model` | all installed | Model to test. Repeatable, or comma-separated. A bare name resolves to a tag when unambiguous (`-m gemma3` → `gemma3:1b`). |
| `-o`, `--outdir` | `benchmark_results` | Directory the report is written to. Created if missing. |
| `--name` | `benchmark_<timestamp>` | Report filename stem, so `--name mac-m2` writes `mac-m2.json` / `mac-m2.md`. |
| `--prompts` | packaged `data/benchmark2.yml` | Alternate benchmark YAML file. |
| `--prompt-type` | `custom-model` | Which `modeltypes` entry of the prompts file to use (`instruct`, `question-answer`, `vision-image`, ...). |
| `--runs` | `1` | Repetitions of each prompt. Use `--runs 3` to smooth out noise. |
| `--no-warmup` | warmup on | Skip the throwaway prompt that loads the model before timing begins. |
| `--keep-alive` | ollama default | Passed through to Ollama, e.g. `--keep-alive 0` to unload after every call (measures cold-load cost). |
| `--host` | `http://127.0.0.1:11434` | Ollama server URL, for a remote or non-default port. |

#### Metrics collected

`bench` calls the Ollama API directly rather than scraping `ollama run --verbose`, so each
prompt records: `eval_rate_tps` (generation throughput, the headline number),
`prompt_eval_rate_tps` (prompt ingestion speed), `time_to_first_token_seconds`,
`load_seconds`, token counts, and wall-clock time. Per model, the JSON holds every individual
run plus a summary with average / median / min / max / stdev.

#### Using your own prompts

Point `--prompts` at any YAML with the same shape as `llm_benchmark/data/benchmark2.yml` and
select a section with `--prompt-type`:

```yaml
version: 2.0
modeltypes:
  - type: my-suite
    prompts:
      - prompt: Write a Python function that reverses a linked list.
        keywords: code
      - prompt: Explain CAP theorem in three sentences.
        keywords: explanation
```

```bash
llm_benchmark bench -m gemma3:1b --prompts my_prompts.yml --prompt-type my-suite
```

For vision-capable models (llava family, or anything Ollama reports a `vision` capability for),
a prompt whose `keywords` field lists image filenames present in `llm_benchmark/data/img/` is
run once per image with the image actually attached.

### Running the tests from a clone

```bash
pip install pytest
pytest                                       # requires Ollama running on 127.0.0.1:11434
pytest tests/test_pytest.py::test_hello_world
```

---

## To create a virtual environment via python3 -m venv

```bash
python3 -m venv .venv
## On Linux and macOS
source .venv/bin/activate
## On Windows Powershell or Cmd
.\.venv\Scripts\activate
```

## To create a virtual environment via uv (For uv virtual environments (recommended for Python 3.13))

```bash
uv venv .venv --python 3.13
## On Linux and macOS
source .venv/bin/activate
## On Windows Powershell or Cmd
.\.venv\Scripts\activate
```

## Installation Steps

Depending on your python setup either

```bash
pip install llm-benchmark
```

or

```bash
pipx install llm-benchmark
```

or uv

```bash
uv pip install llm-benchmark
```

## Usage for general users directly

```bash
llm_benchmark run
```

## Installation and Usage in Video format

![llm-benchmark](https://github.com/aidatatools/ollama-benchmark/blob/main/llm-benchmark.gif)

It's tested on Python 3.10 and above.

## ollama installation with the following models installed

7B model can be run on machines with 8GB of RAM

13B model can be run on machines with 16GB of RAM

## Usage explaination

On Windows, Linux, and macOS, it will detect memory RAM size to first download required LLM models.

When memory RAM size is greater than or equal to 4GB, but less than 7GB, it will check if gemma:2b exist. The program implicitly pull the model.

```bash
ollama pull deepseek-r1:1.5b
ollama pull gemma:2b
ollama pull phi:2.7b
ollama pull phi3:3.8b
```

When memory RAM size is greater than 7GB, but less than 15GB, it will check if these models exist. The program implicitly pull these models

```bash
ollama pull phi3:3.8b
ollama pull gemma2:9b
ollama pull mistral:7b
ollama pull llama3.1:8b
ollama pull deepseek-r1:8b
ollama pull llava:7b
```

When memory RAM size is greater than 15GB, but less than 31GB, it will check if these models exist. The program implicitly pull these models

```bash
ollama pull gemma2:9b
ollama pull mistral:7b
ollama pull phi4:14b
ollama pull deepseek-r1:8b
ollama pull deepseek-r1:14b
ollama pull llava:7b
ollama pull llava:13b
```

When memory RAM size is greater than 31GB, it will check if these models exist. The program implicitly pull these models

```bash
ollama pull phi4:14b
ollama pull deepseek-r1:14b
ollama pull gpt-oss:20b
```

## Python Poetry manually(advanced) installation

<https://python-poetry.org/docs/#installing-manually>

## For developers to develop new features on Windows Powershell or on Ubuntu Linux or macOS

```bash
python3 -m venv .venv
. ./.venv/bin/activate
pip install -U pip setuptools
pip install poetry
```

## Usage in Python virtual environment

```bash
poetry shell
poetry install
llm_benchmark hello jason
```

### Example #1 send systeminfo and benchmark results to a remote server

```bash
llm_benchmark run
```

### Example #2 Do not send systeminfo and benchmark results to a remote server

```bash
llm_benchmark run --no-sendinfo
```

### Example #3 Benchmark run on explicitly given the path to the ollama executable (When you built your own developer version of ollama)

```bash
llm_benchmark run --ollamabin=~/code/ollama/ollama
```

### Example #4 run custom benchmark models

1. Create a custom benchmark file like following yaml format, replace with your own benchmark models, remember to use double quote for your model name

```yaml
file_name: "custombenchmarkmodels.yml"
version: 2.0.custom
models:
  - model: "deepseek-r1:1.5b"
  - model: "qwen:0.5b"
```

2. run with the flag and point to the path of custombenchmarkmodels.yml

```bash
llm_benchmark run --custombenchmark=path/to/custombenchmarkmodels.yml
```

## Reference

[Ollama](https://ollama.com)
