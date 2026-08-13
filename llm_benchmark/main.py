import typer, base64
from typing import List, Optional
from llm_benchmark import check_models
from llm_benchmark import check_ollama
from llm_benchmark import local_bench
from llm_benchmark import run_benchmark

from .systeminfo import sysmain

from .security_connection import connection

from importlib.resources import files


app = typer.Typer()

@app.command()
def hello(name: str):
    print(f"Hello {name}!")
    

@app.command()
def run(
    ollamabin: str = typer.Option('ollama', "--ollamabin"),
    sendinfo: bool = typer.Option(True, "--sendinfo/--no-sendinfo"),
    custombenchmark: str = typer.Option(None, "--custombenchmark")
):
    sys_info = sysmain.get_extra()
    print(f"Total memory size : {sys_info['memory']:.2f} GB") 
    print(f"cpu_info: {sys_info['cpu']}")
    print(f"gpu_info: {sys_info['gpu']}")
    print(f"os_version: {sys_info['os_version']}")

    ollama_version = check_ollama.check_ollama_version(ollamabin)
    print(f"ollama_version: {ollama_version}")
    print('-'*10)

    ft_mem_size = float(f"{sys_info['memory']:.2f}")

    if custombenchmark:
        models_file_path = custombenchmark
        sendinfo = False
        print(f"running custom benchmark from models_file_path: {models_file_path}")
        print(f"Disabling sendinfo for custom benchmark")
    else:
        models_file_path = str(files('llm_benchmark').joinpath('data/benchmark_models_32gb_ram.yml'))
        if(ft_mem_size>=1 and ft_mem_size <2):
            models_file_path = str(files('llm_benchmark').joinpath('data/benchmark_models_2gb_ram.yml'))
        elif(ft_mem_size>=2 and ft_mem_size <4):
            models_file_path = str(files('llm_benchmark').joinpath('data/benchmark_models_3gb_ram.yml'))
        elif(ft_mem_size>=4 and ft_mem_size <7):
            models_file_path = str(files('llm_benchmark').joinpath('data/benchmark_models_4gb_ram.yml'))
        elif(ft_mem_size>=7 and ft_mem_size <15):
            models_file_path = str(files('llm_benchmark').joinpath('data/benchmark_models_8gb_ram.yml'))
        elif(ft_mem_size>=15 and ft_mem_size <31):
            models_file_path = str(files('llm_benchmark').joinpath('data/benchmark_models_16gb_ram.yml'))

    check_models.pull_models(models_file_path)
    print('-'*10)

    benchmark_file_path = str(files('llm_benchmark').joinpath('data/benchmark2.yml'))

    bench_results_info = {}
    is_simulation = False
    if custombenchmark:
        result0 = run_benchmark.run_benchmark(models_file_path,benchmark_file_path, 'custom-model', ollamabin)
        bench_results_info.update(result0)
    elif is_simulation==False :
        result1 = run_benchmark.run_benchmark(models_file_path,benchmark_file_path, 'instruct', ollamabin)
        bench_results_info.update(result1)
        result2 = run_benchmark.run_benchmark(models_file_path,benchmark_file_path, 'question-answer', ollamabin)
        bench_results_info.update(result2)
        result3 = run_benchmark.run_benchmark(models_file_path,benchmark_file_path, 'vision-image', ollamabin)
        bench_results_info.update(result3)
        result4 = run_benchmark.run_benchmark(models_file_path,benchmark_file_path, 'instruction-question-answer-code-generation', ollamabin)
        bench_results_info.update(result4)
    else:
        bench_results_info.update({"llama2:7b":7.65})
        bench_results_info.update({"gemma2:7b":17.77})

    if (sendinfo==True):
        print(f"Sending the following data to a remote server")
        print(f"Your machine UUID : {sysmain.get_uuid()}")
        #print(f"{bench_results_info.items()}")
        x = connection.send_benchmark(sysmain.get_uuid(),ollama_version,bench_results_info)
        #print(x)
        print('=='*10)
        #print(f"{sys_info.items()}")
        sys_info = sysmain.get_extra()
        sys_info['uuid']=f"{sysmain.get_uuid()}"
        x = connection.send_sysinfo(sys_info)
        #print(x)


@app.command()
def models(host: str = typer.Option(None, "--host", help="Ollama host URL, e.g. http://127.0.0.1:11434")):
    """List the models currently installed on this machine."""
    client = local_bench.get_client(host)
    for name in local_bench.list_local_models(client):
        print(name)


@app.command()
def bench(
    model: Optional[List[str]] = typer.Option(
        None, "--model", "-m",
        help="Model to benchmark. Repeat the flag, or pass a comma-separated list. "
             "Omit to benchmark every installed model."),
    outdir: str = typer.Option("benchmark_results", "--outdir", "-o",
                               help="Directory the JSON + Markdown report is written to."),
    name: str = typer.Option(None, "--name",
                             help="Report filename stem (default: benchmark_<timestamp>)."),
    prompts: str = typer.Option(None, "--prompts",
                                help="Benchmark YAML file (default: packaged data/benchmark2.yml)."),
    prompt_type: str = typer.Option(local_bench.DEFAULT_PROMPT_TYPE, "--prompt-type",
                                    help="Which 'modeltypes' entry of the prompts file to use."),
    runs: int = typer.Option(1, "--runs", help="Repetitions of each prompt."),
    warmup: bool = typer.Option(True, "--warmup/--no-warmup",
                                help="Send a throwaway prompt first so model-load time is excluded."),
    keep_alive: str = typer.Option(None, "--keep-alive",
                                   help="Ollama keep_alive value, e.g. '5m' or '0' to unload after each call."),
    host: str = typer.Option(None, "--host", help="Ollama host URL, e.g. http://127.0.0.1:11434"),
):
    """Benchmark specific models already installed on this machine and dump a report to a file.

    Nothing is pulled and nothing is uploaded.
    """
    client = local_bench.get_client(host)

    try:
        available = local_bench.list_local_models(client)
    except Exception as e:
        typer.echo(f"Could not reach Ollama{' at ' + host if host else ''}: {e}", err=True)
        raise typer.Exit(code=1)
    if not available:
        typer.echo("No models installed. Run `ollama pull <model>` first.", err=True)
        raise typer.Exit(code=1)

    requested = [m.strip() for entry in (model or []) for m in entry.split(',') if m.strip()]
    if requested:
        selected, missing = local_bench.resolve_models(requested, available)
        if missing:
            typer.echo(f"Not installed (or ambiguous): {', '.join(missing)}", err=True)
            typer.echo(f"Installed models: {', '.join(available)}", err=True)
            raise typer.Exit(code=1)
    else:
        selected = available
        typer.echo("No --model given; benchmarking every installed model.")

    prompt_list, prompts_file_path = local_bench.load_prompts(prompts, prompt_type)
    if not prompt_list:
        typer.echo(f"No prompts under modeltype '{prompt_type}' in {prompts_file_path}.", err=True)
        raise typer.Exit(code=1)

    print(f"Models      : {', '.join(selected)}")
    print(f"Prompt set  : {prompt_type} ({len(prompt_list)} prompts x {runs} run(s)) "
          f"from {prompts_file_path}")
    print('-' * 10)

    results = local_bench.benchmark_models(
        selected, prompt_list, client,
        runs_per_prompt=runs, warmup=warmup, keep_alive=keep_alive)

    try:
        ollama_version = check_ollama.check_ollama_version('ollama')
    except Exception:
        ollama_version = "unknown"

    report = local_bench.build_report(
        results, sysmain.get_extra(), prompts_file_path, prompt_type, runs, ollama_version)

    json_path, md_path = local_bench.write_report(report, outdir, name)
    print('-' * 10)
    print(local_bench.render_markdown(report))
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


@app.command()
def goodbye(name: str, formal: bool = typer.Option(False, "--formal")):
    if formal:
        print(f"Goodbye Mr.(Ms.) {name}. Have a good day.")
    else:
        print(f"Bye {name}!")

@app.command()
def sysinfo(formal: bool = typer.Option(True, "--formal")):
    if formal:
        sys_info = sysmain.get_extra()
        sys_info['uuid'] = f"{sysmain.get_uuid()}"
        #print(sys_info.items())
        print(f"memory : {sys_info['memory']:.2f} GB") 
        print(f"cpu_info: {sys_info['cpu']}")
        print(f"gpu_info: {sys_info['gpu']}")
        print(f"os_version: {sys_info['os_version']}")
        print(f"Your machine UUID : {sys_info['uuid']}")

        x = connection.send_sysinfo(sys_info)
        print(x)
    else:
        print(f"No print!")


if __name__ == "__main__":
    app()
