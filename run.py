"""Run zero-shot and three-shot prediction sequentially on one GPU.

Model loading, dataset conversion, generation, scoring and final prediction files
are owned by LLaMA-Factory's run_exp/run_sft. A callback only records generation
timings/partial outputs and sleeps between batches; it does not alter outputs.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "artifacts"


def configure_environment(work, gpu, threads):
    cache = work / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ[key] = str(threads)
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": str(gpu), "TOKENIZERS_PARALLELISM": "false", "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "HF_HOME": str(cache / "huggingface"), "HF_DATASETS_CACHE": str(cache / "datasets"),
        "MPLCONFIGDIR": str(cache / "matplotlib"), "XDG_CACHE_HOME": str(cache / "xdg"),
        "WANDB_DISABLED": "true", "HF_HUB_DISABLE_TELEMETRY": "1", "LLAMAFACTORY_VERBOSITY": "WARNING",
    })
    # Metrics are installed locally; the shared conda environment stays unchanged.
    sys.path.insert(0, str(work / "deps"))
    if hasattr(os, "sched_getaffinity"):
        available = sorted(os.sched_getaffinity(0))
        selected = available[:threads]
        if len(selected) != threads:
            raise RuntimeError("Not enough allowed CPUs for the requested thread count.")
        os.sched_setaffinity(0, set(selected))
    if hasattr(os, "nice") and os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.nice(10 - os.getpriority(os.PRIO_PROCESS, 0))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("zero_shot", "three_shot", "both"), default="both")
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--gpu", type=int, default=0, help="Single GPU index to use for both conditions.")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.5)
    parser.add_argument("--duty-cycle", type=float, default=0.65,
                        help="Generation time / (generation time + inter-sample sleep); not a hardware utilization limit.")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    if not 0 < args.duty_cycle <= 1 or not 0 < args.gpu_memory_fraction <= 0.5:
        parser.error("duty cycle must be in (0, 1]; GPU allocation fraction must be in (0, 0.5].")
    if not 1 <= args.cpu_threads <= 4:
        parser.error("Use 1–4 CPU threads on this shared machine.")
    if args.gpu < 0:
        parser.error("GPU index must be nonnegative.")

    configure_environment(work, args.gpu, args.cpu_threads)

    if args.method == "both":
        for method in ("zero_shot", "three_shot"):
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--method", method,
                       "--work-dir", str(work), "--gpu", str(args.gpu), "--cpu-threads", str(args.cpu_threads),
                       "--gpu-memory-fraction", str(args.gpu_memory_fraction), "--duty-cycle", str(args.duty_cycle)]
            print(f"Starting {method}; the two conditions run sequentially.", flush=True)
            subprocess.run(command, check=True, cwd=ROOT)
        return

    import jieba
    import torch
    import yaml
    from transformers import TrainerCallback

    import llamafactory
    from llamafactory.train.tuner import run_exp

    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one selected GPU must be visible for prediction.")
    free, total = torch.cuda.mem_get_info(0)
    if free < 30 * 1024**3:
        raise RuntimeError("Less than 30 GiB is free on the selected GPU; defer this run to avoid disturbing others.")
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    jieba.dt.tmp_dir = str(work / "cache")

    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    if not manifest["native_tokenization_verified"]:
        raise RuntimeError("Run prepare.py and verify all prompt/reference lengths first.")
    if str(Path(llamafactory.__file__).resolve()) != str(Path(manifest["factory_source"]).resolve()):
        raise RuntimeError("Prediction and preparation must use the same LLaMA-Factory source.")
    dataset_path = work / "data" / f"{args.method}.json"
    if sha256(dataset_path) != manifest["dataset_sha256"][args.method]:
        raise RuntimeError("Prepared dataset changed since manifest generation.")
    config_path = ROOT / "configs" / f"{args.method}.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = work / "results" / args.method
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("generated_predictions.jsonl", "generation_trace.jsonl")):
        raise RuntimeError(f"Existing predictions in {output}; refusing to overwrite or rerun this condition.")
    config.update(model_name_or_path=manifest["model_path"], dataset_dir=str(work / "data"),
                  output_dir=str(output), cutoff_len=manifest["cutoff_len"],
                  seed=manifest["seed"], data_seed=manifest["seed"], cache_dir=str(work / "cache/model"))
    if config.get("adapter_name_or_path") or config["do_train"] or config.get("max_samples"):
        raise RuntimeError("This run must use the unadapted model, no training, and the complete test set.")
    write_json(output / "resolved_config.json", config)
    packages = {p: importlib.metadata.version(p) for p in
                ("torch", "transformers", "datasets", "accelerate", "peft", "trl", "jieba", "nltk", "rouge-chinese")}
    factory = Path(llamafactory.__file__).resolve().parent
    source_files = ("data/template.py", "data/converter.py", "data/processor/unsupervised.py",
                    "train/sft/workflow.py", "train/sft/trainer.py", "train/sft/metric.py", "model/loader.py")
    metadata = {
        "method": args.method, "seed": manifest["seed"], "samples": manifest["test_count"],
        "factory_source": str(factory), "factory_version": llamafactory.__version__,
        "factory_source_sha256": {p: sha256(factory / p) for p in source_files},
        "packages": packages, "physical_gpu_index": args.gpu, "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_cap_gib": total * args.gpu_memory_fraction / 1024**3,
        "cpu_threads": args.cpu_threads, "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "duty_cycle": args.duty_cycle, "manifest_sha256": sha256(work / "manifest.json"),
        "configuration_sha256": sha256(output / "resolved_config.json"),
        "started_unix": time.time(), "status": "running",
    }
    write_json(output / "run_metadata.json", metadata)

    class ResourceCallback(TrainerCallback):
        def __init__(self):
            self.index = 0
            self.sleep_seconds = 0.0
            self.generate_seconds = 0.0
            self.last_generation = 0.0
            self.original_generate = None

        def on_init_end(self, training_args, state, control, **kwargs):
            model = kwargs["model"]
            tokenizer = kwargs.get("processing_class") or kwargs.get("tokenizer")
            if tokenizer is None:
                raise RuntimeError("Native prediction callback did not expose a tokenizer.")
            self.original_generate = model.generate

            def measured_generate(*positional, **generation_kwargs):
                if self.index >= manifest["test_count"]:
                    raise RuntimeError("More prediction calls than test samples.")
                inputs = generation_kwargs.get("input_ids")
                if inputs is None:
                    inputs = generation_kwargs.get("inputs")
                if inputs is None and positional:
                    inputs = positional[0]
                expected = manifest["token_lengths"][args.method][self.index]["input_tokens"]
                if inputs.shape[0] != 1 or inputs.shape[1] != expected:
                    raise RuntimeError(f"Unexpected order or prompt truncation at sample {self.index}.")
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = self.original_generate(*positional, **generation_kwargs)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                generated = result[0, inputs.shape[1]:].detach().cpu().tolist()
                sample = manifest["samples"][self.index]
                record = {**sample, "method": args.method, "input_tokens": inputs.shape[1],
                          "output_tokens": len(generated), "generation_seconds": elapsed,
                          "hit_output_limit": len(generated) >= config["max_new_tokens"],
                          "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                          "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                          "predict": tokenizer.decode(generated, skip_special_tokens=True)}
                if args.method == "zero_shot":
                    record["demonstration_train_indices"] = []
                with (output / "generation_trace.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                self.index += 1
                self.last_generation = elapsed
                self.generate_seconds += elapsed
                print(f"{args.method} {self.index}/{manifest['test_count']} section={sample['section']} "
                      f"input={expected} output={len(generated)} seconds={elapsed:.2f} "
                      f"peak_allocated_GiB={record['peak_allocated_gib']:.2f}", flush=True)
                return result

            model.generate = measured_generate

        def on_prediction_step(self, training_args, state, control, **kwargs):
            delay = self.last_generation * (1.0 / args.duty_cycle - 1.0)
            time.sleep(delay)
            self.sleep_seconds += delay

        def on_predict(self, training_args, state, control, **kwargs):
            kwargs["model"].generate = self.original_generate

    callback = ResourceCallback()
    try:
        run_exp(config, callbacks=[callback])
        if callback.index != manifest["test_count"]:
            raise RuntimeError(f"Incomplete prediction: {callback.index} samples.")
        metadata["status"] = "complete"
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        metadata.update(finished_unix=time.time(), completed_samples=callback.index,
                        generation_seconds=callback.generate_seconds, throttle_sleep_seconds=callback.sleep_seconds,
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3)
        write_json(output / "run_metadata.json", metadata)


if __name__ == "__main__":
    main()
