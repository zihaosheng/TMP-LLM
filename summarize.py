"""Verify complete native outputs and aggregate their existing BLEU/ROUGE scores."""

import argparse
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "artifacts"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    sys.path.insert(0, str(work / "deps"))
    import jieba
    jieba.dt.tmp_dir = str(work / "cache")
    # Reuse the existing repository function exactly, including character BLEU,
    # smoothing method 3, jieba/rouge-chinese F1, rounding and 0–100 scaling.
    spec = importlib.util.spec_from_file_location("existing_metrics", ROOT / "metrics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    results = {}
    reference_labels = None
    for method in ("zero_shot", "three_shot"):
        folder = work / "results" / method
        metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
        if metadata["status"] != "complete":
            raise RuntimeError(f"{method} is not complete.")
        predictions = [json.loads(line) for line in (folder / "generated_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        traces = [json.loads(line) for line in (folder / "generation_trace.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(predictions) != manifest["test_count"] or len(traces) != len(predictions):
            raise RuntimeError("Incomplete or misaligned prediction/trace files.")
        labels = [prediction["label"] for prediction in predictions]
        if reference_labels is None:
            reference_labels = labels
        elif labels != reference_labels:
            raise RuntimeError("The two conditions must have identical reference text and sample order.")
        scores = []
        for index, (prediction, trace) in enumerate(zip(predictions, traces)):
            if trace["sample_id"] != index or trace["predict"] != prediction["predict"]:
                raise RuntimeError(f"Native saved predictions differ from generation trace: {method}/{index}")
            scores.append({**manifest["samples"][index],
                           "demonstration_train_indices": trace["demonstration_train_indices"],
                           **module.compute_metrics(prediction)})
        keys = ("bleu-4", "rouge-1", "rouge-2", "rouge-l")
        aggregate = lambda rows: {k: statistics.mean(row[k] for row in rows) for k in keys}
        overall = aggregate(scores)
        native = json.loads((folder / "predict_results.json").read_text(encoding="utf-8"))
        for key in keys:
            if not math.isclose(overall[key], native[f"predict_{key}"], abs_tol=0.00001):
                raise RuntimeError(f"Offline/native metric mismatch: {method}/{key}")
        overall["average"] = statistics.mean(overall.values())
        results[method] = {
            "count": len(scores), "overall": overall,
            "by_section": {str(s): {"count": sum(row["section"] == s for row in scores),
                                   **aggregate([row for row in scores if row["section"] == s])} for s in range(4, 10)},
            "mean_generation_seconds": statistics.mean(row["generation_seconds"] for row in traces),
            "total_generation_seconds": sum(row["generation_seconds"] for row in traces),
            "mean_input_tokens": statistics.mean(row["input_tokens"] for row in traces),
            "mean_output_tokens": statistics.mean(row["output_tokens"] for row in traces),
            "output_limit_count": sum(row["hit_output_limit"] for row in traces),
            "peak_allocated_gib": metadata["peak_allocated_gib"],
            "peak_reserved_gib": metadata["peak_reserved_gib"],
            "throttle_sleep_seconds": metadata["throttle_sleep_seconds"],
            "physical_gpu_index": metadata["physical_gpu_index"],
        }
        with (folder / "per_sample_metrics.jsonl").open("w", encoding="utf-8") as file:
            for row in scores:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {"seed": manifest["seed"], "test_count": manifest["test_count"],
               "metric_definition": "Character sentence BLEU-4, NLTK method3; jieba + rouge-chinese F1; sample means ×100",
               "timing_note": "Generation timings exclude pauses between samples and model loading. Output lengths differ between methods; these timings are not an isolated latency benchmark.",
               "results": results}
    (work / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
