"""Build reproducible, section-specific fixed three-shot prediction datasets.

Uses only the training split for demonstrations. Tokenizes with LLaMA-Factory's
actual prediction processor on CPU to prove that neither prompts nor references
will be truncated. Does not load model weights.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "artifacts"
SYSTEM = (
    "You assist engineers in preparing WisDOT Transportation Management Plans. "
    "Generate the requested section from the supplied project context. "
    "Output only that section in Markdown."
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def identity(row):
    project = re.search(r"TMP\s+ID\s*:\s*(\d+)", row["input"])
    section = re.search(r"Section\s+([4-9])\b", row["instruction"])
    if not project or not section:
        raise ValueError("Every record must have a TMP ID and target Section 4–9.")
    return project.group(1), int(section.group(1))


def build_datasets(train, test, seed):
    for row in train + test:
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("instruction", "input", "output")):
            raise ValueError("Missing or empty instruction/input/output.")
    train_ids = {identity(row)[0] for row in train}
    test_ids = {identity(row)[0] for row in test}
    normalize = lambda text: re.sub(r"\s+", " ", text).strip()
    overlap = {normalize(r["input"]) for r in train} & {normalize(r["input"]) for r in test}
    if train_ids & test_ids or overlap:
        raise ValueError("Training and test project/input overlap; refusing to create demonstration data.")

    pools = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(train):
        project, section = identity(row)
        pools[section][project].append(index)

    # One documented RNG sequence, sorted sections and project IDs, three distinct
    # project IDs per section. If a project has versions, pick one using this RNG.
    rng = random.Random(seed)
    choices = {}
    for section in range(4, 10):
        projects = rng.sample(sorted(pools[section], key=int), 3)
        choices[section] = [rng.choice(pools[section][project]) for project in projects]

    zero, three, samples = [], [], []
    for index, row in enumerate(test):
        project, section = identity(row)
        current = {k: row[k] for k in ("instruction", "input", "output")}
        current["system"] = SYSTEM
        zero.append({**current, "history": []})
        history = [[train[i]["instruction"] + "\n" + train[i]["input"], train[i]["output"]] for i in choices[section]]
        three.append({**current, "history": history})
        samples.append({"sample_id": index, "tmp_id": project, "section": section,
                        "demonstration_train_indices": choices[section]})
    manifest = {
        "seed": seed, "selection": "fixed per section; sample 3 distinct training TMP IDs uniformly, then one record per ID",
        "train_count": len(train), "test_count": len(test),
        "train_unique_tmp_ids": len(train_ids), "test_unique_tmp_ids": len(test_ids),
        "overlapping_tmp_ids": 0, "overlapping_normalized_inputs": 0,
        "section_counts": dict(sorted(Counter(identity(row)[1] for row in test).items())),
        "demonstrations": {str(s): [{"train_index": i, "tmp_id": identity(train[i])[0]} for i in indices]
                           for s, indices in choices.items()},
        "samples": samples,
    }
    return zero, three, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train", type=Path, required=True, help="Training JSON used to select demonstrations.")
    parser.add_argument("--test", type=Path, required=True, help="Evaluation JSON shared by both conditions.")
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if any((args.work_dir / "results").glob("*/generation_trace.jsonl")):
        raise RuntimeError("Predictions already exist; use a new work directory to preserve this experiment's inputs.")
    from run import configure_environment
    configure_environment(args.work_dir.resolve(), "", 2)
    train, test = (json.loads(p.read_text(encoding="utf-8")) for p in (args.train, args.test))
    zero, three, manifest = build_datasets(train, test, args.seed)

    from transformers import AutoTokenizer

    import llamafactory
    from llamafactory.data import get_template_and_fix_tokenizer
    from llamafactory.data.converter import AlpacaDatasetConverter
    from llamafactory.data.parser import DatasetAttr
    from llamafactory.data.processor.unsupervised import UnsupervisedDatasetProcessor
    from llamafactory.hparams import DataArguments

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    data_args = DataArguments(template="qwen", cutoff_len=131072)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    attr = DatasetAttr("file", "unused", history="history", system="system")
    converter = AlpacaDatasetConverter(attr, data_args)
    lengths = {}
    encoded = {}
    for name, rows in (("zero_shot", zero), ("three_shot", three)):
        encoded[name] = []
        for row in rows:
            item = converter(row)
            prompt_ids, label_ids = template.encode_oneturn(
                tokenizer, item["_prompt"] + item["_response"], item["_system"], item["_tools"]
            )
            encoded[name].append((item, prompt_ids, label_ids))
        lengths[name] = [{"input_tokens": len(p), "reference_tokens": len(l)} for _, p, l in encoded[name]]

    # Native prediction processing reserves reference space too. A common bound
    # at least max(input + reference) preserves every token in both conditions.
    maximum = max(v["input_tokens"] + v["reference_tokens"] for values in lengths.values() for v in values)
    cutoff = ((maximum + 255) // 256) * 256
    data_args.cutoff_len = cutoff
    processor = UnsupervisedDatasetProcessor(template=template, tokenizer=tokenizer, processor=None, data_args=data_args)
    for name, entries in encoded.items():
        for index, (item, expected_input, expected_label) in enumerate(entries):
            actual_input, actual_label = processor._encode_data_example(
                item["_prompt"], item["_response"], item["_system"], item["_tools"], [], [], []
            )
            if actual_input != expected_input or actual_label != expected_label:
                raise AssertionError(f"Native preprocessing changed/truncated tokens: {name}/{index}")

    folder = args.work_dir.resolve() / "data"
    paths = {"zero_shot": folder / "zero_shot.json", "three_shot": folder / "three_shot.json"}
    for name, rows in (("zero_shot", zero), ("three_shot", three)):
        write_json(paths[name], rows)
    columns = {"prompt": "instruction", "query": "input", "response": "output", "system": "system", "history": "history"}
    write_json(folder / "dataset_info.json", {f"tmp_{name}": {"file_name": paths[name].name, "columns": columns}
                                             for name in paths})
    manifest.update({
        "source_files": {"train": {"path": str(args.train.resolve()), "sha256": digest(args.train)},
                         "test": {"path": str(args.test.resolve()), "sha256": digest(args.test)}},
        "dataset_sha256": {name: digest(path) for name, path in paths.items()},
        "system_prompt": SYSTEM, "cutoff_len": cutoff, "max_new_tokens": 4096,
        "model_path": str(Path(args.model_path).resolve()), "factory_source": llamafactory.__file__,
        "factory_version": llamafactory.__version__, "token_lengths": lengths,
        "length_summary": {name: {"max_input_tokens": max(r["input_tokens"] for r in rows),
                                   "mean_input_tokens": sum(r["input_tokens"] for r in rows) / len(rows),
                                   "max_reference_tokens": max(r["reference_tokens"] for r in rows)}
                           for name, rows in lengths.items()},
        "native_tokenization_verified": True,
    })
    write_json(args.work_dir / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("seed", "test_count", "section_counts", "demonstrations", "cutoff_len", "length_summary")}, indent=2))


if __name__ == "__main__":
    main()
