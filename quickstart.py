"""Generate one TMP section with zero-shot or fixed three-shot prompting."""

import argparse
import json
import os
from pathlib import Path

from prepare import SYSTEM, identity
from run import configure_environment


ROOT = Path(__file__).resolve().parent
BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct-1M"


def validate_record(record, require_output=False):
    fields = ("instruction", "input", "output") if require_output else ("instruction", "input")
    if not isinstance(record, dict) or not all(
        isinstance(record.get(key), str) and record[key].strip() for key in fields
    ):
        raise ValueError(f"Each record must contain nonempty text fields: {', '.join(fields)}.")
    return identity(record)


def build_messages(project, demonstrations=None):
    project_id, section = validate_record(project)
    messages = [{"role": "system", "content": SYSTEM}]
    if demonstrations is not None:
        if not isinstance(demonstrations, list) or len(demonstrations) != 3:
            raise ValueError("Three-shot prompting requires exactly three fixed examples.")
        seen = {int(project_id)}
        for example in demonstrations:
            example_id, example_section = validate_record(example, require_output=True)
            if example_section != section:
                raise ValueError("All three examples must address the same section as the current project.")
            if int(example_id) in seen:
                raise ValueError("Examples must use three distinct TMP IDs, separate from the current project.")
            seen.add(int(example_id))
            messages.extend([
                {"role": "user", "content": example["instruction"] + "\n" + example["input"]},
                {"role": "assistant", "content": example["output"]},
            ])
    # An optional reference output in the current record is never used as input.
    messages.append({"role": "user", "content": project["instruction"] + "\n" + project["input"]})
    return messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=("zero_shot", "three_shot"))
    parser.add_argument("--project", type=Path, required=True, help="Local JSON file for the current project.")
    parser.add_argument("--examples", type=Path, help="Local JSON file containing three fixed examples; required for three_shot.")
    parser.add_argument("--model-path", default=BASE_MODEL, help="Base-model Hub ID or local model directory.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--local-files-only", action="store_true", help="Use local files or the existing model cache.")
    parser.add_argument("--show-prompt", action="store_true", help="Print the messages without loading a model.")
    args = parser.parse_args()
    if args.gpu < 0 or not 1 <= args.max_new_tokens <= 4096:
        parser.error("Use a nonnegative GPU index and an output limit between 1 and 4096 tokens.")
    if args.method == "three_shot" and args.examples is None:
        parser.error("--examples is required for three_shot; provide your own local demonstration file.")
    project = json.loads(args.project.read_text(encoding="utf-8"))
    examples = None
    if args.method == "three_shot":
        examples = json.loads(args.examples.read_text(encoding="utf-8"))
    messages = build_messages(project, examples)
    if args.show_prompt:
        print(json.dumps(messages, ensure_ascii=False, indent=2))
        return

    configure_environment(ROOT / "artifacts", args.gpu, 2)
    # Quick-start inference can fetch the original checkpoint; batch experiments remain offline.
    if not args.local_files_only:
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ[key] = "0"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one selected NVIDIA GPU is required.")
    if torch.cuda.mem_get_info(0)[0] < 30 * 1024**3:
        raise RuntimeError("At least 30 GiB of free GPU memory is required by the supplied shared-machine settings.")
    torch.cuda.set_per_process_memory_fraction(0.5, 0)
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=args.local_files_only,
    ).eval()
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to("cuda:0")
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.inference_mode():
        outputs = model.generate(
            **inputs, do_sample=False, num_beams=1, max_new_tokens=args.max_new_tokens,
            repetition_penalty=1.0, pad_token_id=pad_token_id,
        )
    print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
