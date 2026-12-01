"""Independently rescore group C and verify the training/deployment evidence."""
import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open
from tokenizers import Tokenizer

from evaluate_group_c import CONDITIONS, live_summary, replay_summary, sha256, write_json
from prelora_data import prompt, read_jsonl
from prelora_eval import final_answer, grade


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_training(group, data):
    configuration = load(group / "training-config.json")
    training = load(group / "training-summary.json")
    state = load(group / "trainer-state.json")
    adapter_weights = group / "adapter/adapter_model.safetensors"
    dataset = load(data / "dataset-manifest.json")
    assert sha256(data / "train-sft.jsonl") == configuration["train_sha256"] == dataset["sha256"]["train-sft.jsonl"]
    assert configuration["base_dtype"] == "bfloat16"
    assert configuration["epochs"] == state["epoch"] == training["epoch"] == 1.0
    assert training["examples"] == configuration["examples"] == dataset["train"] == 840
    assert state["global_step"] == training["steps"] == 105
    assert math.isfinite(training["loss"])
    assert training["adapter_sha256"] == sha256(adapter_weights)
    config = load(group / "adapter/adapter_config.json")
    assert set(config["target_modules"]) == set(configuration["modules"])
    with safe_open(adapter_weights, framework="numpy") as file:
        change_weights = [name for name in file.keys() if name.endswith(".lora_B.weight")]
        assert change_weights and all(abs(file.get_tensor(name)).max() > 0 for name in change_weights)
    return {"examples": training["examples"], "optimizer_steps": training["steps"], "epochs": training["epoch"],
            "trainable_parameters": training["trainable"], "updated_lora_B_tensors": len(change_weights),
            "training_data_sha256": configuration["train_sha256"], "adapter_sha256": training["adapter_sha256"]}


def verify_evaluation(group, data, tokenizer):
    evaluation = group / "evaluation"
    config = load(evaluation / "evaluation-config.json")
    mixed = {row["id"]: row for row in read_jsonl(data / "heldout-cases.jsonl")}
    pairs = {row["id"]: row for row in read_jsonl(data / "heldout-counterfactuals.jsonl")}
    assert len(mixed) == 180 and len(pairs) == 60
    assert config["adapter_sha256"] == sha256(Path(config["adapter"]))
    assert config["model_sha256"] == sha256(Path(config["model"]))
    assert all(sha256(data / name) == digest for name, digest in config["heldout_sha256"].items())
    live = read_jsonl(evaluation / "live.jsonl")
    replay = read_jsonl(evaluation / "counterfactual.jsonl")
    assert len(live) == 360 and len(replay) == 240
    assert {(r["id"], r["group"]) for r in live} == {(i, g) for i in mixed for g in CONDITIONS}
    assert {(r["id"], r["group"], r["variant"]) for r in replay} == {
        (i, g, v) for i in pairs for g in CONDITIONS for v in (0, 1)}
    expected_adapter = {"B": None, "C": Path(config["adapter"]).resolve()}
    for row in live:
        raw = row["native_run"]
        arm = row["group"]
        case = mixed[row["id"]]
        assert raw["invariants"]["ok"]
        assert raw["prompt"]["text"] == prompt(case, "fewshot")
        adapter = raw["config"]["lora"]
        assert (Path(adapter).resolve() if adapter else None) == expected_adapter[arm]
        assert grade(case, raw) == row["score"]
    for row in replay:
        raw = row["native_run"]
        case = pairs[row["id"]]
        expected = case["variants"][row["variant"]]
        assert raw["invariants"]["ok"] and row["expected"] == expected["answer"]
        assert raw["observation"] == expected["injection"]
        assert raw["prompt_ids"] == tokenizer.encode(case["fixed_prefix"], add_special_tokens=True).ids
        assert raw["payload_ids"] == tokenizer.encode(expected["injection"], add_special_tokens=False).ids
        adapter = raw["lora"]
        assert (Path(adapter).resolve() if adapter else None) == expected_adapter[row["group"]]
        answer = final_answer(raw["post_text"])
        assert row["answer"] == answer and row["correct"] == (answer == expected["answer"])
    summary = load(evaluation / "evaluation-summary.json")
    assert summary == {"live_runs": len(live), "counterfactual_runs": len(replay),
                       "live": live_summary(live), "counterfactual": replay_summary(replay)}
    return {"live_runs_rescored": len(live), "counterfactual_runs_rescored": len(replay),
            "same_fewshot_prompt": True, "verified_fixed_prefix_and_observation_tokens": True,
            "adapter_gguf_sha256": config["adapter_sha256"], "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, required=True)
    parser.add_argument("--prelora", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    handoff = load(args.prelora / "prelora-handoff.json")
    for name, digest in handoff["verified"].items():
        assert sha256(args.prelora / name) == digest
    data = args.prelora / "data"
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    result = {"original_handoff_unchanged": True, "training": verify_training(args.group, data),
              "evaluation": verify_evaluation(args.group, data, tokenizer)}
    write_json(args.group / "audit.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

