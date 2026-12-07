#!/usr/bin/env python3
"""Run LogiX bonus experiments with separate adapters and per-trial results."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import subprocess
import sys
from pathlib import Path

from _common import ROOT, banner
from labkit import custom, data, evaluate
from labkit.generate import HFBackend


RESULTS = ROOT / "results"
BONUS = RESULTS / "bonus"
EXPERIMENTS = ("sweep", "attention", "dual", "template")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_step(step, *args):
    subprocess.run([sys.executable, str(ROOT / "steps" / step), *map(str, args)], cwd=ROOT, check=True)


def release_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def metrics(run):
    return {key: run[key] for key in ("k", "n_tasks", "pass_k", "pass1", "tokens_per_solved", "label")}


def write_table(directory, title, rows):
    columns = list(rows[0])
    lines = [f"# {title}", "", "| " + " | ".join(columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for row in rows:
        lines.append("| " + " | ".join("—" if value is None else str(value) for value in row.values()) + " |")
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def matched_rank(weights: Path, rank: int) -> int:
    from safetensors import safe_open

    all_weights = selected_weights = 0
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        for key in tensors.keys():
            if key.endswith(".lora_A.weight"):
                a_rank, input_width = tensors.get_slice(key).get_shape()
                output_width, b_rank = tensors.get_slice(key.replace(".lora_A.", ".lora_B.")).get_shape()
                if a_rank != rank or b_rank != rank:
                    raise ValueError("baseline LoRA weights do not match the recorded rank")
                all_weights += input_width + output_width
                if key.endswith((".q_proj.lora_A.weight", ".v_proj.lora_A.weight")):
                    selected_weights += input_width + output_width
    if not selected_weights:
        raise ValueError("baseline adapter has no q_proj/v_proj LoRA weights")
    return round(rank * all_weights / selected_weights)


class Experiments:
    def __init__(self, args):
        self.args = args
        self.adapter = ROOT / args.adapter
        self.reference = read_json(RESULTS / "adapted-tool-zero.json")
        self.baseline = read_json(self.adapter / "train_meta.json")
        self.config = self.baseline["config"]
        fixed = {"r": 16, "alpha": 32, "lr": 2e-4, "epochs": 1.0, "target_modules": "all-linear",
                 "contracts": ["tool"], "max_rows": None, "data": None, "model_id": "Qwen/Qwen3-0.6B"}
        if any(self.config[key] != value for key, value in fixed.items()) or self.reference["label"] != "live":
            raise ValueError("training bonuses require CP2's full live all-linear tool adapter")
        if (ROOT / self.reference["adapter"]).resolve() != self.adapter.resolve():
            raise ValueError("use the same adapter as CP3")
        self.settings = {"k": self.reference["k"], "temperature": self.reference["temperature"],
                         "batch_size": args.batch, "label": "live"}
        self.tasks = {}
        for contract, source in (("tool", "adapted-tool-zero"), ("sql", "base-sql-few")):
            ids = set(read_json(RESULTS / f"{source}.json")["task_ids"])
            self.tasks[contract] = [t for t in data.load_tasks() if t["task_id"] in ids][:args.limit]

    def train(self, name, *, rank, alpha, lr, target, contracts):
        adapter = ROOT / "adapters" / "bonus" / name
        meta = adapter / "train_meta.json"
        expected = self.config | {"r": rank, "alpha": alpha, "lr": lr, "target_modules": target,
                                  "contracts": list(contracts), "out": adapter.relative_to(ROOT).as_posix()}
        if (meta.is_file() and (adapter / "adapter_config.json").is_file()
                and (adapter / "adapter_model.safetensors").is_file() and read_json(meta)["config"] == expected):
            banner(f"reuse training {name}")
        else:
            batch = ["--batch", self.config["batch_size"]] if self.config["batch_size"] else []
            run_step("2_train.py", "--r", rank, "--alpha", alpha, "--lr", lr,
                     "--target", ",".join(target) if isinstance(target, list) else target,
                     "--contracts", *contracts, "--out", expected["out"], "--max-length", self.config["max_length"], *batch)
        return adapter, read_json(meta)

    def score(self, directory, specs, adapter=None, regression=None):
        backend = HFBackend(adapter=str(adapter) if adapter else None)
        results = {}
        for contract, mode in specs:
            results[f"{contract}-{mode}"] = evaluate.run(backend, self.tasks[contract], contract, mode=mode, **self.settings)
        if regression:
            results["regression"] = custom.evaluate(backend, regression, regression.items, max_new_tokens=16, **self.settings)
        for name, row in results.items():
            row.update(adapter=str(adapter.relative_to(ROOT)) if adapter else None, evaluation="live")
            if adapter:
                row["adapter_origin"] = "student"
            evaluate.save(row, name, directory)
        del backend
        release_gpu()
        return results

    def reference_slice(self):
        return evaluate.slice_run(self.reference, [t["task_id"] for t in self.tasks["tool"]])

    def sweep(self):
        directory = BONUS / "sweep"
        rows = []
        grid = [(4, 5e-5), (4, 2e-4), (4, 5e-4), (16, 5e-4), (16, 2e-4), (16, 5e-5),
                (64, 5e-5), (64, 2e-4), (64, 5e-4)]
        for rank, lr in grid:
            name = f"r{rank}-lr{lr:.0e}"
            if (rank, lr) == (16, 2e-4):
                train, result = self.baseline, self.reference_slice()
                evaluate.save(result, "tool-zero", directory / name)
            else:
                adapter, train = self.train(name, rank=rank, alpha=32, lr=lr, target="all-linear", contracts=("tool",))
                result = self.score(directory / name, [("tool", "zero")], adapter)["tool-zero"]
            evaluate.save(train, "train_meta", directory / name)
            rows.append({"r": rank, "lr": lr, "alpha": 32, "trainable_params": train["trainable_params"]} | metrics(result))
            evaluate.save({"runs": rows, "task_ids": result["task_ids"]}, "sweep", directory)
            write_table(directory, "Đổi rank ở cùng learning rate, đổi learning rate ở cùng rank", rows)

    def attention(self):
        directory = BONUS / "attention"
        r = matched_rank(self.adapter / "adapter_model.safetensors", self.config["r"])
        adapter, train = self.train("attention", rank=r, alpha=2 * r, lr=self.config["lr"],
                                    target=["q_proj", "v_proj"], contracts=("tool",))
        experiment = self.score(directory, [("tool", "zero")], adapter)["tool-zero"]
        reference = self.reference_slice()
        n_base, n_attn = self.baseline["trainable_params"], train["trainable_params"]
        evaluate.save(train, "train_meta", directory)
        evaluate.save(reference, "all-linear", directory)
        rows = [{"target": "all-linear", "r": self.config["r"], "alpha": self.config["alpha"],
                 "trainable_params": n_base} | metrics(reference),
                {"target": "q_proj,v_proj", "r": r, "alpha": 2 * r, "trainable_params": n_attn} | metrics(experiment)]
        evaluate.save({"runs": rows, "task_ids": reference["task_ids"],
                       "relative_parameter_gap": abs(n_attn - n_base) / n_base}, "attention", directory)
        write_table(directory, "All-linear và attention-only với số tham số xấp xỉ nhau", rows)

    def dual(self):
        directory = BONUS / "dual"
        adapter, train = self.train("tool-sql", rank=16, alpha=32, lr=2e-4, target="all-linear", contracts=("tool", "sql"))
        directory.mkdir(parents=True, exist_ok=True)
        items = directory / "regression_items.jsonl"
        with items.open("w", encoding="utf-8") as stream:
            for i in range(24):
                a, b, c = 19 + 3 * i, 7 + 2 * i, 4 + i % 5
                record = {"id": f"arith-{i:02d}", "prompt": f"Tính {a} + {b} - {c}. Chỉ trả lời bằng một số nguyên.",
                          "reference": str(a + b - c), "scorer": "exact"}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        regression = custom.Bench(str(items))
        base = self.score(directory / "base", list(itertools.product(("tool", "sql"), ("zero", "few"))), regression=regression)
        dual = self.score(directory / "adapted", [("tool", "zero"), ("sql", "zero")], adapter, regression)
        rows = []
        for contract in ("tool", "sql", "regression"):
            base_run = (base["regression"] if contract == "regression" else
                        max((base[f"{contract}-{mode}"] for mode in ("zero", "few")), key=lambda run: run["pass_k"]))
            dual_run = dual["regression" if contract == "regression" else f"{contract}-zero"]
            if base_run["task_ids"] != dual_run["task_ids"]:
                raise RuntimeError(f"mismatched benchmark IDs for {contract}")
            rows.extend([{"benchmark": contract, "run": "base", "prompt": base_run["mode"]} | metrics(base_run),
                         {"benchmark": contract, "run": "adapted", "prompt": dual_run["mode"]} | metrics(dual_run)])
        evaluate.save(train, "train_meta", directory)
        evaluate.save({"trained_contracts": train["config"]["contracts"], "runs": rows,
                       "regression_benchmark": "Vietnamese integer arithmetic (exact)",
                       "regression_task_ids": base["regression"]["task_ids"]}, "dual", directory)
        write_table(directory, "Train tool + SQL, regression trên bài số học held-out", rows)


def template_experiment(args):
    directory = BONUS / "template"
    run_step("4_export.py", "--adapter", args.adapter, "--port", args.port, "--reuse-gguf", "--no-template-kwargs")
    main = read_json(RESULTS / "export.json")
    replay = read_json(directory / "export.json")
    if (main["task_ids"] != replay["task_ids"] or main["k"] != replay["k"]
            or not main["template_kwargs_sent"] or replay["template_kwargs_sent"]):
        raise RuntimeError("the replay must differ from the main export only in template kwargs")
    rows = []
    for original, changed in zip(main["files"], replay["files"], strict=True):
        if original["file"] != changed["file"]:
            raise RuntimeError("the template experiment must use the same GGUF files")
        if original["file"].endswith(".gguf"):
            rows.append({"file": original["file"], "có kwargs": original["pass_k"], "bỏ kwargs": changed["pass_k"],
                         "delta": round(changed["pass_k"] - original["pass_k"], 4)})
    evaluate.save({"task_ids": main["task_ids"], "k": main["k"], "runs": rows}, "template", directory)
    write_table(directory, "Ảnh hưởng của chat_template_kwargs trên cùng file GGUF", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="adapters/n21-lora")
    parser.add_argument("--experiments", choices=EXPERIMENTS, nargs="+", default=EXPERIMENTS)
    parser.add_argument("--limit", type=int, default=20, help="maximum dev tasks per contract for training bonuses")
    parser.add_argument("--batch", type=int, default=4, help="evaluation batch size")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    if min(args.limit, args.batch) < 1:
        parser.error("--limit and --batch must be positive")
    train_experiments = [name for name in dict.fromkeys(args.experiments) if name != "template"]
    if train_experiments:
        bonus = Experiments(args)
        for name in train_experiments:
            getattr(bonus, name)()
    if "template" in args.experiments:
        template_experiment(args)


if __name__ == "__main__":
    main()
