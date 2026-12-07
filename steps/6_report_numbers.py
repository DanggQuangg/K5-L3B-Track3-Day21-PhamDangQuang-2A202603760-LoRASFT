#!/usr/bin/env python3
"""Fill only the marked numeric sections in REPORT.md from actual run files."""
import json
import re

from _common import ROOT


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(value):
    return "—" if value is None else f"{value:.4f}"


def display(value):
    return "—" if value is None else str(value)


def fill(text, section, lines):
    begin = f"<!-- lab21:{section}:start -->"
    end = f"<!-- lab21:{section}:end -->"
    pattern = re.compile(re.escape(begin) + r"\n.*?\n" + re.escape(end), flags=re.S)
    return pattern.sub(lambda _: "\n".join([begin, "", *lines, "", end]), text, count=1)


def main():
    results = ROOT / "results"
    report_path = ROOT / "submission/REPORT.md"
    report = report_path.read_text(encoding="utf-8")
    compare = read_json(results / "compare.json")
    export = read_json(results / "export.json")
    adapted = read_json(results / f"adapted-{compare['trained_contract']}-zero.json")
    train_path = results / "train_meta.json"
    if adapted["label"] == "recorded":
        train = ["Adapter tham chiếu do GV train (recorded). CP3 và CP4 được chấm live."]
    else:
        meta = read_json(train_path)
        cfg, dataset = meta["config"], meta["dataset"]
        target = cfg["target_modules"]
        if isinstance(target, list):
            target = ", ".join(target)
        train = [f"r={cfg['r']}, α={cfg['alpha']}, target={target}, lr={cfg['lr']:g}, epochs={cfg['epochs']:g}.",
                 f"{dataset['rows']} dòng train, {meta['wall_s'] / 60:.2f} phút."]
    passes = compare["pass_k"]
    tokens = compare["tokens_per_solved"]
    reg = compare["regression"]
    comparison = [
        f"k = {compare['k']} · {adapted['n_tasks']} task · adapted: {adapted['label']}.", "",
        "| Run | Prompt | pass^k | Tokens / lượt PASS |", "|---|---|---|---|",
        f"| Base | {compare['best_base_prompt']} | {score(passes['base_best'])} | {display(tokens['base_best'])} |",
        f"| Adapted | zero | {score(passes['adapted'])} | {display(tokens['adapted'])} |",
        f"| Regression ({display(reg['contract'])}) | Base → adapted | {score(reg['base'])} → {score(reg['adapted'])} | — |",
    ]
    export_table = [f"{len(export['task_ids'])} task · k = {export['k']}.", "",
                    "| File | MB | pass^k |", "|---|---|---|"]
    export_table.extend(f"| {row['file']} | {display(row['size_mb'])} | {score(row['pass_k'])} |"
                        for row in export["files"])
    for section, content in (("train", train), ("compare", comparison), ("export", export_table)):
        report = fill(report, section, content)
    report_path.write_text(report, encoding="utf-8")
    print("Đã cập nhật số liệu CP2–CP4 trong submission/REPORT.md. Hãy điền thông tin và nhận xét của bạn.")


if __name__ == "__main__":
    main()
