#!/usr/bin/env python3
"""Step 4 · Merge → GGUF → quantise → serve → re-run the dev slice (20′).

    python steps/4_export.py --adapter adapters/n21-lora                 # f16 + Q8_0 + Q4_K_M
    python steps/4_export.py --adapter adapters/n21-lora --limit 20 --quants Q4_K_M

Needs llama.cpp: macOS `brew install llama.cpp`; Linux/Colab: the script downloads the pinned prebuilt
build. The converter (convert_hf_to_gguf.py) is fetched from the same tag.
Compares every exported file against the pre-export score in results/adapted-<contract>-zero.json.
Free track: --bench <same benchmark as step 3> [--model <base>] compares against results/adapted-custom-zero.json.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

from _common import ROOT, banner

from labkit import data, evaluate, export
from labkit.generate import ServerBackend

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--contract", default="tool", choices=["tool", "sql"])
ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
ap.add_argument("--k", type=int, help="must match CP3; defaults to the saved number of trials")
ap.add_argument("--limit", type=int)
ap.add_argument("--port", type=int, default=8090, help="llama-server port (Colab already uses 8080)")
ap.add_argument("--no-template-kwargs", action="store_true",
                help="experiment: do NOT send enable_thinking=false to the server (what changes?)")
ap.add_argument("--reuse-gguf", action="store_true", help="replay the main export on the exact same files and task IDs")
ap.add_argument("--results-dir", type=Path, help="directory for the round-trip results")
ap.add_argument("--bench", help="free track: re-run YOUR benchmark on the GGUF (same file as step 3)")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="free track: the base model of the adapter")
ap.add_argument("--scorer", default="exact")
ap.add_argument("--threshold", type=float)
ap.add_argument("--max-new", type=int, default=256)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(a):
    from labkit import custom

    main_results = ROOT / "results"
    results_dir = ROOT / (a.results_dir or ("results/bonus/template" if a.no_template_kwargs else "results"))
    if a.reuse_gguf and results_dir.resolve() == main_results.resolve():
        ap.error("--reuse-gguf requires a separate results directory")
    name = "custom" if a.bench else a.contract
    before_path = main_results / f"adapted-{name}-zero.json"
    if not before_path.is_file():
        ap.error(f"run CP3 first: missing {before_path.name}")
    before = json.loads(before_path.read_text(encoding="utf-8"))
    if (ROOT / a.adapter).resolve() != (ROOT / before["adapter"]).resolve():
        ap.error("use the same adapter as CP3")
    if a.k is not None and a.k != before["k"]:
        ap.error(f"CP3 used k={before['k']}; omit --k or use the same value")
    if a.limit is not None and a.limit < 1:
        ap.error("--limit must be positive")
    if a.bench != before.get("bench"):
        ap.error("use the same benchmark as CP3")
    bench = custom.Bench(a.bench, default_scorer=a.scorer, threshold=a.threshold) if a.bench else None
    tasks = bench.items if bench else [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == a.contract]
    id_key = "id" if bench else "task_id"
    main = None
    if a.reuse_gguf:
        main_path = main_results / "export.json"
        if not main_path.is_file():
            ap.error("finish the main export before reusing its GGUF files")
        main = json.loads(main_path.read_text(encoding="utf-8"))
        if (ROOT / main["adapter"]).resolve() != (ROOT / a.adapter).resolve() or main["bench"] != a.bench:
            ap.error("replay requires the original export's adapter and benchmark")
        if main["k"] != before["k"] or main["temperature"] != before["temperature"]:
            ap.error("CP3 settings changed since the main export; run CP4 again")
    eligible = set(main["task_ids"] if main else before["task_ids"])
    dev = [t for t in tasks if t[id_key] in eligible]
    if main and {t[id_key] for t in dev} != eligible:
        ap.error("the benchmark no longer contains the original export tasks")
    if not main:
        dev = dev[:a.limit]
    ids = sorted(t[id_key] for t in dev)
    before = evaluate.slice_run(before, ids)
    rows = [before | {"name": "adapted (HF, trước export · cùng task)"}]

    tools = export.llama_tools()
    if not tools["server"] or (not main and not tools["quantize"]):
        tools.update(export.fetch_binaries())
    src = Path(tools["src"]) if tools["convert"] else export.fetch_converter()
    if main:
        files = [ROOT / "out" / row["file"] for row in main["files"] if row["file"].endswith(".gguf")]
        if not files or any(not f.is_file() for f in files):
            ap.error("the GGUF files from the main export are missing")
    else:
        banner("merge")
        merged = export.merge(a.adapter, "out/merged", model_id=a.model)
        banner("convert → GGUF f16")
        f16 = export.convert(merged, ROOT / "out" / ("custom-f16.gguf" if bench else "n21-f16.gguf"), src)
        files = [f16] + [export.quantize(tools["quantize"], f16, q) for q in a.quants]
    hashes = {f.name: sha256(f) for f in files}
    if main and main.get("sha256") != hashes:
        ap.error("GGUF files differ from the main export; rerun CP4 before the replay")
    templates = {f.name: bool(export.gguf_template(f, src)) for f in files}
    if not all(templates.values()):
        ap.error(f"missing chat template: {', '.join(f for f, present in templates.items() if not present)}")

    gpu = 99 if platform.system() == "Darwin" else 0
    settings = {"mode": "zero", "k": before["k"], "temperature": before["temperature"], "label": "live"}
    for f in files:
        banner(f"serve {f.name}")
        with export.Server(tools["server"], f, port=a.port, gpu_layers=int(os.environ.get("N21_GPU_LAYERS", gpu))) as srv:
            be = ServerBackend(srv.url, label=f.name, send_template_kwargs=not a.no_template_kwargs)
            r = (custom.evaluate(be, bench, dev, max_new_tokens=a.max_new, **settings) if bench
                 else evaluate.run(be, dev, a.contract, **settings))
        if r["task_ids"] != ids:
            raise RuntimeError(f"task IDs differ from the HF reference for {f.name}")
        r.update(name=f.name, size_mb=round(f.stat().st_size / 1e6, 1), adapter=a.adapter,
                 adapter_origin=before.get("adapter_origin"), evaluation="live",
                 template_kwargs_sent=not a.no_template_kwargs)
        evaluate.save(r, "export-" + f.stem, results_dir)
        rows.append(r)

    out = {"files": [{"file": r["name"], "size_mb": r.get("size_mb"), "pass_k": r["pass_k"], "pass1": r["pass1"],
                      "tokens_per_solved": r["tokens_per_solved"], "format": r["format"]} for r in rows],
           "adapter": a.adapter, "k": before["k"], "temperature": before["temperature"], "task_ids": ids,
           "template_in_gguf": all(templates.values()), "templates": templates, "sha256": hashes, "same_task_ids": True,
           "template_kwargs_sent": not a.no_template_kwargs, "track": "free" if bench else "logix", "bench": a.bench}
    evaluate.save(out, "export", results_dir)
    print("\n" + evaluate.table(rows))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    run(ap.parse_args())
