#!/usr/bin/env python3
"""Check your submission before the deadline (23h59 GMT+7 on lab day). It checks deliverables, not how you built them.

    python verify.py [--bonus]
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R, S = ROOT / "results", ROOT / "submission"
rows = []
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bonus", action="store_true", help="check all four LogiX bonus experiments")
args = parser.parse_args()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check(name, ok, hint="", info=False):
    rows.append(("INFO" if info else "PASS" if ok else "FAIL", name, "" if ok else hint))


def load(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


# 1 · mask audit
m = S / "mask_audit.md"
txt = m.read_text(encoding="utf-8") if m.exists() else ""
check("1 · submission/mask_audit.md có phần được tính loss", "```" in txt and "Phần được tính loss" in txt,
      "chạy: python steps/1_mask_audit.py   (đường tự do: --data <file>)")
note = txt.split("## Nhận xét của bạn")[-1] if "## Nhận xét của bạn" in txt else ""
note = re.sub(r"<!--.*?-->", "", note, flags=re.S).strip()
check("1 · mask audit có 3–5 câu nhận xét và đã xoá dòng auto",
      3 <= len(re.findall(r"[.!?](\s|$)", note)) <= 5 and "<!-- auto -->" not in txt,
      "viết 3–5 câu ở cuối mask_audit.md, xoá dòng <!-- auto -->")
audit = load(R / "mask_audit.json") or {}
free_audit = audit.get("track") == "free"
decision = audit.get("mode") == "decision" and audit.get("prompt_alignment_ok") is True
check("1 · results/mask_audit.json lưu mask thật và loại tool result",
      (decision or free_audit) and audit.get("tool_results_supervised") is False
      and 0 < audit.get("n_supervised", 0) <= audit.get("n_tokens", 0),
      "chạy lại ô CP1 của notebook đang dùng")

# 2/3 · comparison on the same IDs
cmp_ = load(R / "compare.json")
free = bool(cmp_) and cmp_.get("track") == "free"
check(f"đường đi: {'tự do (dữ liệu/benchmark của nhóm)' if free else 'LogiX'}", True, info=True)
check("3 · results/compare.json (base best prompt vs adapted)", cmp_ is not None,
      "chạy: python steps/3_compare.py --adapter <adapter>")
run_names = (cmp_ or {}).get("runs") or [p.stem for p in R.glob("*.json") if p.stem.startswith(("base-", "adapted-"))]
runs = {name: load(R / f"{name}.json") for name in run_names}
if cmp_:
    c = cmp_["trained_contract"]
    base = [r for k, r in runs.items() if r and k.startswith(f"base-{c}-")]
    ad = runs.get(f"adapted-{c}-zero")
    live = bool(ad) and ad.get("label") == "live"
    meta = load(R / "train_meta.json") or (load(ROOT / ad["adapter"] / "train_meta.json") if live and ad.get("adapter") else None)
    smoke = load(R / "smoke_meta.json") or (load(ROOT / (ad["adapter"] + "-smoke") / "train_meta.json") if live and ad.get("adapter") else None)
    if live:
        check("2 · có smoke run 32 dòng và metadata train chính",
              bool(meta and smoke and smoke["dataset"]["rows"] == min(32, meta["dataset"]["rows"])
                   and meta["dataset"]["rows"] > 0),
              "chạy các ô CP2 hoặc lưu train_meta và smoke_meta vào results/")
    check("3 · base và adapted chấm trên CÙNG task IDs và k", bool(ad and base) and all(
          b["task_ids"] == ad["task_ids"] and b["k"] == ad["k"] == cmp_["k"] for b in base),
          "đừng đổi --limit giữa các run")
    check("3 · base có zero và few để chọn baseline mạnh nhất", {b["mode"] for b in base} >= {"zero", "few"})
    has_reg = "regression" in cmp_ and cmp_["regression"]["base"] is not None
    if free and not has_reg:
        check("3 · không có regression check (--regress none): giải thích lý do trong REPORT", True, info=True)
    else:
        check("3 · có regression check trên thứ không được train", has_reg, "bỏ --regress none, hoặc đưa một benchmark khác")
    check("3 · mỗi run có nhãn live/recorded và đủ trial", all(
          r and r.get("label") in ("live", "recorded") and len(r.get("trials", [])) == r["n_tasks"] * r["k"]
          for r in runs.values()))
    if base and ad:
        best = max(base, key=lambda run: (run["pass_k"], run.get("mean_score", 0)))
        check("3 · compare.json khớp kết quả từng run",
              cmp_["best_base_prompt"] == best["mode"]
              and cmp_["pass_k"] == {"base_best": best["pass_k"], "adapted": ad["pass_k"]}
              and cmp_["tokens_per_solved"] == {"base_best": best["tokens_per_solved"], "adapted": ad["tokens_per_solved"]}
              and (R / "summary.md").is_file())
    check(f"3 · pass^k: base {cmp_['pass_k']['base_best']} → adapted {cmp_['pass_k']['adapted']} "
          f"(không chấm theo ai thắng)", True, info=True)

# free track: data card + held-out evidence
if free:
    fc = load(R / "free_check.json")
    check("1 · results/free_check.json (bước 1 với --data)", fc is not None,
          "chạy: python steps/1_mask_audit.py --data <train> --bench <bench>")
    ov = (cmp_ or {}).get("overlap") or (fc or {}).get("overlap")
    check("3 · đã đo overlap train ↔ benchmark", ov is not None, "bước 3 cần --data (hoặc data/custom/train.jsonl)")
    if ov:
        check(f"3 · overlap exact/near/group = {ov['exact']}/{ov['near']}/{ov['same_group']} (nên là 0, hoặc giải thích)",
              True, info=True)
    dc = S / "DATA_CARD.md"
    dt = dc.read_text(encoding="utf-8") if dc.exists() else ""
    dholes = len(re.findall(r"\[(?:điền|viết|số)[^\]]*\]", dt))
    check("DATA_CARD.md đã điền (nguồn, license, cách làm sạch, benchmark đo gì)", dc.exists() and dholes == 0,
          f"còn {dholes} ô trống trong submission/DATA_CARD.md")

# 4 · export round-trip
ex = load(R / "export.json")
export_files = [row["file"] for row in (ex or {}).get("files", []) if row["file"].endswith(".gguf")]
check("4 · results/export.json: ít nhất hai GGUF đã chạy lại trên dev", len(export_files) >= 2,
      "chạy: python steps/4_export.py --adapter <adapter>")
if ex:
    check("4 · GGUF mang chat template", ex.get("template_in_gguf", False))
    check("4 · GGUF và HF được so trên cùng task IDs và k",
          ex.get("same_task_ids") and ex.get("k") == (cmp_ or {}).get("k") and bool(ex.get("task_ids")))

# report
rep = S / "REPORT.md"
rt = rep.read_text(encoding="utf-8") if rep.exists() else ""
holes = len(re.findall(r"\[(?:điền|viết|số)[^\]]*\]", rt))
check("REPORT.md đã điền (không còn ô [điền …])", rep.exists() and holes == 0, f"còn {holes} ô trống")
if cmp_ and rt:
    nums = [cmp_["pass_k"][key] for key in ("base_best", "adapted")]
    check("REPORT.md dùng đúng số pass^k trong results/compare.json",
          all(f"{n:.2f}" in rt or str(n) in rt for n in nums), f"cần thấy {nums} trong REPORT.md")

team_file = ROOT / "TEAM.md"
team = team_file.read_text(encoding="utf-8") if team_file.is_file() else ""
team_rows = re.findall(r"^\|\s*\d+\s*\|\s*([^|]+)\|\s*([^|]+)\|\s*([^|]+)\|", team, re.M)
check("TEAM.md có thông tin thành viên và đóng góp", bool(team_rows) and not re.search(r"\[(?:điền|viết|số|L3A / L3B)", team),
      "điền người thực hiện, MSSV, vai trò và đóng góp, xoá các dòng mẫu không dùng")

if args.bonus:
    bonus = R / "bonus"
    sweep = (load(bonus / "sweep/sweep.json") or {}).get("runs", [])
    grid = {(r, lr) for r in (4, 16, 64) for lr in (5e-5, 2e-4, 5e-4)}
    check("Bonus · rank × learning rate có đủ 9 cấu hình", {(r["r"], r["lr"]) for r in sweep} == grid
          and all(r["alpha"] == 32 for r in sweep))
    attention = load(bonus / "attention/attention.json") or {}
    check("Bonus · attention-only có số tham số trong 2% so với all-linear",
          len(attention.get("runs", [])) == 2 and attention.get("relative_parameter_gap", 1) <= 0.02)
    dual = load(bonus / "dual/dual.json") or {}
    check("Bonus · train tool + SQL và đo regression số học",
          dual.get("trained_contracts") == ["tool", "sql"] and len(dual.get("runs", [])) == 6
          and bool(dual.get("regression_task_ids")))
    tpl = load(bonus / "template/template.json") or {}
    check("Bonus · bỏ kwargs trên cùng GGUF, task IDs và k",
          bool(ex and tpl) and tpl["task_ids"] == ex.get("task_ids") and tpl["k"] == ex.get("k")
          and {row["file"] for row in tpl["runs"]} == set(export_files))
    report_text = re.sub(r"<!--.*?-->", "", rt, flags=re.S)
    bonus_note = re.split(r"^##.*Bonus[^\n]*$", report_text, maxsplit=1, flags=re.M)
    check("Bonus · REPORT có phần diễn giải kết quả", len(bonus_note) == 2 and bool(bonus_note[-1].strip())
          and all((bonus / name / "summary.md").is_file() for name in ("sweep", "attention", "dual", "template")))

adapters = list(ROOT.glob("adapters/*/adapter_config.json"))
check(f"adapter trong repo: {[str(a.parent.relative_to(ROOT)) for a in adapters] or 'không có (dùng recorded?)'}",
      True, info=True)

w = max(len(n) for _, n, _ in rows)
for s, n, h in rows:
    print(f"{s:5} {n:<{w}}  {h}")
fails = sum(s == "FAIL" for s, _, _ in rows)
print(f"\n{fails} FAIL" if fails else "\nOK: đủ deliverable. Điểm nằm ở chất lượng so sánh và nhận xét, không ở ai thắng.")
sys.exit(1 if fails else 0)
