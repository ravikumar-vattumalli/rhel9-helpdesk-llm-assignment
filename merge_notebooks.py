"""Assemble ONE submission notebook (Parts A, B, C) from the existing executed notebooks.

Nothing is re-run: cells and their saved outputs are copied unchanged. Part C has no executed notebook,
so its section is built from the saved CSV/PNG results and states clearly what is and is not available.
Run from the repository root:  python merge_notebooks.py
"""
import json, csv, base64, uuid
from pathlib import Path

A_NB = Path("Part_A_IT_Helpdesk_Executed.ipynb")
B_NB = Path("part_b/Part_B_IT_Helpdesk.ipynb")
C_FINAL = Path("part_c/final_production_comparison.csv")
C2_CSV = Path("part_c/c2_speculative_decoding_benchmark.csv")
C_GRAPHS = [Path("part_c/C3_GPU_memory_comparison_graph.png"),
            Path("part_c/C3_estimated_cost_comparison_graph.png")]
OUT = Path("Assignment1B_V5_Combined.ipynb")

def new_id(): return uuid.uuid4().hex[:8]

def md(text):
    return {"cell_type": "markdown", "id": new_id(), "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def copy_cells(nb):
    cells = []
    for c in nb["cells"]:
        c = json.loads(json.dumps(c))            # deep copy, outputs kept as they are
        c["id"] = new_id()
        cells.append(c)
    return cells

def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def img(path):
    data = base64.b64encode(path.read_bytes()).decode()
    return f"![{path.stem}](data:image/png;base64,{data})"

a, b = load(A_NB), load(B_NB)

head = md("""# Assignment 1B: Domain LLM Adaptation & Production Optimization
**Enterprise Variant 5: IT Helpdesk & Incident Resolution Bot (RHEL 9)**

| Part | Team member | Hardware / precision |
|---|---|---|
| A: Domain corpus and baseline | Ravi | Apple GPU (MPS), bfloat16 |
| B: Instruction dataset and QLoRA fine-tuning | Deepika | NVIDIA A100 (shared), 4-bit NF4 training, bfloat16 inference |
| C: Inference optimization and production metrics | Pravin | Google Colab, NVIDIA Tesla T4, FP16 |

BITS IDs and the contribution of each member are in `CONTRIBUTIONS.md`.

**How this notebook was assembled.** The three parts were executed separately, on different hardware and in different working folders. The cells and saved outputs below were copied unchanged from each part's notebook; this combined notebook was not re-executed end to end, and the file paths in the code cells refer to each part's own folder. Timings and memory figures are comparable only within a part.
""")

c_cells = [md("""# Part C: Inference Optimization & Production Metrics

**How to read this section.** Part C was run by a different team member on Google Colab (NVIDIA Tesla T4) with the script `assignment_1b_part_c.py`. The executed notebook outputs from that run were not available when this notebook was assembled, so this section presents the saved summary results (tables and graphs) from that run. Nothing was re-run, and the numbers below are read from the saved CSV files.

**Differences from the assignment text, stated openly**
- **Precision:** the assignment asks for a bfloat16 baseline. The T4 has no native bfloat16 support, so FP16 was used for the baseline and as the compute type for 4-bit NF4.
- **Prompts:** the Colab run used generic enterprise IT helpdesk prompts (for example VPN authentication failure, account lockout, and a Linux server at 98% disk usage; ten prompts in Step 3), not the three RHEL 9 prompts from Part B3.
- **Model:** the benchmarks use the base Qwen2.5-1.5B-Instruct; the Part B adapter was not loaded (the assignment lists that as an optional extension).
- **Missing run data:** the generated texts and per-prompt timings from the decoding-strategy runs (Step 1) were not preserved.
""")]

# Step 1
c_cells.append(md("""## Step 1: Decoding strategies and sampling
The script implements greedy decoding, beam search, top-k sampling, top-p sampling and temperature scaling at 0.2, 0.7 and 1.0 on three prompts, with max_new_tokens=150. The generated texts and speed measurements from that run were not preserved, so the comparison table and the 100-word deployment analysis cannot be presented from measured data, and no claim is made about which strategy performed best.
"""))

# Step 2
c2 = {r["Decoding_Method"]: r for r in read_csv(C2_CSV)}
og, sp = c2["Ordinary Greedy"], c2["Speculative Decoding"]
c_cells.append(md(f"""## Step 2: Speculative decoding
Target model Qwen2.5-1.5B-Instruct, draft model Qwen2.5-0.5B-Instruct, greedy decoding, 150 new tokens, three prompts; the tokenizer vocabularies were checked for compatibility.

{table(["Method", "Average throughput (tok/s)", "Change vs ordinary greedy"],
       [["Ordinary greedy", og["Reported_Avg_Throughput_tok_per_sec"], "baseline"],
        ["Speculative decoding", sp["Reported_Avg_Throughput_tok_per_sec"], sp["Reported_Throughput_Change_pct"] + "%"]])}

**Observation.** Speculative decoding did not speed up generation on this T4: throughput fell by about {abs(float(sp["Reported_Throughput_Change_pct"])):.1f}%. The draft model's extra computation and the verification step cost more than they saved, so speculative decoding does not help for every model and hardware combination. Output quality was not compared, so no quality difference is reported.
"""))

# Step 3
final = {r["Configuration"]: r for r in read_csv(C_FINAL)}
fp, nf, ns = final["FP16 Baseline"], final["4-bit NF4"], final["4-bit NF4 + Speculative Decoding"]
rows = [[r["Configuration"], r["Peak_VRAM_GB"], r["Throughput_tok_per_sec"], r["Cost_Per_1M_Tokens_INR"]]
        for r in (fp, nf, ns)]
c_cells.append(md(f"""## Step 3: 4-bit quantization and production cost
Ten prompts, 150 new tokens each (1,500 generated tokens per configuration). Cost per 1M tokens = (1,000,000 / throughput in tok/s) / 3,600 x hourly rate, at the Tesla T4 rate of Rs {fp["GPU_Hourly_Rate_INR"]} per hour. These are estimates from that rate, not actual billing.

{table(["Configuration", "Peak VRAM (GB)", "Throughput (tok/s)", "Cost / 1M tokens (Rs)"], rows)}

Changes against the FP16 baseline: 4-bit NF4 used {abs(float(nf["VRAM_Change_vs_FP16_pct"])):.2f}% less peak VRAM but had {abs(float(nf["Throughput_Change_vs_FP16_pct"])):.2f}% lower throughput and a {nf["Cost_Change_vs_FP16_pct"]}% higher estimated cost; 4-bit NF4 with speculative decoding used {abs(float(ns["VRAM_Change_vs_FP16_pct"])):.2f}% less VRAM than the baseline, had {abs(float(ns["Throughput_Change_vs_FP16_pct"])):.2f}% lower throughput and a {ns["Cost_Change_vs_FP16_pct"]}% higher cost.

{img(C_GRAPHS[0])}

{img(C_GRAPHS[1])}

**Recommendation.** On this T4 run the FP16 baseline was the cheapest and fastest option (Rs {fp["Cost_Per_1M_Tokens_INR"]} per 1M tokens at {fp["Throughput_tok_per_sec"]} tok/s), so I would deploy it for this 1.5B model, which fits easily in the T4's memory. 4-bit NF4 is worth using only when VRAM is the binding constraint, since it cut peak memory from {fp["Peak_VRAM_GB"]} GB to {nf["Peak_VRAM_GB"]} GB at the price of much lower throughput and higher cost. Adding speculative decoding made both throughput and cost worse here. Output quality was not evaluated for any configuration, so quality trade-offs are unmeasured.
"""))

c_cells.append(md("""## Limitations of the Part C results
- FP16 replaced bfloat16 because of the T4, and the prompts were generic IT prompts rather than the RHEL 9 prompts of Part B3 (see above).
- Per-prompt measurements and the executed notebook outputs from the Colab run were not available, so these results are not reproduced here and Step 1 is not reported.
- Colab throughput varies with GPU allocation and load, and cost values come from the assignment's hourly rate.
"""))

cells = [head, md("# Part A: Domain Data Collection & Baseline"), *copy_cells(a),
         md("# Part B: Instruction Fine-Tuning with QLoRA"), *copy_cells(b), *c_cells]

nb = {"cells": cells, "metadata": a.get("metadata", {}), "nbformat": 4, "nbformat_minor": 5}
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

# basic structural checks
ids = [c["id"] for c in cells]
assert len(ids) == len(set(ids)), "duplicate cell ids"
code = [c for c in cells if c["cell_type"] == "code"]
assert all("outputs" in c and "execution_count" in c for c in code)
n_out = sum(len(c["outputs"]) for c in code)
print(f"wrote {OUT}: {len(cells)} cells ({len(a['cells'])} from Part A, {len(b['cells'])} from Part B, {len(c_cells)} Part C + headers)")
print(f"code cells: {len(code)}, with saved outputs: {sum(1 for c in code if c['outputs'])}, total outputs: {n_out}")
