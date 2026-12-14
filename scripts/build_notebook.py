from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
nb=nbf.v4.new_notebook(); cells=[]
def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))
md('''# Part A — IT Helpdesk & Incident Resolution
**Variant 5. Scope:** RHEL 9 administration: settings, networking, software, storage, and logical volumes.

**Status:** Preparation notebook. Part A is complete only after corpus checks and all baseline cells succeed, outputs are saved, and you add your own observations.

## Colab quick start
1. Upload this notebook using **File → Upload notebook**.
2. A native bfloat16 CUDA GPU is preferred. For Part A only, the notebook can use Apple GPU (MPS) or CPU bfloat16 when CUDA is unavailable. MPS/CPU timings must not be mixed with CUDA GPU timings in Part C.
3. Run cells in order. The notebook downloads its own PDFs; no local scripts need uploading.
4. Review extracted samples, write observations, save the executed notebook, export HTML, and download the artifact ZIP.

AI assisted preparation must be reviewed and understood by the student. Do not submit this unexecuted notebook as completed work.''')
code('%pip -q install "pypdf>=5,<7" "langdetect==1.0.9" "pandas>=2,<3" "transformers>=4.45,<5" "accelerate>=1,<2" "nbconvert>=7,<8"')
code('''from pathlib import Path
import json, sys, csv, random, platform
ROOT = Path.cwd() / "part_a_work"
ROOT.mkdir(exist_ok=True)
(ROOT / "scripts").mkdir(exist_ok=True)
print("Working directory:", ROOT)''')
md('''## A1. Collect and clean the PDFs
Five official English manuals are selected to keep terminology and operating-system version consistent. Sources and SHA-256 hashes are recorded in `reports/source_manifest.csv`.

Cleaning choices:
- **1,000 words per document:** excludes title-only, failed, or very thin extractions while preserving short useful manuals.
- **Margin cleanup:** removes recurring first/last lines and isolated page numbers, preserving interior code lines.
- **English filter:** seeded `langdetect`, sampled throughout each document, with English probability ≥0.90. This probability is a detector score, not a calibrated certainty.
- **Deduplication:** normalized exact-page hashes and ≥0.90 Jaccard similarity of five-word shingles for longer pages. This catches near-duplicate pages, but not all differently paginated repeated sections.
- **Final check:** at least five useful documents must remain. Source PDFs must total at least 300 pages.

Statistics report each step in order, so the preceding row is its “before” state. Page counts refer to source pages retained; word counts exclude inserted provenance labels.''')
source=(ROOT/'scripts/prepare_corpus.py').read_text()
code('pipeline_source = '+repr(source)+'\n(ROOT / "scripts" / "prepare_corpus.py").write_text(pipeline_source, encoding="utf-8")\nimport importlib.util\nspec = importlib.util.spec_from_file_location("prepare_corpus", ROOT / "scripts" / "prepare_corpus.py")\npipeline = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(pipeline)\nsummary = pipeline.run()')
code('''import pandas as pd
from IPython.display import display
for filename in ["source_manifest.csv", "corpus_statistics.csv", "language_checks.csv"]:
    print(filename)
    display(pd.read_csv(ROOT / "reports" / filename))
print("Largest reduction by words:", summary["largest_word_reduction"])
print("Cleaning events:", (ROOT / "reports" / "cleaning_events.json").read_text()[:5000])''')
code('''pages = [json.loads(line) for line in (ROOT / "reports" / "clean_pages.jsonl").read_text().splitlines()]
rng = random.Random(42)
for document in sorted({p["document"] for p in pages}):
    candidates = [p for p in pages if p["document"] == document and len(p["text"].split()) > 100]
    for p in rng.sample(candidates, min(2, len(candidates))):
        print(f"\\n--- {document}, PDF page {p['page']} ---\\n{p['text'][:1800]}")''')
md('''### Student observations — complete after reviewing the outputs
- Which step removed the most **words**, and why? Do page counts tell the same story?
- Did all five documents pass the language and length checks?
- Compare the sampled text with the original PDF pages. Note broken tables, code, or missing content and any corrections.
- Explain why the retained material supports an IT helpdesk assistant.

**Corpus review (AI-assisted; student should verify):** Margin cleanup removed the most words (5,234, versus 420 from deduplication) and the most pages (7 versus 6). Repeated headers, footers and page numbers explain this reduction. All five documents passed the 1,000-word threshold and English probability threshold. The 942 source pages became 929 retained pages containing 233,642 words.

Visual spot-checks against original PDF pages: logical_volumes p39, networking p18, software p28, storage p80, and system_settings p39. Commands and procedural text were retained, but inline formatting introduces extra line breaks, the RAID table becomes a sequence of cells, and the web-console screenshot is absent from text extraction. The warning glyph in the software manual also survives as an extraction artifact. Read table answers against their source PDF before constructing Part B examples; no semantic rewriting was applied to the corpus. These five checks are a sample, not proof that every page is error-free.

The corpus supports package-update, network, storage and log-troubleshooting questions for RHEL 9. It does not establish company-specific escalation policies or cover every enterprise helpdesk platform.''')
md('''## A2. Base-model baseline
Proposed model: [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), before any domain adaptation. Its modest size keeps this exercise manageable; retain this model and tokenizer in later parts. “Base model” here means the original checkpoint before our QLoRA adaptation.

The upstream Qwen chat template inserts a default system message. We use the same role delimiters with a minimal user/assistant template that **does not insert any system message**. Save this template and reuse it for later comparisons.

No model outputs in this notebook are pre-filled. They are generated by the following cells.''')
code('''import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
print("Python:", platform.python_version(), "PyTorch:", torch.__version__, "Transformers:", transformers.__version__)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
if DEVICE == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM GB:", torch.cuda.get_device_properties(0).total_memory / 1024**3)
    if torch.cuda.get_device_capability(0)[0] < 8 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a native bfloat16 GPU or a CPU runtime; do not silently change dtype.")
elif DEVICE == "mps":
    probe = torch.ones((2, 2), device="mps", dtype=torch.bfloat16)
    assert (probe @ probe).dtype == torch.bfloat16
    print("Apple GPU / MPS bfloat16 baseline; benchmark Part C configurations on matching hardware.")
else:
    torch.set_num_threads(4)
    probe = torch.ones((2, 2), dtype=torch.bfloat16)
    assert (probe @ probe).dtype == torch.bfloat16
    print("CPU bfloat16 baseline; rerun benchmarks on the Part C GPU.")
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
set_seed(42)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
NO_SYSTEM_TEMPLATE = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
tokenizer.chat_template = NO_SYSTEM_TEMPLATE
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": DEVICE})
model.eval()
assert next(model.parameters()).dtype == torch.bfloat16
architecture = {
    "model_id": MODEL_ID, "revision": getattr(model.config, "_commit_hash", None),
    "total_parameters": sum(p.numel() for p in model.parameters()),
    "decoder_layers": model.config.num_hidden_layers,
    "hidden_size": model.config.hidden_size,
    "vocabulary_size": model.config.vocab_size,
    "dtype": str(next(model.parameters()).dtype),
    "device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else ("Apple GPU (MPS)" if DEVICE == "mps" else None),
    "torch_version": torch.__version__, "transformers_version": transformers.__version__,
}
print(json.dumps(architecture, indent=2))
(ROOT / "reports" / "architecture.json").write_text(json.dumps(architecture, indent=2))
(ROOT / "reports" / "no_system_chat_template.jinja").write_text(NO_SYSTEM_TEMPLATE)
tokenizer.save_pretrained(ROOT / "tokenizer")''')
code('''PROMPTS = [
    "On RHEL 9, how do you inspect NetworkManager connection profiles and check the status of network devices using nmcli?",
    "On RHEL 9, how do you check for available package updates and update a specific package using DNF?",
    "In RHEL 9 Logical Volume Manager, what is the difference between a physical volume, a volume group, and a logical volume?",
]
(ROOT / "reports" / "evaluation_prompts.json").write_text(json.dumps(PROMPTS, indent=2))
import time
results = []
for i, prompt in enumerate(PROMPTS, 1):
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    assert "<|im_start|>system" not in rendered
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    if DEVICE == "cuda": torch.cuda.synchronize()
    elif DEVICE == "mps": torch.mps.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=150, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    if DEVICE == "cuda": torch.cuda.synchronize()
    elif DEVICE == "mps": torch.mps.synchronize()
    elapsed = time.perf_counter() - start
    generated = output[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True)
    results.append(dict(prompt_id=i, prompt=prompt, response=answer, generated_tokens=len(generated),
                        seconds=elapsed, tokens_per_second=len(generated)/elapsed,
                        model_id=MODEL_ID, device=DEVICE, dtype="bfloat16", max_new_tokens=150, decoding="greedy", seed=42))
    print(f"\\nPROMPT {i}: {prompt}\\nBASELINE: {answer}")
with (ROOT / "reports" / "baseline_outputs.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader(); writer.writerows(results)
# These timings are baseline diagnostics, not the controlled 10-prompt Part C benchmark.
display(pd.DataFrame(results))''')
md('''### Student baseline observations
For each response, check correctness against your corpus, use of terminology, completeness, and unsupported claims. Keep these same three prompts for Part B3. A weak baseline is still a valid measured result.

**Your observations:** _Pending model execution and student review._

## Save your work
Save/download this **executed** notebook. For HTML, upload that saved `.ipynb` to the Colab Files pane, set its path in the export cell, and run that cell. The ZIP contains the corpus, audit reports, and baseline CSV; the notebook must also be saved separately.''')
code('''assert len(list((ROOT / "domain_corpus").glob("*.txt"))) >= 5
assert (ROOT / "reports" / "baseline_outputs.csv").exists(), "Run the baseline first."
import shutil
archive = shutil.make_archive(str(ROOT.parent / "part_a_artifacts"), "zip", ROOT)
print("Artifact ZIP:", archive)
try:
    from google.colab import files
    files.download(archive)
except ImportError:
    pass''')
code('''# Run after saving the executed notebook and uploading it to Colab's Files pane.
EXECUTED_NOTEBOOK = Path("/content/Part_A_IT_Helpdesk.ipynb")
if not EXECUTED_NOTEBOOK.exists():
    print("Save the executed notebook, upload it here, and set EXECUTED_NOTEBOOK to its path.")
else:
    import nbformat
    from nbconvert import HTMLExporter
    saved = nbformat.read(EXECUTED_NOTEBOOK, as_version=4)
    html, _ = HTMLExporter().from_notebook_node(saved)
    html_path = EXECUTED_NOTEBOOK.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    print("HTML exported:", html_path)
    try:
        from google.colab import files
        files.download(str(html_path))
    except ImportError:
        pass''')
nb.cells=cells
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'Part_A_IT_Helpdesk.ipynb'}}
nbf.validate(nb)
nbf.write(nb,ROOT/'Part_A_IT_Helpdesk.ipynb')
print('Created notebook with',len(cells),'cells')
