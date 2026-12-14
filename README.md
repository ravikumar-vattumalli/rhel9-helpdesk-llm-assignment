# RHEL 9 Helpdesk LLM Assignment

Enterprise Variant 5: **IT Helpdesk & Incident Resolution Bot**.

This project uses five official Red Hat manuals to build a RHEL 9 helpdesk dataset and study domain adaptation. Part A is complete. Parts B and C will build on the same cleaned documents and model.

## Current status

| Part | Work | Status |
| --- | --- | --- |
| A | PDF collection, cleaning, model architecture and baseline | Complete; saved outputs verified |
| B | Instruction dataset, QLoRA training and comparison | To do |
| C | Decoding, speculative decoding, quantization and costs | To do |

The corpus started with 942 PDF pages. Cleaning retained five text files containing 929 pages and 233,642 words. The baseline uses `Qwen/Qwen2.5-1.5B-Instruct` in bfloat16 on an Apple GPU (MPS).

## Start here

- Open [the HTML report](Part_A_IT_Helpdesk_Executed.html) to read Part A with its outputs.
- Use [the executed notebook](Part_A_IT_Helpdesk_Executed.ipynb) for the editable work.
- Follow [the team handoff](TEAM_HANDOFF.txt) for Parts B and C.
- Record actual work in [CONTRIBUTIONS.md](CONTRIBUTIONS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) when making changes.
- Review [the requirement checklist](docs/PART_A_CHECKLIST.md) before submission.

`Part_A_IT_Helpdesk.ipynb` is the preparation notebook. It is not the executed submission. `Part_A_Submission.zip` is a generated handoff bundle; ZIP files are excluded from Git.

## Files the team will use

| Path | Purpose |
| --- | --- |
| `domain_corpus/` | Cleaned text for Part B dataset creation |
| `raw_pdfs/` | Original manuals for checking page references and tables |
| `reports/source_manifest.csv` | Document titles, URLs, page counts and hashes |
| `reports/corpus_statistics.csv` | Counts before and after each cleaning step |
| `reports/evaluation_prompts.json` | Three fixed comparison questions |
| `reports/baseline_outputs.csv` | Unedited baseline answers and generation settings |
| `reports/architecture.json` | Measured parameter count and architecture |
| `reports/no_system_chat_template.jinja` | Saved comparison chat template |
| `tokenizer/` | Saved tokenizer for consistent later comparisons |
| `scripts/` | Data preparation, execution, export and verification |

## Reproduce Part A

Use a separate checkout if you want to preserve the submitted results. Execution writes to the same report and executed-notebook paths.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_model.py
python scripts/execute_part_a.py
```

The downloader retrieves the public model weights into `.cache/huggingface/`. They are roughly 3.1 GB and are not stored in Git. The fixed checkpoint revision is `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

The notebook uses available CUDA, MPS or CPU hardware while retaining bfloat16. The backend must support the required operations. A local Jupyter kernel connection is required. CPU generation can be slow.

After a new run, review the outputs and update `reports/baseline_review.txt` if the answers change. The finalizer also supplies the notebook introduction from `scripts/finalize_part_a.py`; edit that source if changing the introduction or adding team details there.

```bash
python scripts/finalize_part_a.py
python scripts/verify_part_a.py
```

The finalizer exports HTML, verifies the evidence and rebuilds `Part_A_Submission.zip`. It does not submit anything to the course portal.

To rerun only corpus preparation with the existing PDFs:

```bash
python scripts/prepare_corpus.py --offline
```

## Decisions to keep consistent

The baseline uses greedy decoding, seed 42, `max_new_tokens=150`, and no system message. Use the saved model, tokenizer, template and questions for the Part B comparison.

All three baseline answers hit the token limit. The networking answer is incomplete and the LVM answer contains an error; these findings are discussed in the notebook. Keep the original responses unchanged so later improvements can be assessed honestly.

Part C must benchmark its configurations on the same supported CUDA GPU. Do not combine the MPS timings with CUDA timings or the assignment's T4/A100 hourly rates.

## Team and source notes

Team membership and individual contributions are awaiting confirmation; see [CONTRIBUTIONS.md](CONTRIBUTIONS.md). See [the GitHub setup guide](docs/GITHUB_SETUP.md) for repository and collaborator setup.

AI tools assisted with code preparation and analysis drafting. Team members should review and understand the work before submission, as required by the course instructions. No manual runtime checks on a RHEL server are claimed.

The manuals, extracted text, tokenizer and model have their own upstream terms. Source URLs and hashes are preserved in the manifest. No project-wide open-source license has been selected; see [source notes](docs/SOURCES_AND_REUSE.md).
