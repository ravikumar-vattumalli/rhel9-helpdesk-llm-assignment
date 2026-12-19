# Contributions - Assignment 1B (Enterprise Variant 5: IT Helpdesk \& Incident Resolution Bot)

Domain: RHEL 9 system settings, networking, software, storage and logical volumes.

## Team

|Member|BITS ID|Part|Responsibility|
|-|-|-|-|
|Ravi Kumar Vattumalli|2025AA05029|Part A|Domain corpus and baseline|
|Deepika S|2025AA05609|Part B|Instruction dataset and QLoRA fine-tuning|
|Praveenkumar |2025AA05841|Part C|Inference optimization and production metrics|

Parts A, B and C were each carried out by the member named above.

## Part A - Ravi

* Collected five RHEL 9 source PDFs (942 pages) and extracted them page by page into five text files in `domain\_corpus/`.
* Cleaned the text and ran length, English-language and deduplication checks, with before/after statistics.
* Documented the model architecture (Qwen2.5-1.5B-Instruct, pinned revision) and saved three bfloat16 baseline answers with their generation settings.
* Produced the executed notebook and HTML and the verification report.
* Environment: Apple MPS, transformers 4.57.6.

## Part B - Deepika

* Sampled 100 passages (20 evenly spread pages per manual) with sample passages. 
* Built `instruction\_dataset.jsonl`: 60 instruction/response pairs, 12 per manual (23 factual, 25 procedural, 12 comparative), each traceable to a manual and page in `part\_b/data/question\_answer\_pairs.csv`. Responses are at least 30 words and 1-3 sentences, and no single question opener exceeds 20%.
* Split the data 80/20 with seed 42, stratified by manual (48 train / 12 evaluation).
* Trained one QLoRA configuration, Adapter B (r=16, alpha=32, q\_proj and v\_proj; 4-bit NF4; 5 epochs, 30 steps, effective batch size 8, learning rate 2e-4, max sequence length 512). Held-out loss fell from 2.63 (base model) to 2.30.
* Compared the adapter with the Part A baseline on the same three prompts and settings, and re-ran the untrained model on the same GPU as a like-for-like reference. Findings: shorter answers that stop on their own, but mixed factual accuracy.

## Part C - Pravin

* Wrote the Part C experiment code (`assignment\_1b\_part\_c.py`) covering C1 (seven decoding strategies on three prompts), C2 (speculative decoding with Qwen2.5-0.5B-Instruct as the draft model for Qwen2.5-1.5B-Instruct) and C3 (an FP16 baseline, 4-bit NF4, and NF4 with speculative decoding on ten prompts).
* Wrote `Part\_C\_Report.pdf`, reporting C2 average throughput and C3 peak VRAM, throughput and estimated cost per million tokens.
* Environment: Google Colab, NVIDIA Tesla T4 (FP16 in place of BF16, which the T4 does not support).



## Use of AI assistance

AI assistants were used responsibly for drafting code and first drafts of text. An AI assistant helped draft the passage sampler, the initial question/answer pairs, the training and evaluation code and a final draft of the written analysis.



## Submitted files

|File|Content|
|-|-|
|`Assignment1B\_V5\_Combined.ipynb` and `.html`|One notebook with outputs for Parts A, B and C (cells and saved outputs copied unchanged from each part's executed notebook; Part C reproduces the saved summary results)|
|`instruction\_dataset.jsonl`|The 60 instruction/response pairs used for fine-tuning (Part B)|
|`domain\_corpus/\*.txt`|The five cleaned domain text files (Part A)|
|`CONTRIBUTIONS.md`|This file|

Supporting material (adapter weights, training logs, comparison files, source PDFs) is in the team's GitHub repository.

Different parts ran on different hardware (A: Apple MPS; B: NVIDIA A100; C: Tesla T4), so timings and memory figures are only comparable within a part.



Refer below GitHub Repo Link for full execution files and intermediate reports.



