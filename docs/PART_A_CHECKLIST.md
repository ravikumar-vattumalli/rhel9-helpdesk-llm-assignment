# Part A review checklist

The detailed assignment places data collection/cleaning and baseline generation in Part A. Instruction JSONL creation is specified under Part B1.

| Requirement | Evidence | Result |
| --- | --- | --- |
| At least five domain PDFs | Five official RHEL 9 manuals in source_manifest.csv | Met |
| At least 300 source pages | 942 pages in the source manifest | Met |
| Page-by-page extraction and separate text files | Five domain_corpus files with PDF-page labels | Met |
| Justified minimum-length filter | 1,000 words per document; notebook explanation | Met |
| Deduplication method and threshold | Normalized page hashes and 0.90 Jaccard similarity | Met |
| English-language filtering | Seeded langdetect, threshold 0.90 | Met |
| Statistics before and after cleaning | corpus_statistics.csv and notebook tables | Met |
| Largest reduction explained | Margin cleanup: 5,234 words and seven pages | Met |
| Model loaded in bfloat16 | architecture.json and saved execution output | Met |
| Three domain prompts without a system message | Generation cell and saved chat template | Met |
| Required architecture fields | Parameter count, layers, hidden size and vocabulary size | Met |
| Saved baseline responses and observations | baseline_outputs.csv and notebook analysis | Met |
| Notebook and HTML with outputs | Executed notebook and HTML export | Met |

The automated audit is in reports/part_a_requirements_audit.json. It supplements the notebook; it is not a grading decision.

## Items for the team to review

- All three responses reached the 150-token limit; the analysis acknowledges this.
- MPS timings cannot serve as CUDA performance/cost measurements for Part C.
- Text extraction flattens tables and omits screenshots; check the source PDFs when needed.
- Review the explanations and add any required names, IDs and team details before submitting.
- Keep both the saved notebook and exported HTML current after edits.
