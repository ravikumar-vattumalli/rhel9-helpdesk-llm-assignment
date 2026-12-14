# Working on this assignment

Read README.md and TEAM_HANDOFF.txt before changing the experiment. Agree on ownership of Parts B and C, then update CONTRIBUTIONS.md.

## Suggested workflow

1. Create a branch for your work, such as `part-b-dataset` or `part-c-benchmarks`.
2. Keep changes focused. Coordinate before editing a shared notebook to avoid conflicting output cells.
3. Preserve the original Part A baseline and source provenance. Save new experimental outputs separately.
4. Run the checks relevant to your changes and record the commands and results.
5. Open a pull request, ask a teammate to review it, and update the contribution log with what you actually completed.

## Experiment rules

- Build instruction pairs only from the cleaned corpus and verify table-derived answers against the original PDFs.
- Follow the course's minimum pair count, response length, sampling and template-diversity requirements in instructions.txt.
- Save the dataset-generation method, seed, train/evaluation counts and training hyperparameters.
- Use the saved model, tokenizer and three prompts for Part B comparisons.
- Keep measured results unchanged. Explain errors, truncation and failures in the analysis.
- Use the same CUDA GPU and consistent settings when comparing Part C performance and costs.

## What to commit

Commit source code, documentation, the required executed notebooks, evaluation results and the reviewed dataset. Keep source manifests and provenance with the data.

Do not commit virtual environments, model caches, downloaded weights, credentials, temporary files or training checkpoints. The .gitignore covers common paths, but inspect `git status` and your staged diff before pushing. Coordinate a separate location for large adapter/checkpoint files and record how to retrieve them.

## Part A validation

```bash
python scripts/verify_part_a.py
```

After editing the narrative, update its source text/script as described in README.md, then run the finalizer to refresh HTML and the handoff ZIP. Review the regenerated notebook before committing it.

## Final integration

Merge Parts A, B and C into the required final notebook and export HTML with outputs visible. Include the final instruction_dataset.jsonl and cleaned domain_corpus files. Follow the course portal's naming and upload requirements. A GitHub push is not a course submission.
