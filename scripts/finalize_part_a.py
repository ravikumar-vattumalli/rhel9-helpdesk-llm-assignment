"""Export and package Part A only after model execution and response review."""
from pathlib import Path
import subprocess,sys,zipfile
import nbformat
from nbconvert import HTMLExporter
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'Part_A_IT_Helpdesk_Executed.ipynb'
nb=nbformat.read(path,as_version=4)
review=(ROOT/'reports/baseline_review.txt').read_text()
nb.cells[0].source="""# Part A — IT Helpdesk & Incident Resolution
**Enterprise Variant 5 | RHEL 9 administration**

This part prepares the document collection and records how the model answers helpdesk questions before domain fine-tuning. The five Red Hat manuals contain 942 pages. After cleaning, the collection contains 929 pages and 233,642 words.

The baseline uses Qwen/Qwen2.5-1.5B-Instruct in bfloat16 on an Apple GPU (MPS). Each question is sent without a system message or reference text. Generation uses greedy decoding, seed 42 and a limit of 150 new tokens. The saved answers provide the starting point for the comparison in Part B.

For Part C, run all performance comparisons on the same supported CUDA GPU. The MPS timings below describe this run and should not be combined with CUDA results for cost calculations.

**Tools used:** AI assistance supported code preparation and drafting the analysis. Results come from the saved execution. Before submission, the team should review the explanations and make sure they reflect its understanding.
"""
nb.cells[11].source='## Baseline observations\n\n'+review+'\n\n## Deliverables\nThe executed notebook, exported HTML, corpus, source PDFs, tokenizer and audit reports are included in `Part_A_Submission.zip`. The separate verification report checks the required evidence.'
nbformat.validate(nb)
nbformat.write(nb,path)
html,_=HTMLExporter().from_notebook_node(nb)
path.with_suffix('.html').write_text(html)
(ROOT/'START_HERE.txt').write_text('''PART A — EXECUTED DELIVERABLES

Open Part_A_IT_Helpdesk_Executed.html to review all saved outputs.
Editable notebook: Part_A_IT_Helpdesk_Executed.ipynb
Submission bundle: Part_A_Submission.zip
Verification: reports/part_a_verification.json
Team continuation checklist: TEAM_HANDOFF.txt

Part A includes five PDFs (942 pages), five cleaned text files (929 retained pages),
step-by-step cleaning statistics, architecture, three genuine bfloat16 baseline
responses, and AI-assisted observations with source references.

The baseline ran locally on the Apple GPU (MPS) in bfloat16. MPS timings must not be mixed with
CUDA GPU timings for Part C. Use the same model/tokenizer and three prompts in Part B.
Review the work and revise observations to reflect your own understanding before
submission, as required by instructions.txt. Parts B and C are not completed here.

REPRODUCING LOCALLY
1. Install requirements.txt in a Python virtual environment.
2. Run scripts/download_model.py (downloads the public fixed model revision).
3. Run scripts/execute_part_a.py (requires a local Jupyter kernel connection).
4. Review newly generated results before running scripts/finalize_part_a.py.
   The finalizer uses reports/baseline_review.txt; update it if outputs change.

Part_A_IT_Helpdesk.ipynb is the preparation/Colab notebook.
Part_A_Starter.zip is the older starter bundle; use Part_A_Submission.zip for
this executed Part A. Do not rebuild over the executed notebook.
''')
subprocess.run([sys.executable,str(ROOT/'scripts/verify_part_a.py')],check=True)
with zipfile.ZipFile(ROOT/'Part_A_Submission.zip','w',zipfile.ZIP_DEFLATED) as z:
    for directory in ['domain_corpus','raw_pdfs','reports','tokenizer','scripts','docs']:
        for file in sorted((ROOT/directory).rglob('*')):
            if file.is_file() and '__pycache__' not in file.parts and file.suffix!='.log':
                z.write(file,file.relative_to(ROOT))
    for name in ['Part_A_IT_Helpdesk_Executed.ipynb','Part_A_IT_Helpdesk_Executed.html','Part_A_IT_Helpdesk.ipynb','START_HERE.txt','TEAM_HANDOFF.txt','README.md','CONTRIBUTING.md','CONTRIBUTIONS.md','.gitignore','instructions.txt','requirements.txt']:
        z.write(ROOT/name,name)
with zipfile.ZipFile(ROOT/'Part_A_Submission.zip') as z:
    assert z.testzip() is None
print('Verified and packaged Part_A_Submission.zip')
