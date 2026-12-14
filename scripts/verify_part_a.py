"""Check the evidence required for Part A; fail if the baseline is absent."""
from pathlib import Path
import csv, hashlib, json
import nbformat
ROOT=Path(__file__).resolve().parents[1]
def rows(name):
    with (ROOT/'reports'/name).open() as f: return list(csv.DictReader(f))
manifest=rows('source_manifest.csv')
assert len(manifest)>=5 and sum(int(r['pages']) for r in manifest)>=300
for r in manifest:
    assert hashlib.sha256((ROOT/'raw_pdfs'/(r['document']+'.pdf')).read_bytes()).hexdigest()==r['sha256']
    assert (ROOT/'domain_corpus'/(r['document']+'.txt')).is_file()
summary=json.loads((ROOT/'reports/corpus_summary.json').read_text())
assert summary['statistics'][-1]['documents']>=5
assert all(r['decision']=='keep' and float(r['english_probability'])>=.9 for r in rows('language_checks.csv'))
architecture=json.loads((ROOT/'reports/architecture.json').read_text())
assert architecture['dtype']=='torch.bfloat16'
assert all(architecture[k]>0 for k in ['total_parameters','decoder_layers','hidden_size','vocabulary_size'])
baseline=rows('baseline_outputs.csv')
prompts=json.loads((ROOT/'reports/evaluation_prompts.json').read_text())
assert len(baseline)==3 and [r['prompt'] for r in baseline]==prompts
assert all(r['response'].strip() and r['dtype']=='bfloat16' and int(r['generated_tokens'])>0 for r in baseline)
nb=nbformat.read(ROOT/'Part_A_IT_Helpdesk_Executed.ipynb',as_version=4)
nbformat.validate(nb)
for c in nb.cells:
    if c.cell_type=='code':
        assert c.execution_count is not None
        assert not any(o.output_type=='error' for o in c.outputs)
assert 'Pending model execution' not in ''.join(c.source for c in nb.cells)
assert (ROOT/'Part_A_IT_Helpdesk_Executed.html').exists()
report={'status':'part_a_evidence_verified','source_documents':len(manifest),'source_pages':sum(int(r['pages']) for r in manifest),'retained_pages':summary['statistics'][-1]['pages'],'retained_words':summary['statistics'][-1]['words'],'baseline_responses':len(baseline),'model_id':architecture['model_id'],'device':architecture['device'],'dtype':architecture['dtype'],'student_review':'Review AI-assisted observations and explain the work before submission.'}
(ROOT/'reports/part_a_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
