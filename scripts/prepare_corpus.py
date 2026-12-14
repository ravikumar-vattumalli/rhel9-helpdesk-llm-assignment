"""Reproducible Part A corpus acquisition, cleaning and audit."""
from pathlib import Path
import argparse, csv, hashlib, json, re, unicodedata, urllib.request, urllib.error, subprocess
from datetime import datetime, timezone
from collections import Counter
from pypdf import PdfReader
from langdetect import detect_langs, DetectorFactory

ROOT = Path(__file__).resolve().parents[1]
DetectorFactory.seed = 42
MIN_WORDS = 1000
PAGE_SIMILARITY = 0.90
SOURCES = [
 ('system_settings', 'Configuring basic system settings', 'configuring_basic_system_settings', 'Red_Hat_Enterprise_Linux-9-Configuring_basic_system_settings-en-US.pdf'),
 ('networking', 'Configuring and managing networking', 'configuring_and_managing_networking', 'configuring-and-managing-networking.pdf'),
 ('storage', 'Managing storage devices', 'managing_storage_devices', 'Red_Hat_Enterprise_Linux-9-Managing_storage_devices-en-US.pdf'),
 ('software', 'Managing software with the DNF tool', 'managing_software_with_the_dnf_tool', 'Red_Hat_Enterprise_Linux-9-Managing_software_with_the_DNF_tool-en-US.pdf'),
 ('logical_volumes', 'Configuring and managing logical volumes', 'configuring_and_managing_logical_volumes', 'Red_Hat_Enterprise_Linux-9-Configuring_and_managing_logical_volumes-en-US.pdf'),
]

def words(s): return re.findall(r'\b\w+\b', s)
def norm(s): return ' '.join(words(s.lower()))
def shingles(s):
    w = norm(s).split()
    return set(tuple(w[i:i+5]) for i in range(max(0, len(w)-4)))
def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
def snapshot(stage, docs):
    return dict(stage=stage, documents=len(docs), text_files=len(docs), pages=sum(len(d['pages']) for d in docs), words=sum(len(words(p['text'])) for d in docs for p in d['pages']))

def run(download=True):
    for name in ['raw_pdfs','domain_corpus','reports']:
        (ROOT/name).mkdir(exist_ok=True)
    manifest, docs, events = [], [], []
    for key, title, slug, filename in SOURCES:
        url = f'https://docs.redhat.com/en/documentation/red_hat_enterprise_linux/9/pdf/{slug}/{filename}'
        path = ROOT/'raw_pdfs'/f'{key}.pdf'
        if not path.exists():
            if not download: raise FileNotFoundError(path)
            print('Downloading:',title,flush=True)
            try:
                with urllib.request.urlopen(url, timeout=120) as r: data=r.read()
            except urllib.error.HTTPError:
                alternate = f'https://access.redhat.com/documentation/en-us/red_hat_enterprise_linux/9/pdf/{slug}/red_hat_enterprise_linux-9-{slug}-en-us.pdf'
                data = subprocess.check_output(['curl', '-sS', '-L', '--fail', '--max-time', '120', alternate])
            if not data.startswith(b'%PDF'): raise ValueError(f'Not a PDF: {url}')
            path.write_bytes(data)
        reader=PdfReader(path)
        pages=[dict(page=i+1,text=page.extract_text() or '') for i,page in enumerate(reader.pages)]
        manifest.append(dict(document=key,title=title,url=url,pages=len(pages),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),checked_utc=datetime.now(timezone.utc).isoformat()))
        docs.append(dict(document=key,pages=pages))
    write_csv(ROOT/'reports/source_manifest.csv',manifest)
    assert len(docs)>=5 and sum(m['pages'] for m in manifest)>=300, 'Need 5 PDFs and 300 source pages'
    stats=[snapshot('extracted',docs)]
    # Remove recurring margin text only, preserving interior technical content and code.
    for d in docs:
        counts=Counter()
        for p in d['pages']:
            lines=[x.strip() for x in p['text'].splitlines() if x.strip()]
            counts.update(set(lines[:2]+lines[-2:]))
        repeated={s for s,n in counts.items() if n>=max(5,len(d['pages'])*0.3)}
        for p in d['pages']:
            lines=unicodedata.normalize('NFKC',p['text']).splitlines()
            nonempty=[i for i,x in enumerate(lines) if x.strip()]
            margins=set(nonempty[:2]+nonempty[-2:])
            p['text']='\n'.join(x.rstrip() for i,x in enumerate(lines) if not (i in margins and (x.strip() in repeated or re.fullmatch(r'\d+',x.strip())))).strip()
        d['pages']=[p for p in d['pages'] if p['text']]
    stats.append(snapshot('margin_cleanup',docs))
    kept=[]
    for d in docs:
        n=sum(len(words(p['text'])) for p in d['pages'])
        if n>=MIN_WORDS: kept.append(d)
        else: events.append(dict(stage='length_filter',document=d['document'],page='',reason=f'{n} words < {MIN_WORDS}'))
    docs=kept; stats.append(snapshot('length_filter',docs))
    kept=[]; languages=[]
    for d in docs:
        # Spread samples across the document to avoid classifying only its title page.
        sample='\n'.join(p['text'][:1200] for p in d['pages'][::max(1,len(d['pages'])//20)])
        scores=detect_langs(sample)
        english=next((x.prob for x in scores if x.lang=='en'),0)
        languages.append(dict(document=d['document'],english_probability=english,decision='keep' if english>=0.9 else 'reject'))
        if english>=0.9: kept.append(d)
        else: events.append(dict(stage='language_filter',document=d['document'],page='',reason=str(scores)))
    docs=kept; stats.append(snapshot('language_filter',docs))
    seen_hash={}; seen_pages=[]; kept=[]
    for d in docs:
        unique=[]
        for p in d['pages']:
            key=hashlib.sha256(norm(p['text']).encode()).hexdigest()
            match=seen_hash.get(key); sh=shingles(p['text'])
            if match is None and len(sh)>=50:
                for old, origin in seen_pages:
                    if min(len(sh),len(old))/max(len(sh),len(old)) < PAGE_SIMILARITY: continue
                    if len(sh & old)/len(sh | old)>=PAGE_SIMILARITY:
                        match=origin; break
            if match is not None:
                events.append(dict(stage='deduplication',document=d['document'],page=p['page'],reason=f'duplicate of {match}'))
            else:
                origin=f"{d['document']} page {p['page']}"
                seen_hash[key]=origin
                if len(sh)>=50: seen_pages.append((sh,origin))
                unique.append(p)
        if unique: kept.append(dict(document=d['document'],pages=unique))
    docs=kept; stats.append(snapshot('deduplication',docs))
    docs=[d for d in docs if sum(len(words(p['text'])) for p in d['pages'])>=MIN_WORDS]
    stats.append(snapshot('final_length_check',docs))
    # Only replace files owned by this pipeline.
    for key,*_ in SOURCES:
        (ROOT/'domain_corpus'/f'{key}.txt').unlink(missing_ok=True)
    page_records=[]
    for d in docs:
        (ROOT/'domain_corpus'/f"{d['document']}.txt").write_text('\n\n'.join(f"[Source: {d['document']}; PDF page {p['page']}]\n{p['text']}" for p in d['pages']),encoding='utf-8')
        page_records.extend(dict(document=d['document'],**p) for p in d['pages'])
    with (ROOT/'reports/clean_pages.jsonl').open('w',encoding='utf-8') as f:
        for p in page_records: f.write(json.dumps(p,ensure_ascii=False)+'\n')
    write_csv(ROOT/'reports/corpus_statistics.csv',stats)
    write_csv(ROOT/'reports/language_checks.csv',languages)
    (ROOT/'reports/cleaning_events.json').write_text(json.dumps(events,indent=2),encoding='utf-8')
    reductions=[dict(step=b['stage'],words_removed=a['words']-b['words'],pages_removed=a['pages']-b['pages']) for a,b in zip(stats,stats[1:])]
    largest=max(reductions,key=lambda x:x['words_removed'])
    summary=dict(status='corpus_complete',minimum_document_words=MIN_WORDS,near_duplicate_page_jaccard=PAGE_SIMILARITY,statistics=stats,reductions=reductions,largest_word_reduction=largest,limitations=['Near-duplicate detection operates at page level; differently paginated repeated sections may remain.','PDF table and code extraction requires manual spot-checking.'])
    (ROOT/'reports/corpus_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    assert len(docs)>=5, 'Fewer than 5 useful PDFs remain; collect replacements'
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--offline',action='store_true')
    run(not parser.parse_args().offline)
