"""Sample evenly spread passages from each manual in domain_corpus/.

Output: part_b/data/passages.jsonl  (one passage per line)
Each passage is one PDF page of a manual (capped at MAX_WORDS words), so every
question/answer pair can be traced back to a manual and a page number.
"""
import re, json, glob, os, random, argparse

SEED = 42
PER_MANUAL = 20          # passages per manual (we will use ~12 per manual in the dataset)
MIN_WORDS, MAX_WORDS = 120, 350
MARK = re.compile(r"\[Source: ([^;\]]+); PDF page (\d+)\]")
SKIP_PHRASES = ["Legal Notice", "Table of Contents", "Making open source more inclusive",
                "Providing feedback on Red Hat documentation", "Creative Commons"]

def split_pages(text):
    parts = MARK.split(text)           # ['', manual, page, body, manual, page, body, ...]
    return [(parts[i], int(parts[i + 1]), parts[i + 2].strip()) for i in range(1, len(parts) - 2, 3)]

def cap_words(body, limit):
    lines, count, kept = body.splitlines(), 0, []
    for ln in lines:
        w = len(ln.split())
        if count + w > limit and kept:
            break
        kept.append(ln.rstrip())
        count += w
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()

def usable(body):
    words = body.split()
    if len(words) < MIN_WORDS:
        return False
    if any(p in body for p in SKIP_PHRASES):
        return False
    dots = len(re.findall(r"\.{5,}", body))        # table-of-contents style lines
    return dots < 3

def main(corpus_dir, out_path):
    rng = random.Random(SEED)
    out, summary = [], []
    for f in sorted(glob.glob(os.path.join(corpus_dir, "*.txt"))):
        manual = os.path.splitext(os.path.basename(f))[0]
        pages = [p for p in split_pages(open(f, encoding="utf-8").read()) if usable(p[2])]
        n = min(PER_MANUAL, len(pages))
        for b in range(n):                          # one random page from each of n equal bins
            lo, hi = b * len(pages) // n, (b + 1) * len(pages) // n
            m, page, body = pages[rng.randrange(lo, max(hi, lo + 1))]
            text = cap_words(body, MAX_WORDS)      # keeps line breaks so commands stay readable
            out.append({"id": f"{manual}-p{page}", "manual": manual, "page": page,
                        "words": len(text.split()), "text": text})
        summary.append((manual, len(pages), n))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for m, usable_pages, n in summary:
        print(f"{m:16s} usable pages: {usable_pages:4d}  sampled: {n}")
    print("total passages:", len(out), "->", out_path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="domain_corpus")
    ap.add_argument("--out", default="part_b/data/passages.jsonl")
    a = ap.parse_args()
    main(a.corpus, a.out)
