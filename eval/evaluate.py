"""Measure retrieval hit rate (free, local) and answer accuracy (uses the Groq API).

  python eval/evaluate.py --retrieval-only     # compare chunking / k, no API calls
  python eval/evaluate.py                      # full run; rerun to resume after a rate limit
"""
import argparse, csv, hashlib, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rag

ap = argparse.ArgumentParser()
ap.add_argument("--chunk-size", type=int, default=1000)
ap.add_argument("--overlap", type=int, default=150)
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--retrieval-only", action="store_true")
ap.add_argument("--sleep", type=float, default=7, help="seconds between API calls")
a = ap.parse_args()


def norm(s):
    return re.sub(r"\s+", " ", s.lower().replace(",", "").replace("\u2019", "'"))


def contains(text, expected):
    # whole-token match, so "14" does not match "2014"
    return re.search(rf"(?<![\w.]){re.escape(norm(expected))}(?!\w|\.\d)", norm(text)) is not None


rows = list(csv.DictReader(open(ROOT / "eval/questions.csv")))
index = rag.build_index(rag.load_folder(), a.chunk_size, a.overlap)

answerable = [r for r in rows if r["source"]]
hits = sum(any(d.metadata["source"] == r["source"] and contains(d.page_content, r["expected"])
               for d in rag.retrieve(index, r["question"], a.k)) for r in answerable)
if answerable:
    print(f"Retrieval hit@{a.k}: {hits}/{len(answerable)} = {hits/len(answerable):.1%}")
if a.retrieval_only:
    sys.exit()

# cache key covers config, questions and documents, so stale results are never reused
h = hashlib.sha256((ROOT / "eval/questions.csv").read_bytes())
for p in sorted(rag.DATA_DIR.rglob("*")):
    if p.is_file():
        h.update(p.read_bytes())
out = ROOT / f"eval/results_c{a.chunk_size}_o{a.overlap}_k{a.k}_{h.hexdigest()[:8]}.jsonl"
done = {}
if out.exists():
    done = {x["question"]: x for x in map(json.loads, out.read_text().splitlines())}

for n, r in enumerate(rows, 1):
    if r["question"] in done:
        continue
    try:
        text, _ = rag.answer(index, r["question"], a.k)
    except Exception as e:
        sys.exit(f"Stopped at {len(done)}/{len(rows)}: {e}\nProgress is saved. Rerun the same command to resume.")
    rec = {"question": r["question"], "expected": r["expected"], "answer": text,
           "correct": contains(text, r["expected"])}
    with out.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    done[r["question"]] = rec
    print(f"[{n}/{len(rows)}] {'PASS' if rec['correct'] else 'FAIL'}  {r['question']}")
    time.sleep(a.sleep)

ok = sum(x["correct"] for x in done.values())
print(f"\nAnswer accuracy: {ok}/{len(done)} = {ok/len(done):.1%}   (review answers in {out.name})")
