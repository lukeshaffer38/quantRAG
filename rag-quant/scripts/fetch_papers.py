"""Download open-access papers from arXiv into data/papers/ (run on a machine with internet access).

    python scripts/fetch_papers.py <arxiv_id> [<arxiv_id> ...]

Look up IDs yourself on arxiv.org (q-fin section) and check each paper's licence before use.
"""
import sys
import time
import urllib.request
from pathlib import Path

dest = Path(__file__).resolve().parents[1] / "data" / "papers"
for aid in sys.argv[1:]:
    out = dest / f"arxiv_{aid.replace('/', '_')}.pdf"
    req = urllib.request.Request(f"https://arxiv.org/pdf/{aid}", headers={"User-Agent": "ragqa-course-project"})
    with urllib.request.urlopen(req, timeout=60) as r:
        out.write_bytes(r.read())
    print("saved", out)
    time.sleep(3)   # be polite to arXiv
