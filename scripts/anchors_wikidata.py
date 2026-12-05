"""Fetch book -> film adaptation pairs from Wikidata.

Film (instance of film or subclass) with "based on" (P144) a written work
(instance of literary work or subclass). Keeps titles, years and author names for matching.
Output: data/anchors/wikidata_adaptations.csv
Run from the repo root: python scripts/anchors_wikidata.py
"""
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "anchors"
QUERY = """
SELECT ?film ?filmLabel ?filmYear ?work ?workLabel ?workYear ?authorLabel WHERE {
  ?film wdt:P31/wdt:P279* wd:Q11424 ;
        wdt:P144 ?work .
  ?work wdt:P31/wdt:P279* wd:Q7725634 .
  OPTIONAL { ?film wdt:P577 ?fd . BIND(YEAR(?fd) AS ?filmYear) }
  OPTIONAL { ?work wdt:P577 ?wd . BIND(YEAR(?wd) AS ?workYear) }
  OPTIONAL { ?work wdt:P50 ?author . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""


def main():
    url = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": QUERY, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": "taste-transfer/0.1 (research)"})
    with urllib.request.urlopen(req, timeout=300) as r:
        rows = json.load(r)["results"]["bindings"]
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["film", "filmLabel", "filmYear", "work", "workLabel", "workYear", "authorLabel"]
    with open(OUT / "wikidata_adaptations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for b in rows:
            w.writerow([b.get(c, {}).get("value", "") for c in cols])
    films = {b["film"]["value"] for b in rows}
    works = {b["work"]["value"] for b in rows}
    print(f"{len(rows):,} rows, {len(films):,} films, {len(works):,} works")


if __name__ == "__main__":
    main()
