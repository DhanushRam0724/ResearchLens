"""Export only paper identifiers from the original trusted vector metadata."""
from pathlib import Path
import json
import re
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from retriever import load_metadata

def main():
    ids = {str(row["paper_id"]) for row in load_metadata()}
    valid = sorted(pid for pid in ids if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?",pid))
    path = root / "corpus_manifest.json"
    path.write_text(json.dumps({"arxiv_ids":valid,"unrecognized_count":len(ids)-len(valid)},indent=2)+"\n",encoding="utf-8")
    print(f"Wrote {len(valid)} paper IDs to {path}. Review version completeness before publishing; {len(ids)-len(valid)} unrecognized IDs excluded.")

if __name__ == "__main__":
    main()
