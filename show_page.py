import sys
from rag import load_docs

name = sys.argv[1]
page = int(sys.argv[2])
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 1500

for d in load_docs():
    if name.lower() in d["filename"].lower() and d["page"] == page:
        print(f"=== {d['filename']} | page {page} | {len(d['text'])} chars ===")
        print(d["text"][:limit])
        break
else:
    print("No match for", name, page)