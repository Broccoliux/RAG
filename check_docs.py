from rag import load_docs

docs = load_docs()
stats = {}
for d in docs:
    s = stats.setdefault(d["filename"], {"pages": 0, "chars": 0, "empty_pages": 0})
    s["pages"] += 1
    s["chars"] += len(d["text"])
    s["empty_pages"] += len(d["text"].strip()) < 50

for name, s in stats.items():
    print(name, s)