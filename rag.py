from pathlib import Path

def load_docs(folder="docs"):
    docs = []
    for path in Path(folder).glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        docs.append({"filename": path.name, "text": text})
    return docs

if __name__ == "__main__":
    docs = load_docs()
    print(f"Loaded {len(docs)} docs")
    for d in docs:
        print(d["filename"], len(d["text"]))




            