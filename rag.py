from pathlib import Path

def load_docs(folder="docs"):
    docs = []
    for path in Path(folder).glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        docs.append({"filename": path.name, "text": text})
    return docs



def chunk(text, size=200, overlap=40):
# cuts one string on pieces.
    chunk = []
    start = 0
    while start < len(text): # keep going until the text is ended
         chunk.append(text[start:start + size])  # gets 200 character from start
         start += size - overlap # only move with 160 characters to keep 40 character overlap
    return chunk

def chunk_docs(docs):
    all_chunks = []
    for d in docs:
        for piece in chunk(d["text"]):
            all_chunks.append({"source": d["filename"], "text": piece})

    return all_chunks

if __name__ == "__main__":
    docs = load_docs()
    chunks = chunk_docs(docs)
    print(f"total chunks: {len(chunks)}")

    for c in chunks[:3]:
        print("---")
        print(c["source"])
        print(c["text"])