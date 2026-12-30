from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np
import json
from datetime import datetime
import ollama
from pypdf import PdfReader
model = SentenceTransformer("all-MiniLM-L6-v2")

# funciton to reaf all text files from a folder and return a list of dictionaries with filename and text

def load_docs(folder="docs"):
    docs = []
    for path in sorted(Path(folder).glob("*")):
        suffix = path.suffix.lower()
        if suffix == ".txt":

            text = path.read_text(encoding="utf-8")
            docs.append({"filename": path.name, "page": 1, "text": text})
        elif suffix == ".pdf":
            reader = PdfReader(path)
            for number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                docs.append({"filename": path.name, "page": number, "text": text})
    return docs


# function to chunk text into pieces of 200 characters with 40 character overlap
def chunk(text, size=800, overlap=150):
# cuts one string on pieces.
    chunk = []
    start = 0
    while start < len(text): # keep going until the text is ended
         chunk.append(text[start:start + size]) # gets 200 character from start
         if start + size >= len(text): # if the next chunk is bigger than the text, break
            break   
         start += size - overlap # only move with 160 characters to keep 40 character overlap
    return chunk

#function to run on every document and chunk it into pieces of 200 characters with 40 character overlap

def chunk_docs(docs, size=200, overlap=40):
    all_chunks = []
    for d in docs:
        for piece in chunk(d["text"]):
            all_chunks.append({"source": d["filename"], "page": d["page"], "text": piece})

    return all_chunks


# function to create embeddings for each chunk of text

def embed(texts):
    return model.encode(texts)


# function to retrieve the top k most similar chunks of text to a given question

def retrieve(question, chunks, vectors, k=3):
    q = model.encode([question])[0]
    sims = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    top = np.argsort(sims)[::-1][:k]
    return [(chunks[i], sims[i]) for i in top]



def ask(question, chunks, vectors, k=3):
    results = retrieve(question, chunks, vectors, k)
    context = "\n\n".join(c["text"] for c, score in results)

    prompt = (
        "Answer the question using only the context below.\n"
        "Rules:\n"
        "- If the context has a fact that answers the question, even under a condition, "
        "state the fact and the condition. Do not say \"I don't know\" in that case.\n"
        "- Only if the context has nothing relevant, reply exactly: I don't know.\n\n"
        "Example 1\n"
        "Context: The toaster toasts bread in 90 seconds on the default setting.\n"
        "Question: How long does it take to toast bread?\n"
        "Answer: About 90 seconds on the default setting.\n\n"
        "Example 2\n"
        "Context: The toaster toasts bread in 90 seconds on the default setting.\n"
        "Question: What is the weather today?\n"
        "Answer: I don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    response = ollama.chat(
        model="qwen2.5:7b",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )

    answer = response["message"]["content"]
    if "don't know" in answer.lower():
        sources = []
    else:
        sources = sorted({c["source"] for c, score in results if score > 0.25})

    return answer, sources, results


def log_query(question, answer, sources, results, path="queries.jsonl"):
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "model": "qwen2.5:7b",
        "settings": {"chunk_size": 200, "overlap": 40, "k": 3, "cutoff": 0.25},
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved": [
            {"source": c["source"], "score": round(float(score), 3), "text": c["text"]}
            for c, score in results
        ],
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")



if __name__ == "__main__":
    docs = load_docs()
    chunks = chunk_docs(docs)
    vectors = embed([c["text"] for c in chunks])
    print(f"Ready. {len(chunks)} chunks loaded. Type 'quit' to exit.\n")

    while True:
        question = input("Ask: ").strip()
        if question.lower() == "quit":
            break
        if not question:
            continue

        answer, sources, results = ask(question, chunks, vectors)
        log_query(question, answer, sources, results)

        print("\nRETRIEVED:")
        for c, score in results:
            print(f"  {score:.3f} | {c['source']}")
        print("\nANSWER:", answer)
        
        if sources:
            print("SOURCES:", ", ".join(sources))

        print()

        