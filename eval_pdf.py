from rag import load_docs, chunk_docs, embed, retrieve
import json
from datetime import datetime

CUTOFF = 0.25

TESTS = [
    ("What Elo did AlphaGateau reach after 500 iterations?", "chess 2410.23753v1.pdf"),
    ("How many parameters does the 5-layer AlphaGateau model have?", "chess 2410.23753v1.pdf"),
    ("What does GATEAU stand for?", "chess 2410.23753v1.pdf"),
    ("Which country showed a positive link between renewable energy and CO2?", "climate0299807.pdf"),
    ("How many countries does the climate study cover?", "climate0299807.pdf"),
    ("What was China's average CO2 emission in 2012-2021?", "climate0299807.pdf"),
    ("What frequency do sleep spindles oscillate at?", "Neuroscience & Psychology58-10-425.pdf"),
    ("What happens to norepinephrine levels during REM sleep?", "Neuroscience & Psychology58-10-425.pdf"),
    ("What is the synaptic homeostasis hypothesis?", "Neuroscience & Psychology58-10-425.pdf"),
    ("What are the three modules of a RAG system?", "RAG2506.00054v1.pdf"),
    ("What did BadRAG show about poisoning a corpus?", "RAG2506.00054v1.pdf"),
    ("Which benchmark has about 18,000 annotated hallucination examples?", "RAG2506.00054v1.pdf"),
    ("Who wrote NBER Working Paper 4777?", "Behavioral Economics.pdf"),
    ("What is the capital of France?", None),
    ("How do I bake sourdough bread?", None),
    ("Who won the 2022 World Cup?", None),
]

def run():
    docs = load_docs()
    chunks = chunk_docs(docs)
    vectors = embed([c["text"] for c in chunks])
    note = input("What changed in this run? ")

    failed = []
    passed = 0

    for question, expected in TESTS:
        results = retrieve(question, chunks, vectors, k=3)
        top_score = results[0][1]
        sources = [c["source"] for c, score in results]

        if expected is None:
            ok = top_score < CUTOFF
        else:
            ok = expected in sources

        passed += int(ok)
        
        if not ok:
            failed.append(question)
        if not ok:
            for c, score in results:
                print(f"      {score:.3f} | {c['source']} p{c['page']} | {c['text'][:80]!r}")

        status = "PASS" if ok else "FAIL"
        print(f"{status} | top {top_score:.3f} | {question}")

    print(f"\nRetrieval: {passed}/{len(TESTS)}")

    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "settings": {
            "chunk_size": 200,
            "overlap": 40,
            "k": 3,
            "cutoff": CUTOFF
        },
        "passed": passed,
        "total": len(TESTS),
        "failed": failed,
    }

    with open("eval_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

if __name__ == "__main__":
    run()