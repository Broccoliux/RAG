import json
import time
from datetime import datetime
from rag import load_docs, chunk_docs, embed, ask

E2E = [
    ("What Elo did AlphaGateau reach after 500 iterations?", "2105"),
    ("How many parameters does the 5-layer AlphaGateau model have?", "1.0m"),
    ("What does GATEAU stand for?", "edge features"),
    ("Which country showed a positive link between renewable energy and CO2?", "canada"),
    ("How many countries does the climate study cover?", "138"),
    ("What was China's average CO2 emission in 2012-2021?", "10290"),
    ("By what percentage did Cambodia's CO2 emissions increase?", "515"),
    ("What frequency do sleep spindles oscillate at?", "15 hz"),
    ("What happens to norepinephrine levels during REM sleep?", "low"),
    ("What is the synaptic homeostasis hypothesis?", "downscal"),
    ("What are the three modules of a RAG system?", "query encoder"),
    ("What did BadRAG show about poisoning a corpus?", "0.04"),
    ("Which benchmark has about 18,000 annotated hallucination examples?", "ragtruth"),
    ("Who wrote NBER Working Paper 4777?", "thaler"),
    ("What is the capital of France?", None),
    ("How do I bake sourdough bread?", None),
    ("Who won the 2022 World Cup?", None),
]

def says_unknown(answer):
    return "don't know" in answer.lower().replace("’", "'")

def run():
    docs = load_docs()
    chunks = chunk_docs(docs)
    vectors = embed([c["text"] for c in chunks])

    note = input("What changed in this run? ")
    passed = 0
    failed = []
    times = []

    for question, keyword in E2E:
        start = time.time()
        answer, sources, results = ask(question, chunks, vectors)
        elapsed = time.time() - start
        times.append(elapsed)

        unknown = says_unknown(answer)
        if keyword is None:
            ok = unknown
        else:
            ok = (keyword in answer.lower()) and not unknown

        passed += int(ok)
        print(f"{'PASS' if ok else 'FAIL'} | {elapsed:.1f}s | {question}")
        if not ok:
            failed.append({"question": question, "answer": answer})
            print(f"      answer: {answer[:150]}")

    avg = sum(times) / len(times)
    print(f"\nEnd to end: {passed}/{len(E2E)} | avg {avg:.1f}s per question")

    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "model": "qwen2.5:7b",
        "passed": passed,
        "total": len(E2E),
        "avg_seconds": round(avg, 2),
        "failed": failed,
    }
    with open("eval_e2e_runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    run()
    