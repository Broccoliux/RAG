import json
import time
from datetime import datetime
from rag import load_docs, chunk_docs, embed, ask

E2E = [
    ("What time does the cafe open?", "7:30"),
    ("How fast is the Kestrel X2?", "142"),
    ("How long can I borrow a book?", "21"),
    ("Who is the head barista?", "tomas"),
    ("What is the late fee?", "10 cents"),
    ("how long the dorne fly", "6 minutes"),
    ("what is the drone flight time", "6 minutes"),
    ("How much does the drone cost?", "289"),
    ("Can teenagers learn programming there?", "coding club"),
    ("Where do the coffee beans come from?", "tavari"),
    ("What's the capital of France?", None),
    ("what color is bugati", None),
    ("What's the best coffee in Paris?", None),
    ("How much does a Tesla cost?", None),
    ("what is KFC mrans", None),
    ("What is the Amber Latte made of?", "oat milk"),
    ("How many books does the library have?", "48,000"),
    ("What chip does the drone use?", "stm32h7"),
    ("Is the cafe open on Sunday?", "closed"),
    ("When does the coding club meet?", "thursday"),
    ("What's the weather in Lahore today?", None),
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
    