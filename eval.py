from rag import load_docs, chunk_docs, embed, retrieve
import json
from datetime import datetime

CUTOFF = 0.25

TESTS = [
    ("What time does the cafe open?", "zorvia_cafe.txt"),
    ("How fast is the Kestrel X2?", "kestrel_drone.txt"),
    ("How long can I borrow a book?", "marlow_library.txt"),
    ("Who is the head barista?", "zorvia_cafe.txt"),
    ("What is the late fee?", "marlow_library.txt"),
    ("how long the dorne fly", "kestrel_drone.txt"),
    ("hoq fast is drone", "kestrel_drone.txt"),
    ("what is boot fee", "marlow_library.txt"),
    ("cafe", "zorvia_cafe.txt"),
    ("what is the drone flight time", "kestrel_drone.txt"),
    ("What's the capital of France?", None),
    ("what color is bugati", None),
    ("what is KFC mrans", None),
    ("Who founded the cafe and when did it open?", "zorvia_cafe.txt"),
    ("Can teenagers learn programming there?", "marlow_library.txt"),
    ("Where do the coffee beans come from?", "zorvia_cafe.txt"),
    ("What camera does the drone have?", "kestrel_drone.txt"),
    ("How much does the drone cost?", "kestrel_drone.txt"),
    ("when was the building constructed", "marlow_library.txt"),
    ("What's the best coffee in Paris?", None),
    ("How much does a Tesla cost?", None),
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