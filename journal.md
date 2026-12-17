# RAG Journal

Newest entries at the bottom. Add to this file after every change or test round.

## Setup (2026-12-17)

- LLM: `qwen2.5:7b` via Ollama (RTX 3060 6GB, 16GB RAM)
- Embeddings: `all-MiniLM-L6-v2` (sentence-transformers, 384 dims)
- Similarity: cosine, written by hand with NumPy
- Docs: 3 fictional files in `docs/` (zorvia_cafe, kestrel_drone, marlow_library)
- Settings: chunk size 200, overlap 40, k=3, source cutoff 0.25

## Milestones

- [x] M0: Ollama working from Python
- [x] M1: `load_docs()`
- [x] M2: `chunk()` / `chunk_docs()`
- [x] M3: `embed()` (shape was (12, 384))
- [x] M4: `retrieve()`
- [x] M5: `ask()`
- [~] M6: ask loop done, sources fix done, query logging in progress
- [ ] Fix tiny leftover chunk in `chunk()`
- [ ] Cache embeddings with `np.save`
- [ ] Evaluation script (question set + hit rate)

## Bugs found and fixes

| # | Symptom | Cause | Fix |
|---|---------|-------|-----|
| 1 | Cafe text labelled as `marlow_library.txt` | Cafe text was pasted into the library file by mistake (both loaded as 573 chars) | Replaced the library file content |
| 2 | `ModuleNotFoundError: ollama` | Ollama app installed, Python package was not | `python -m pip install ollama` |
| 3 | `model 'llama3.2:3b' not found` | `ask()` still had the old model name | Changed to `qwen2.5:7b` |
| 4 | `TypeError: expected str, found set` in sources | Extra brackets around the set | `sorted({...})` with no outer brackets |
| 5 | Sources shown on "I don't know" | Model used a curly apostrophe, check used a straight one | Normalize `'` before checking |
| 6 | Right chunk had no source for "dorne" typo | Score 0.282 was below the 0.3 cutoff | Lowered cutoff to 0.25 |

## Test results

Retrieval (top score for the right chunk):

| Question | Right chunk rank | Top score |
|----------|------------------|-----------|
| What time does the cafe open? | #1 | 0.465 |
| How fast is the Kestrel X2? | #1 | 0.725 |
| How long can I borrow a book? | #1 | 0.514 |
| Who is the head barista? | #1 | 0.459 |
| What is the late fee? | #1 | 0.325 |
| What's the capital of France? | none (off-topic) | 0.209 |
| what color is bugati | none (off-topic) | 0.113 |
| what is KFC mrans | none (off-topic) | 0.190 |

Generation:

- 4 of 5 clean questions answered correctly with the right source.
- "I don't know" worked for France, Bugatti, KFC, and gender-orientation questions.
- "what is boot fee" got a guess ("late fee") with no source (top score 0.191). Qwen guessed, retrieval was weak.
- "cafe" (single keyword) gave "I don't know" even though retrieval was good (top 0.411). Full question "tell me about the cafe" worked.
- "what is the drone flight time" gave "I don't know" even though the right chunk was #2 (0.415). Docs say "aggressive flight". Generation failure, not retrieval.

## Observations

- Real answers score about 0.28-0.73, off-topic scores about 0.08-0.21. The 0.25 cutoff sits in the gap, but it is a guess from few examples.
- Typos and messy grammar do not hurt retrieval much. Embeddings match meaning.
- Most failures so far were generation (prompt strictness) or bad data, not retrieval.
- `chunk()` creates tiny leftover fragments (e.g. ` 289 dollars.`) that score high on money questions.

## Open issues

1. Prompt is too strict for near-match wording ("flight time" vs "aggressive flight").
2. Tiny leftover chunk at the end of each doc.
3. Cutoff 0.25 is untested on a larger question set.
4. Single-keyword questions get "I don't know".

## Next

1. Query logging to `queries.jsonl` (every question, retrieved chunks, answer, settings).
2. Evaluation script with about 12-15 test questions.
3. Fix leftover chunk, then compare hit rate before and after.

## Log

- 2026-12-17: Built M0-M5, ask loop, sources fix. Started the journal and query log.
