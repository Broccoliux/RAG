# RAG From Scratch: Roadmap

Goal: a bare-minimum local RAG in plain Python. No frameworks, no vector DB yet.

## Hardware notes (RTX 3060, 6GB VRAM, 16GB RAM)

- Use `llama3.2:3b` (or `qwen2.5:3b`) via Ollama.
- Avoid 7-8B models for now (borderline on 6GB VRAM, slow).
- Embeddings run on CPU, so they don't compete with the LLM for VRAM.

## Folder layout

```
rag/
  docs/        # 2-3 .txt files you know well
  rag.py       # everything in one file for now
  venv/
```

## Milestones

Do them in order. Don't move on until the check passes.

### M0: Setup
- Install Ollama (ollama.com), then `ollama pull llama3.2:3b`.
- Create a venv. Install `sentence-transformers`, `numpy`, `ollama` (and `pypdf` later).
- Check: chat with the model in the terminal, then call it once from Python.

### M1: Load documents
- Read every `.txt` file in `docs/`. Return text plus filename (needed for citations later).
- Check: print doc count and character count per doc.

### M2: Chunking
- Split text into fixed-size pieces with overlap. Start with plain character-based chunking.
- Check: print 3 chunks and look at where they cut. Ugly cuts = your first upgrade target.

### M3: Embeddings
- Load `all-MiniLM-L6-v2`, embed all chunks, store as a NumPy array.
- Check: shape is `(num_chunks, 384)`.

### M4: Retrieval (most important step)
- Embed the question, compute cosine similarity against all chunk vectors, return top-k chunks with scores.
- Write cosine similarity yourself (a few lines of NumPy).
- Check: ask 5 questions you know the answers to. Print chunks and scores. Do NOT touch the LLM yet.

### M5: Generation
- Build a prompt: instruction ("answer only from the context, otherwise say you don't know") + retrieved chunks + question.
- Send to Ollama, print the answer.
- Check: one question the docs answer, one they don't. The second should get "I don't know".

### M6: Make it usable
- Wrap in an ask/answer loop.
- Cache embeddings to disk (`np.save`) so you don't re-embed every run.
- Print the source filename under each answer.

## Later upgrades (only after M6 works)

1. Better chunking (sentence/paragraph boundaries)
2. PDF loading (`pypdf`)
3. Vector DB (Chroma or FAISS)
4. Evaluation: a small set of questions with known answers, check if the right chunk is retrieved
5. Reranking, hybrid search (keyword + vector), metadata filters
6. Simple API/UI with citations

## Resources

These contain full code. Only open them when stuck.

- Build Your First RAG System From Scratch (DEV): https://dev.to/navas_herbert/build-your-first-rag-system-from-scratch-no-frameworks-just-python-28be
- Code a simple RAG from scratch (Hugging Face blog): https://huggingface.co/blog/ngxson/make-your-own-rag
- I Built RAG From Scratch in Python (DEV, build log): https://dev.to/avinash_zala_1c6f5e7c4af9/i-built-rag-from-scratch-in-python-to-understand-it-heres-what-i-learned-33kf
- Fully Local RAG with Ollama and ChromaDB (DEV): https://dev.to/devkshitij7/building-a-fully-local-rag-pipeline-from-scratch-with-python-ollama-and-chromadb-4l4d
- Docs: Sentence Transformers (sbert.net), ollama-python README on GitHub, NumPy docs (`linalg.norm`, `dot`)

## Rules for myself

- Print retrieved chunks while debugging. Most RAG failures are retrieval failures.
- Test each function before moving to the next.
- When stuck: paste code + exact error/wrong output, ask for hints, not full solutions.
