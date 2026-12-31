# rag notes


i am broccoli, and i am building a RAG from sctrach, i only know the theory of it so i am also learing daily

## status
rag works. eval.py gets 19/21. every question and eval run is logged.

## next
1. end to end eval
2. fix tiny leftover chunk
3. loosen prompt
4. made the eval_e2e.py to test the whole pipeline at once, it takes a min but runs the whole pipeline, also it is gonna recorded too for charts later. e2e means end to end
5. added the tempreture to check the randomness of model
6. now that all the question in eval_e2e are pass we go harder.

7. i made the prompt with examples and all 15 tests passsed, which is good but this does no mean system is good, cuz it only trained for that 15 question, we need to keep testing and improving
8. added the more cases that were unseen and all passed that means i can trust it more.

9. so now the this is done, it works very well at this leavel now time to go big, now i gonna as the hard pdfs with very big content and then i will test.

10. i am planing to use the reserch pdfs, cuzz that are hard and have higher dificulty

11. i have donloaded 5 diff research papers, here below is what the will check\

12. checking the RAG with these long pdfs, by evals..

**What each one will test in your pipeline**

Chess: equations, algorithm blocks, tables and chess move lists. These will give you messy chunks.
Climate: large tables of numbers. Without a text layer that keeps table rows intact, you'll get number soup.
Neuroscience: two-column layout, so text can come out interleaved.
RAG survey: a good source of questions about the things you'll improve next, such as reranking and hybrid search.
Behavioral economics: scanned, with no text layer. pypdf will return empty text for all 35 pages. That's your first real failure, and it's useful.
All five end with long reference lists, which can be around 20-40% of a paper. Those chunks will compete with real content in retrieval.


## learned
- print the chunks first when something is wrong
- score is closeness, not probability. cutoff can't catch off-topic questions
- the llm says "i don't know", not the score
- numpy numbers break json, wrap in float() / int()
- e2e means END TO END (LOL)
- about the LLM models tempreture
- better prompting
- overlooping chunks