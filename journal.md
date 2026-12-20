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

## learned
- print the chunks first when something is wrong
- score is closeness, not probability. cutoff can't catch off-topic questions
- the llm says "i don't know", not the score
- numpy numbers break json, wrap in float() / int()
- e2e means END TO END (LOL)
- about the LLM models tempreture