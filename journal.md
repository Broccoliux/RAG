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


## learned
- print the chunks first when something is wrong
- score is closeness, not probability. cutoff can't catch off-topic questions
- the llm says "i don't know", not the score
- numpy numbers break json, wrap in float() / int()
- e2e means END TO END (LOL)
- about the LLM models tempreture
- better prompting