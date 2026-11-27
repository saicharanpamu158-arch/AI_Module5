
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from langchain_ollama import ChatOllama


# STEP 1: Initialize Ollama

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# STEP 2: Define State

class ExerciseState(TypedDict):
    topic: str
    questions: str
    answer: str


# STEP 3: Node 1 - Generate Questions

def generate_questions(state: ExerciseState):

    response = llm.invoke(
        f"Generate exactly 3 questions about {state['topic']}. "
        "Number them 1, 2 and 3."
    )

    return {"questions": response.content}


# STEP 4: Node 2 - Answer One Question

def answer_question(state: ExerciseState):

    response = llm.invoke(
        f"From the following questions, answer question number 1:\n"
        f"{state['questions']}"
    )

    return {"answer": response.content}


# STEP 5: Create Graph

graph = StateGraph(ExerciseState)


# STEP 6: Add Nodes

graph.add_node("generate_questions", generate_questions)
graph.add_node("answer_question", answer_question)


# STEP 7: Add Edges

graph.add_edge(START, "generate_questions")
graph.add_edge("generate_questions", "answer_question")
graph.add_edge("answer_question", END)


# STEP 8: Compile Graph

app = graph.compile()


# STEP 9: Execute Graph

result = app.invoke({
    "topic": "Python",
    "questions": "",
    "answer": ""
})


# STEP 10: Display Result

print("\nGenerated Questions:")
print(result["questions"])

print("\nAnswer:")
print(result["answer"])
