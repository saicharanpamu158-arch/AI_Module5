
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from typing import Literal
from langchain_ollama import ChatOllama


# STEP 1: Initialize Ollama

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# STEP 2: Define State

class RouterState(TypedDict):
    query: str
    query_type: str
    response: str


# STEP 3: Define Classification Node

def classify(state: RouterState) -> dict:

    response = llm.invoke(
        "Classify this input as question, command, or statement. "
        "Reply with only one word.\n"
        + state["query"]
    )

    return {"query_type": response.content.lower().strip()}


# STEP 4: Define Handler Nodes

def handle_question(state: RouterState) -> dict:

    response = llm.invoke(
        "Answer this question: " + state["query"]
    )

    return {"response": response.content}


def handle_command(state: RouterState) -> dict:

    return {
        "response": "I will help you with: " + state["query"]
    }


def handle_statement(state: RouterState) -> dict:

    return {
        "response": "Acknowledged! Thanks for sharing: "
        + state["query"]
    }


# STEP 5: Define Routing Function

def route_by_type(
    state: RouterState
) -> Literal["question", "command", "statement"]:

    query_type = state["query_type"]

    if "question" in query_type:
        return "question"

    elif "command" in query_type:
        return "command"

    else:
        return "statement"


# STEP 6: Create Graph

graph = StateGraph(RouterState)


# STEP 7: Add Nodes

graph.add_node("classify", classify)
graph.add_node("handle_question", handle_question)
graph.add_node("handle_command", handle_command)
graph.add_node("handle_statement", handle_statement)


# STEP 8: Add Edges

graph.add_edge(START, "classify")

graph.add_conditional_edges(
    "classify",
    route_by_type,
    {
        "question": "handle_question",
        "command": "handle_command",
        "statement": "handle_statement"
    }
)


# STEP 9: Connect Handlers to END

graph.add_edge("handle_question", END)
graph.add_edge("handle_command", END)
graph.add_edge("handle_statement", END)


# STEP 10: Compile Graph

app = graph.compile()


# STEP 11: Test Different Inputs

queries = [
    "What is the capital of France?",
    "Send an email to John",
    "I love programming"
]

for query in queries:

    result = app.invoke({
        "query": query,
        "query_type": "",
        "response": ""
    })

    print("\nQuery:", query)
    print("Type:", result["query_type"])
    print("Response:", result["response"])
    print("-" * 40)
