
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

class QualityState(TypedDict):
    content: str
    quality_score: int
    feedback: str
    final_content: str
    iteration: int


# STEP 3: Evaluate Quality Node

def evaluate_quality(state: QualityState) -> dict:

    response = llm.invoke(
        f"Rate this content quality from 1-10. "
        f"Reply with just the number.\n\n"
        f"Content: {state['content']}"
    )

    try:
        score = int(response.content.strip())
    except ValueError:
        score = 5

    return {"quality_score": score}


# STEP 4: Improve Content Node

def improve_content(state: QualityState) -> dict:

    response = llm.invoke(
        f"Improve this content to be more engaging and clear:\n\n"
        f"{state['content']}"
    )

    return {
        "content": response.content,
        "iteration": state["iteration"] + 1
    }


# STEP 5: Finalize Content Node

def finalize_content(state: QualityState) -> dict:

    return {
        "final_content": state["content"],
        "feedback": (
            f"Approved after {state['iteration']} iterations "
            f"with score {state['quality_score']}"
        )
    }


# STEP 6: Conditional Routing Function

def should_continue(
    state: QualityState
) -> Literal["improve", "finalize"]:

    if state["quality_score"] >= 7:
        return "finalize"

    elif state["iteration"] >= 3:
        return "finalize"

    else:
        return "improve"


# STEP 7: Create Graph

graph = StateGraph(QualityState)


# STEP 8: Add Nodes

graph.add_node("evaluate", evaluate_quality)
graph.add_node("improve", improve_content)
graph.add_node("finalize", finalize_content)


# STEP 9: Add Edges

graph.add_edge(START, "evaluate")

graph.add_conditional_edges(
    "evaluate",
    should_continue,
    {
        "improve": "improve",
        "finalize": "finalize"
    }
)

# Loop back to evaluation

graph.add_edge("improve", "evaluate")

graph.add_edge("finalize", END)


# STEP 10: Compile Graph

app = graph.compile()


# STEP 11: Execute Graph

result = app.invoke({
    "content": "AI is cool",
    "quality_score": 0,
    "feedback": "",
    "final_content": "",
    "iteration": 0
})


# STEP 12: Display Output

print("\nConditional Loop Result:")
print("Original:", "AI is cool")
print("Final:", result["final_content"])
print("Feedback:", result["feedback"])


if __name__ == "__main__":
    pass
