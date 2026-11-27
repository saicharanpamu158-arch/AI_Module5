#pip install langgraph typing_extensions
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


# STEP 1: Define State

class SimpleState(TypedDict):
    input: str
    output: str
    step: int


# STEP 2: Define Node

def process(state: SimpleState) -> dict:

    return {
        "output": state["input"].upper(),
        "step": state["step"] + 1
    }

# STEP 3: Create Graph

graph = StateGraph(SimpleState)

# STEP 4: Add Node

graph.add_node("process", process)


# STEP 5: Add Edges

graph.add_edge(START, "process")
graph.add_edge("process", END)

# STEP 6: Compile Graph

app = graph.compile()

# STEP 7: Execute Graph

result = app.invoke({
    "input": "hello",
    "output": "",
    "step": 0
})

# STEP 8: Print Output

print("Simple graph result:", result)

print(
    f"Input: {result['input']}, "
    f"Output: {result['output']}, "
    f"Step: {result['step']}"
)