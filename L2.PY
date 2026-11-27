#When multiple nodes execute, how can we collect and combine their outputs into a single shared state?
#State accumulation means collecting and maintaining those updates as the graph executes."
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, Annotated
import operator


# STEP 1: Define State

class AccumulatingState(TypedDict):
    messages: Annotated[list[str], operator.add]
    count: Annotated[int, operator.add]


# STEP 2: Define Nodes

def step_one(state: AccumulatingState) -> dict:
    return {
        "messages": ["Step 1 executed"],
        "count": 1
    }


def step_two(state: AccumulatingState) -> dict:
    return {
        "messages": ["Step 2 executed"],
        "count": 1
    }


# STEP 3: Create Graph

graph = StateGraph(AccumulatingState)


# STEP 4: Add Nodes

graph.add_node("step_one", step_one)
graph.add_node("step_two", step_two)


# STEP 5: Add Edges

graph.add_edge(START, "step_one")
graph.add_edge("step_one", "step_two")
graph.add_edge("step_two", END)


# STEP 6: Compile

app = graph.compile()


# STEP 7: Execute

result = app.invoke({
    "messages": ["Initial message"],
    "count": 0
})


# STEP 8: Print Result

print("\nAccumulating State Result:")
print(f"Messages: {result['messages']}")
print(f"Count: {result['count']}")
