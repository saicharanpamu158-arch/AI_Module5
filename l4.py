
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from langchain_ollama import ChatOllama


# STEP 1: Initialize Ollama

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# STEP 2: Define State

class MultiStepState(TypedDict):
    input: str
    analyzed: str
    enhanced: str
    final: str


# STEP 3: Create First Node - Analyze

def analyze_node(state: MultiStepState) -> dict:

    response = llm.invoke(
        f"Analyze the following input and summarize it in one sentence: "
        f"{state['input']}"
    )

    return {"analyzed": response.content}


# STEP 4: Create Second Node - Enhance

def enhance_node(state: MultiStepState) -> dict:

    response = llm.invoke(
        f"Take the following analysis and enhance it with more details: "
        f"{state['analyzed']}"
    )

    return {"enhanced": response.content}


# STEP 5: Create Third Node - Finalize

def finalize_node(state: MultiStepState) -> dict:

    response = llm.invoke(
        f"Take the following enhanced analysis and finalize it "
        f"into a concise summary: {state['enhanced']}"
    )

    return {"final": response.content}


# STEP 6: Create Graph

graph = StateGraph(MultiStepState)


# STEP 7: Add Nodes

graph.add_node("analyze_node", analyze_node)
graph.add_node("enhance_node", enhance_node)
graph.add_node("finalize_node", finalize_node)


# STEP 8: Add Edges

graph.add_edge(START, "analyze_node")
graph.add_edge("analyze_node", "enhance_node")
graph.add_edge("enhance_node", "finalize_node")
graph.add_edge("finalize_node", END)


# STEP 9: Compile Graph

app = graph.compile()


# STEP 10: Execute Graph

result = app.invoke({
    "input": "Artificial intelligence",
    "analyzed": "",
    "enhanced": "",
    "final": ""
})


# STEP 11: Display Result

print("\nMulti-Node Graph Result:")

print(f"Input: {result['input']}")
print(f"Analyzed: {result['analyzed']}")
print(f"Enhanced: {result['enhanced']}")
print(f"Final: {result['final']}")
