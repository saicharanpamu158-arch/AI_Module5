
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict, Annotated
from langchain_core.messages import HumanMessage, BaseMessage
from langchain_ollama import ChatOllama


# STEP 1: Initialize Ollama

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# STEP 2: Define Message State

class MessageState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# STEP 3: Create Chat Node

def chat_node(state: MessageState) -> dict:

    response = llm.invoke(state["messages"])

    return {"messages": [response]}


# STEP 4: Create Graph

graph = StateGraph(MessageState)


# STEP 5: Add Node

graph.add_node("chat_node", chat_node)


# STEP 6: Add Edges

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)


# STEP 7: Compile

app = graph.compile()


# STEP 8: Execute

result = app.invoke({
    "messages": [
        HumanMessage(content="Hello! How are you?")
    ]
})


# STEP 9: Display Messages

print("\nMessage State Result:")

for msg in result["messages"]:

    role = "Human" if isinstance(msg, HumanMessage) else "AI"

    print(f"{role}: {msg.content}")
