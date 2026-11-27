
from typing_extensions import TypedDict
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from langchain_ollama import ChatOllama


# STEP 1: Initialize Ollama

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# STEP 2: Define State

class PaymentState(TypedDict):
    amount: int
    description: str
    approved: bool
    status: str


# STEP 3: Define Payment Tool

@tool
def payment(amount: int, description: str) -> str:
    """Make a payment after human approval."""

    approved = interrupt(
        f"Approve payment of Rs.{amount}?\n"
        f"Details: {description}\n"
        "Reply yes or no."
    )

    if approved:
        return "Payment approved!"

    return "Payment rejected!"


# STEP 4: Define Payment Node

def payment_node(state: PaymentState) -> dict:

    # Generate payment description using Ollama
    response = llm.invoke(
        f"Write a short description for a payment "
        f"of Rs.{state['amount']}."
    )

    description = response.content

    # Call payment tool
    result = payment.invoke({
        "amount": state["amount"],
        "description": description
    })

    return {
        "description": description,
        "approved": result == "Payment approved!",
        "status": result
    }


# STEP 5: Create Graph

builder = StateGraph(PaymentState)


# STEP 6: Add Node

builder.add_node("payment", payment_node)


# STEP 7: Add Edges

builder.add_edge(START, "payment")
builder.add_edge("payment", END)


# STEP 8: Compile with Checkpointer

graph = builder.compile(
    checkpointer=InMemorySaver()
)


# STEP 9: Define Thread Configuration

config = {
    "configurable": {
        "thread_id": "payment-1"
    }
}


# STEP 10: Execute Graph

result = graph.invoke(
    {
        "amount": 5000,
        "description": "",
        "approved": False,
        "status": ""
    },
    config
)


# STEP 11: Ask Human for Approval

answer = input("Approve? yes/no: ").strip().lower()

while answer not in ("yes", "no"):
    answer = input("Please enter yes or no: ").strip().lower()


# STEP 12: Resume Graph

result = graph.invoke(
    Command(resume=(answer == "yes")),
    config
)


# STEP 13: Display Result

print("\nPayment Result:")
print("Description:", result["description"])
print("Approved:", result["approved"])
print("Status:", result["status"])
