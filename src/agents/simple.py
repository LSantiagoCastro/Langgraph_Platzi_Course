from typing import TypedDict
from langgraph.graph import MessagesState
from langchain_core.messages import AIMessage

class State(MessagesState):
    customer_name: str
    my_age: int

state : State = {}


def node_1(state: State):
    if state.get("customer_name", None) is None:
        return {
                    "customer_name": "John Doe",
                    "my_age": 30
                }
    else:
        ai_msg = AIMessage(content=f"Hello, {state.get('customer_name', None)}!")
    return {
        "messages": [ai_msg]
    }



from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)

agent = builder.compile()