from typing import TypedDict
from langgraph.graph import MessagesState
from langchain_core.messages import AIMessage
from langchain.chat_models import init_chat_model



class State(MessagesState):
    customer_name: str
    my_age: int

state : State = {}

llm = init_chat_model(model="openai:gpt-4.1-mini", temperature=0)

openai_vector_store_ids = ["vs_69374ee6a22c8191b48f4f7fd7367638"]

file_search_tool = {
    "type":"file_search",
    "vector_store_ids":openai_vector_store_ids,
}

llm_with_tools = llm.bind_tools([file_search_tool])

def node_1(state: State):
    new_state : state  = {}
    if new_state.get("customer_name", None) is None:
        new_state["customer_name"] = "John Doe"
    else:
        ai_msg = AIMessage(content=f"Hello, {new_state.get('customer_name', None)}!")
    
    history = state.get("messages", [])

    last_message = history[-1]

    ai_msg = llm_with_tools.invoke(last_message.text)
    new_state["messages"] = [ai_msg]
    
    return new_state



from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)
builder.add_node("node_1", node_1)
builder.add_edge(START, "node_1")
builder.add_edge("node_1", END)

agent = builder.compile()