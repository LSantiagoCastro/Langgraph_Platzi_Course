from typing import TypedDict
from langgraph.graph import MessagesState
from langchain_core.messages import AIMessage
from langchain.chat_models import init_chat_model



class State(MessagesState):
    customer_name: str
    phone: str
    age: int

state : State = {}

llm = init_chat_model(model="openai:gpt-4.1-mini", temperature=0)

openai_vector_store_ids = ["vs_69374ee6a22c8191b48f4f7fd7367638"]

file_search_tool = {
    "type":"file_search",
    "vector_store_ids":openai_vector_store_ids,
}

from pydantic import BaseModel, Field

class ContactInfo(BaseModel):
    name: str = Field(description="Nombre del contacto")
    email: str = Field(description="Correo electronico del contacto")
    phone: str = Field(description="Numero de telefono del contacto")
    tone: int = Field(description="Tono de voz del contacto",ge=0,le=100)
    age: int = Field(description="Edad del contacto")
    sentiment: str = Field(description="Sentimiento de la conversación con la persona")

llm_with_structured_output = llm.with_structured_output(schema=ContactInfo)

# messages = [
#     ("system", "Eres un experto en psicología y puedes analizar el tono de voz de una persona y su edad, tu tarea es extraer la información de la conversación con la persona, si hace falta un dato no lo inventes"),
#     ("user", "Hola, soy Raul y mi numero de celular es 3128392012")
# ]


# response = llm_with_structured_output.invoke(messages)
# response


llm_with_tools = llm.bind_tools([file_search_tool])

def extractor_node(state: State):
    history = state.get("messages", [])
    customer_name = state.get("customer_name", None)
    if customer_name is None or len(history)>10:
        schema = llm_with_structured_output.invoke(history)
        new_state = {}
        new_state["customer_name"] = schema.name
        new_state["phone"] = schema.phone
        new_state["age"] = schema.age

        return new_state

    return state


def conversation_node(state: State):
    new_state : State ={}
    history = state.get("messages", [])
    last_message = history[-1]
    system_message = f"Eres un asistente que ayuda a responder a preguntas que pueda tener el cliente {state.get('customer_name', 'John Doe')}, cuyo numero de telefono es {state.get('phone', '1234567890')} y cuya edad es {state.get('age', 30)}"

    messages = [
        ("system", system_message),
        ("user", last_message.content),
    ]
    ai_msg = llm_with_tools.invoke(messages)

    new_state["messages"] = [ai_msg]
    return new_state

from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)
builder.add_node("extractor_node", extractor_node)
builder.add_node("conversation_node", conversation_node)

builder.add_edge(START, "extractor_node")
builder.add_edge("extractor_node", "conversation_node")
builder.add_edge("conversation_node", END)

agent = builder.compile()