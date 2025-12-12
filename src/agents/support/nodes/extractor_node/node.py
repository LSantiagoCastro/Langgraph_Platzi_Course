

from langchain.chat_models import init_chat_model
from agents.support.state import State
from pydantic import BaseModel, Field
from .prompt import SYSTEM_PROMPT

class ContactInfo(BaseModel):
    name: str = Field(description="Nombre del contacto")
    email: str = Field(description="Correo electronico del contacto")
    phone: str = Field(description="Numero de telefono del contacto")
    tone: int = Field(description="Tono de voz del contacto",ge=0,le=100)
    age: int = Field(description="Edad del contacto")
    sentiment: str = Field(description="Sentimiento de la conversación con la persona")

llm = init_chat_model(model="openai:gpt-4.1-mini", temperature=0)

llm_with_structured_output = llm.with_structured_output(schema=ContactInfo)

def extractor_node(state: State):
    history = state.get("messages", [])
    customer_name = state.get("customer_name", None)
    if customer_name is None or len(history)>10:
        schema = llm_with_structured_output.invoke([("system", SYSTEM_PROMPT)]+ history)
        new_state = {}
        new_state["customer_name"] = schema.name
        new_state["phone"] = schema.phone
        new_state["age"] = schema.age

        return new_state
