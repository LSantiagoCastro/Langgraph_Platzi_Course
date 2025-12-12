from langchain.chat_models import init_chat_model
from agents.support.state import State
from .prompt import SYSTEM_PROMPT

llm = init_chat_model(model="openai:gpt-4.1-mini", temperature=0)

from .tools import tools

llm_with_tools = llm.bind_tools(tools)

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
