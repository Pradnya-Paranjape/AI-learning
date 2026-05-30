import html
import os

from flask import Flask
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq

app = Flask(__name__)

api_key = os.getenv(
    "GROQ_API_KEY"
)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=api_key,
    temperature=0.2,
    max_tokens=500,
)

DEFAULT_PROMPT = "Tell me about Germany"

# Replaces ConversationBufferMemory: one history object per session id
_chat_histories: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in _chat_histories:
        _chat_histories[session_id] = InMemoryChatMessageHistory()
    return _chat_histories[session_id]


# Replaces ConversationChain: prompt + LLM with automatic history injection
_conversational_chain = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant."),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ]
) | llm

chat = RunnableWithMessageHistory(
    _conversational_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

SESSION_ID = "demo-session"
_CONFIG = {"configurable": {"session_id": SESSION_ID}}


def run_conversation() -> list[tuple[str, str]]:
    """Two-turn demo: the model should remember the name from turn 1."""
    turns = [
        "Hi, my name is Alex.",
        "What is my name?",
    ]
    results = []
    for user_input in turns:
        response = chat.invoke({"input": user_input}, config=_CONFIG)
        results.append((user_input, response.content))
    return results


@app.route("/")
def home():
    response = llm.invoke(DEFAULT_PROMPT)
    content = html.escape(response.content)

    conversation_html = ""
    for user_input, assistant_reply in run_conversation():
        conversation_html += f"""
    <p><strong>You:</strong> {html.escape(user_input)}</p>
    <pre>{html.escape(assistant_reply)}</pre>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>LLM Demo</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; line-height: 1.6; }}
    h1 {{ font-size: 1.25rem; color: #333; }}
    pre {{ white-space: pre-wrap; word-wrap: break-word; background: #f5f5f5; padding: 1rem; border-radius: 8px; }}
    section {{ margin-bottom: 2rem; }}
  </style>
</head>
<body>
  <section>
    <h1>Single turn</h1>
    <p><strong>Prompt:</strong> {html.escape(DEFAULT_PROMPT)}</p>
    <pre>{content}</pre>
  </section>
  <section>
    <h1>Conversational (with memory)</h1>
    {conversation_html}
  </section>
</body>
</html>"""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
