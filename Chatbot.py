from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import chain
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama
from dotenv import load_dotenv
import streamlit as st
import os

# Page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title="NasAI",
    page_icon="./nasail.png",
    layout="centered",
    initial_sidebar_state="auto"
)

# Load the env file (override to pick up updates during dev/Streamlit reruns)
load_dotenv(override=True)

# Read config from environment (with safe defaults)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.5"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "250"))
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///chathistory.db")

# Initialize session state
if 'session_id' not in st.session_state:
    st.session_state.session_id = "Guest"


#initialize LLM
llm = ChatOllama(
    base_url=OLLAMA_HOST,
    model=MODEL_NAME,
    temperature=TEMPERATURE,
    max_tokens=MAX_TOKENS
)

def get_session_history(session_id):
    # Use 'connection' per LangChain >=0.2.2 (connection_string deprecated)
    return SQLChatMessageHistory(session_id=session_id, connection=DATABASE_URL)


# Header with logo
col1, col2 = st.columns([1, 10])
with col1:
    if os.path.exists("./Images/NasAI-Logo.png"):
        st.image("./Images/NasAI-Logo.png", width=50)
with col2:
    st.title("NasAI")

st.write("How can I help you today?")
st.session_state.session_id = st.text_input("Enter your name", st.session_state.session_id)

if st.button("🔄 Start new conversation"):
    st.session_state.chat_history = []
    get_session_history(st.session_state.session_id).clear()
    st.rerun()
    
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:
    with st.chat_message(message['role']):
        st.markdown(message['content'])


template = ChatPromptTemplate.from_messages([
     ('placeholder', "{history}"),
    ('human', "{prompt}")
])

chain = template | llm | StrOutputParser()


def invoke_history(chain, session_id, prompt):
    history = RunnableWithMessageHistory(
        chain, 
        get_session_history,
        input_messages_key="prompt",
        history_messages_key="history")
    
    for response in history.stream({"prompt": prompt},
                                   config = {"configurable": {"session_id": session_id}}):
        yield response


prompt = st.chat_input("💬 Message NasAI...")

if prompt:
    st.session_state.chat_history.append({'role': 'user', "content": prompt})
    
    with st.chat_message('user'):
        st.markdown(prompt)
    
    with st.chat_message('assistant'):
        streamResponse = st.write_stream(invoke_history(chain, st.session_state.session_id, prompt))
    
    st.session_state.chat_history.append({'role': 'assistant', 'content': streamResponse})

        

