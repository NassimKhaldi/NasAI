from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
import streamlit as st
import os
from PIL import Image
from dotenv import load_dotenv
import uuid
import requests
import io
import base64

# Page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title="NasAI",
    page_icon="./nasail.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables (override so updates in .env take effect while developing)
load_dotenv(override=True)

# Read config from environment (with safe defaults)
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
DEFAULT_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.5"))
DEFAULT_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "250"))
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///chathistory.db")
HF_API_KEY = os.getenv("HF_API_KEY", "")
HF_IMAGE_MODEL = os.getenv("HF_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell")

# Custom CSS for ChatGPT/DeepSeek-like UI
st.markdown("""
    <style>
    /* Light theme */
    .main { background-color: #FFFFFF; color: #202123; }

    /* AGGRESSIVE sidebar top spacing elimination */
    [data-testid="stSidebar"] { 
        background-color: #F7F7F8; 
        padding: 0 !important; 
        margin: 0 !important;
    }
    
    /* Target ALL divs in sidebar */
    [data-testid="stSidebar"] * {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }
    
    /* Streamlit's main container in sidebar */
    [data-testid="stSidebar"] > div,
    [data-testid="stSidebar"] > div > div,
    [data-testid="stSidebar"] section,
    [data-testid="stSidebar"] .block-container {
        padding-top: 0 !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-bottom: 0.5rem !important;
        margin-top: 0 !important;
    }
    
    /* All Streamlit test-id elements */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"],
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"],
    [data-testid="stSidebar"] [data-testid="column"],
    [data-testid="stSidebar"] .element-container,
    [data-testid="stSidebar"] [data-testid="stImage"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }
    
    /* First child gets absolutely zero spacing */
    [data-testid="stSidebar"] > div > div > div:first-child,
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"]:first-child,
    [data-testid="stSidebar"] .element-container:first-child {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }
    
    /* Markdown containers color */
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { 
        color: #202123;
    }

    /* Header title */
    .nasai-title { font-size: 2rem; font-weight: 600; color: #202123; margin: 0; }

    /* Welcome block */
    .welcome-container { display:flex; flex-direction:column; justify-content:center; align-items:center; height:60vh; text-align:center; }
    .welcome-title { font-size: 2.0rem; font-weight:600; color:#202123; margin-bottom: .5rem; }
    .welcome-subtitle { font-size: 1rem; color:#5f6368; }

    /* Buttons in sidebar look like plain text */
    [data-testid="stSidebar"] .stButton>button {
        background: transparent !important;
        color: #202123 !important;
        border: none !important;
        box-shadow: none !important;
        text-align: left;
        padding: .35rem .25rem;
        border-radius: 6px;
        margin-top: 0 !important;
    }
    [data-testid="stSidebar"] .stButton>button:hover {
        background: #EFEFF1 !important;
    }

    /* Hide Streamlit's default sidebar collapse button */
    [data-testid="stSidebarCollapseButton"] { display: none !important; }
    
    /* Custom styling for top header row */
    .sidebar-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.5rem 0;
        margin: 0 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar collapse state and dynamic CSS
if 'sidebar_hidden' not in st.session_state:
    st.session_state.sidebar_hidden = False

if st.session_state.sidebar_hidden:
    st.markdown(
        """
        <style>
        [data-testid='stSidebar'] { display: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

def get_session_history(session_id):
    # Use 'connection' per LangChain >=0.2.2
    return SQLChatMessageHistory(session_id=session_id, connection=DATABASE_URL)

def generate_image(prompt: str) -> Image.Image:
    """Generate an image using Hugging Face API with FLUX model."""
    if not HF_API_KEY:
        raise ValueError("HF_API_KEY not configured in .env")
    
    API_URL = f"https://api-inference.huggingface.co/models/{HF_IMAGE_MODEL}"
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    
    response = requests.post(API_URL, headers=headers, json={"inputs": prompt})
    
    if response.status_code == 200:
        image = Image.open(io.BytesIO(response.content))
        return image
    else:
        raise Exception(f"Image generation failed: {response.status_code} - {response.text}")

def is_image_request(text: str) -> bool:
    """Detect if user wants to generate an image."""
    keywords = ["generate image", "create image", "draw", "make image", "show me", "generate a picture", "create a picture"]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in keywords)

# Initialize session state
if 'user_id' not in st.session_state:
    st.session_state.user_id = "Guest"
if 'role' not in st.session_state:
    st.session_state.role = "Beginner"
if 'temperature' not in st.session_state:
    st.session_state.temperature = DEFAULT_TEMPERATURE
if 'max_tokens' not in st.session_state:
    st.session_state.max_tokens = DEFAULT_MAX_TOKENS
if 'model' not in st.session_state:
    st.session_state.model = DEFAULT_MODEL

###
# Chat session utilities
###
def _new_chat_id() -> str:
    return uuid.uuid4().hex[:8]

def _load_ui_history(chat_id: str):
    """Load messages for chat_id from SQL history into UI chat_history list."""
    try:
        history = get_session_history(chat_id)
        ui_msgs = []
        for m in getattr(history, "messages", []) or []:
            if isinstance(m, HumanMessage) or getattr(m, "type", "") == "human":
                ui_msgs.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage) or getattr(m, "type", "") == "ai":
                ui_msgs.append({"role": "assistant", "content": m.content})
        st.session_state.chat_history = ui_msgs
    except Exception:
        # Fallback to empty if anything goes wrong
        st.session_state.chat_history = []

# Initialize chat sessions state
if "chats" not in st.session_state:
    # Each chat: {id, title}
    first_id = _new_chat_id()
    st.session_state.chats = [{"id": first_id, "title": "New chat"}]
    st.session_state.current_chat_id = first_id
    st.session_state.chat_history = []

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = st.session_state.chats[0]["id"]

# Sidebar - minimal ChatGPT-like
with st.sidebar:
    # Top branding (logo + pseudo toggle icon) - no wrapper div
    cols = st.columns([1, 4, 1])
    with cols[0]:
        if os.path.exists("./Images/nasai.png"):
            st.image("./Images/nasai.png", width=72)
    with cols[2]:
        if st.button("☰", key="toggle_icon", help="Hide sidebar", use_container_width=True):
            st.session_state.sidebar_hidden = True
            st.rerun()

    # New Chat button
    if st.button(" New chat", use_container_width=True):
        new_id = _new_chat_id()
        st.session_state.chats.insert(0, {"id": new_id, "title": "New chat"})
        st.session_state.current_chat_id = new_id
        st.session_state.chat_history = []
        # Ensure underlying store is clean
        get_session_history(new_id).clear()
        st.rerun()

    # Divider line between New Chat and history
    st.markdown("<hr style='border:0;border-top:1px solid #E0E0E0; margin:.5rem 0;' />", unsafe_allow_html=True)

    # Chat history list
    st.markdown('<div class="sidebar-section" style="padding-top:0;">', unsafe_allow_html=True)
    for chat in st.session_state.chats:
        label = chat["title"] or "New chat"
        if st.button(label, key=f"nav-{chat['id']}", use_container_width=True):
            st.session_state.current_chat_id = chat["id"]
            _load_ui_history(chat["id"]) 
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# Main chat area
# Header with logo
col1, col2 = st.columns([1, 20])
with col1:
    if os.path.exists("./Images/NasAI-Logo.png"):
        st.image("./Images/NasAI-Logo.png", width=60)

# If sidebar is hidden, show a small toggle button in main area to open it
if st.session_state.sidebar_hidden:
    c_open, _ = st.columns([1, 20])
    with c_open:
        if st.button("☰", key="open_sidebar", help="Show sidebar"):
            st.session_state.sidebar_hidden = False
            st.rerun()

_load_ui_history(st.session_state.current_chat_id)

# Welcome message when no chat history
if len(st.session_state.chat_history) == 0:
    st.markdown(
        """
        <div class="welcome-container">
            <h1 class="welcome-title">👋 Welcome to NasAI</h1>
            <p class="welcome-subtitle">How can I help you today?</p>
        </div>
        """,
        unsafe_allow_html=True
    )
else:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message['role']):
            st.markdown(message['content'])
            # Display image if present
            if 'image' in message and message['image']:
                try:
                    img_data = base64.b64decode(message['image'])
                    img = Image.open(io.BytesIO(img_data))
                    st.image(img, use_container_width=True)
                except Exception:
                    pass  # Skip if image can't be decoded


# Initialize LLM with session state settings
llm = ChatOllama(
    base_url=OLLAMA_HOST,
    model=st.session_state.model,
    temperature=st.session_state.temperature,
    max_tokens=st.session_state.max_tokens,
)

template = ChatPromptTemplate.from_messages([
    MessagesPlaceholder(variable_name="history"),
    ('system', f"You are an {st.session_state.role} level assistant to answer this query"),
    ('human', "{prompt}")
])

chain = template | llm | StrOutputParser()

def invoke_history(chain, session_id, prompt):
    history = RunnableWithMessageHistory(chain, 
                                         get_session_history,
                                         input_messages_key="prompt",
                                         history_messages_key="history")
    
    for response in history.stream({"prompt": prompt},config={"configurable": {"session_id": session_id}}):
        yield response

prompt = st.chat_input("Message NasAI...")

if prompt:
    st.session_state.chat_history.append({'role': 'user', "content": prompt})

    with st.chat_message('user'):
        st.markdown(prompt)
    
    # Check if this is an image generation request
    if is_image_request(prompt):
        with st.chat_message('assistant'):
            with st.spinner('Generating image...'):
                try:
                    # Extract the actual prompt (remove "generate image of" etc.)
                    image_prompt = prompt.lower()
                    for prefix in ["generate image of", "create image of", "draw", "make image of", "show me", "generate a picture of", "create a picture of"]:
                        if prefix in image_prompt:
                            image_prompt = image_prompt.split(prefix, 1)[1].strip()
                            break
                    
                    # Generate image
                    generated_image = generate_image(image_prompt or prompt)
                    
                    # Display image
                    st.image(generated_image, caption=f"Generated: {image_prompt or prompt}", use_container_width=True)
                    
                    # Save image temporarily to add to chat history
                    img_buffer = io.BytesIO()
                    generated_image.save(img_buffer, format='PNG')
                    img_str = base64.b64encode(img_buffer.getvalue()).decode()
                    
                    response_text = f"🖼️ Image generated successfully!"
                    st.session_state.chat_history.append({
                        'role': 'assistant', 
                        'content': response_text,
                        'image': img_str  # Store base64 image
                    })
                    
                except Exception as e:
                    error_msg = f"Sorry, I couldn't generate the image. Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({'role': 'assistant', 'content': error_msg})
    else:
        # Normal text chat
        with st.chat_message('assistant'):
            streamResponse = st.write_stream(invoke_history(chain, st.session_state.current_chat_id, prompt))
        
        st.session_state.chat_history.append({'role': 'assistant', 'content': streamResponse})

    # Update chat title based on first user message
    for chat in st.session_state.chats:
        if chat["id"] == st.session_state.current_chat_id and (chat["title"] == "New chat" or not chat["title"]):
            chat["title"] = (prompt.strip() or "New chat")[:40]
            break
