# NasAI Chatbot

A modern AI chatbot application built with Streamlit and LangChain, featuring persistent conversation history and a clean ChatGPT-inspired interface.

## Architecture

![Architecture Diagram](./Images/Chatbots.png)

## Features

- Clean, minimal user interface inspired by ChatGPT
- Persistent chat history with SQLite storage
- Multiple conversation threads with automatic naming
- Real-time streaming responses
- Powered by Ollama for local AI inference
- Session management and chat switching
- AI image generation using Hugging Face FLUX.1-schnell model

## Tech Stack

- **Frontend**: Streamlit
- **AI Framework**: LangChain
- **LLM Engine**: Ollama
- **Image Generation**: Hugging Face API (FLUX.1-schnell)
- **Database**: SQLite
- **Language**: Python 3.8+

## Prerequisites

- Python 3.8 or higher
- Ollama installed and running locally
- Git (for cloning)

## Installation

1. Clone the repository:

```bash
git clone https://github.com/NassimKhaldi/NasAI.git
cd ChatBot-Project
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows
source .venv/bin/activate  # macOS/Linux
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure environment variables:
   - Copy `.env.example` to `.env`
   - Add your Hugging Face API key for image generation (optional)

## Configuration

Edit `.env` to customize:

```env
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
LLM_TEMPERATURE=0.5
LLM_MAX_TOKENS=250
DATABASE_URL=sqlite:///chathistory.db

# Optional: For image generation
HF_API_KEY=your_huggingface_api_key
HF_IMAGE_MODEL=black-forest-labs/FLUX.1-schnell
```

## Running the Application

1. Start Ollama:

```bash
ollama serve
```

2. Pull the AI model:

```bash
ollama pull qwen2.5:7b
```

3. Launch the chatbot:

```bash
streamlit run ChatbotWithCostmetic.py
```

4. Open your browser to `http://localhost:8501`

## Project Structure

```
ChatBot-Project/
├── ChatbotWithCostmetic.py    # Main application with full UI
├── Chatbot.py                  # Simple version
├── Images/                     # Logo and assets
├── requirements.txt            # Python dependencies
├── .env                        # Environment configuration
└── chathistory.db             # SQLite database (auto-created)
```

## Usage

### Text Chat

- Click "New chat" to start a new conversation
- Click on previous chat titles in the sidebar to switch between conversations
- Chat titles are automatically generated from your first message
- All conversations are saved and persist between sessions

### Image Generation

To generate images, use phrases like:

- "Generate image of a sunset over mountains"
- "Create image of a futuristic city"
- "Draw a cat wearing a space suit"

See [IMAGE-GENERATION.md](./IMAGE-GENERATION.md) for detailed instructions.

## License

MIT License

## Contributing

Contributions are welcome. Please open an issue or submit a pull request.
