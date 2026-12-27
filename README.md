<div align="center">
  <img src="photo/English%20Tutor%20AI_%20Practice%20Smarter.png" alt="English-Tutor-AI project banner" width="100%">

# English-Tutor-AI

**AI-powered English conversation practice with voice input, grammar feedback, and text-to-speech.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Models-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers/)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen)]()

[Overview](#overview) · [Features](#features) · [Demo](#application-demo) ·
[How It Works](#how-it-works) · [Getting Started](#getting-started)

</div>

## Overview

English-Tutor-AI is an interactive application that helps learners practise
everyday English conversations in a friendly, low-pressure environment.

Users can choose a topic, submit text or record their voice, receive an
AI-generated tutor response, view an optional grammar correction, and listen to
the response aloud.

The application combines a LoRA-adapted SmolLM2 conversational model, Whisper
speech recognition, a T5 grammar-correction model, Google Text-to-Speech, and
Streamlit.

## Features

- **Conversation practice** across five topics: free talk, introductions, job
  interviews, shopping, and university life
- **Text and voice input** through the chat box or browser microphone
- **English speech recognition** using Whisper Tiny English
- **AI-generated responses** from SmolLM2 with a local LoRA adapter
- **Grammar feedback** from a T5 grammar-correction model
- **Text-to-speech playback** through gTTS
- **Conversation reset** to start a new practice session
- **CPU and CUDA support** with automatic hardware detection

## Application Demo

<div align="center">
  <img src="photo/Screenshot%202026-12-27%20110220.png" alt="English-Tutor-AI application interface" width="100%">
</div>

The application provides a topic selector, text and microphone inputs,
grammar suggestions, AI responses, and an in-page audio player.

## How It Works

```text
Choose a topic
      │
      ▼
Enter text or record speech
      │
      ├──► Whisper ─────► Transcribed text
      │
      ▼
Optional T5 grammar correction
      │
      ▼
SmolLM2 + LoRA generate a tutor response
      │
      ▼
Optional gTTS audio and displayed conversation
```

| Component | Responsibility |
|---|---|
| Streamlit | Provides the interactive web interface |
| Whisper Tiny English | Transcribes microphone input |
| T5 Grammar Correction | Suggests grammatical improvements |
| SmolLM2-360M-Instruct | Generates conversational tutor responses |
| LoRA adapter | Adapts the base model for English tutoring |
| gTTS | Converts generated replies into MP3 audio |

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.11 |
| Interface | Streamlit |
| Deep learning | PyTorch |
| NLP | Hugging Face Transformers |
| Fine-tuning | PEFT, LoRA |
| Conversational model | HuggingFaceTB/SmolLM2-360M-Instruct |
| Speech recognition | openai/whisper-tiny.en |
| Grammar correction | vennify/t5-base-grammar-correction |
| Text-to-speech | gTTS |
| Audio processing | Librosa, SoundFile |
| Development | Jupyter Notebook, VS Code, Git |

## Model Development

### Conversational Model

The application uses `HuggingFaceTB/SmolLM2-360M-Instruct` as the base
conversational model. When `english-tutor-lora/` is available, the app loads
its adapter and merges it into the base model. Otherwise, it continues with the
base model.

| LoRA parameter | Value |
|---|---|
| Rank (`r`) | 8 |
| Alpha | 16 |
| Dropout | 0.05 |
| Target modules | Query, key, value, and output projections |

### Supporting Models

- **Whisper Tiny English** recognizes recorded English speech.
- **T5 Grammar Correction** suggests an improved sentence when feedback is enabled.
- **gTTS** produces an MP3 for spoken tutor replies.

### Training Notebook

[`notebooks/english_tutor_workflow.ipynb`](notebooks/english_tutor_workflow.ipynb)
documents the base-model setup, LoRA fine-tuning workflow, evaluation
experiments, and application integration. The notebook is designed for Google
Colab with a T4 GPU.

## Model Evaluation

Formal quantitative evaluation results for the complete application are not
currently published in the repository. Qualitative checks should cover:

- Relevance and conversational quality of generated replies
- Accuracy of grammar suggestions
- Accuracy of microphone transcription
- Consistency across supported topics
- Runtime and memory usage on CPU and CUDA

## Project Structure

```text
English-Tutor-AI/
├── app.py
├── english-tutor-lora/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── README.md
├── notebooks/
│   └── english_tutor_workflow.ipynb
├── photo/
│   ├── English Tutor AI_ Practice Smarter.png
│   └── Screenshot 2026-12-27 110220.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.11
- Git
- Internet access for initial model downloads and gTTS
- Optional: CUDA-compatible NVIDIA GPU

### 1. Clone the Repository

```bash
git clone https://github.com/samsure13003/English-Tutor-AI.git
cd English-Tutor-AI
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

Open `http://localhost:8501` in a browser.

### Model Downloads

The application downloads Hugging Face models on first use and caches them
locally. Initial setup may take several minutes and requires sufficient disk
space.

## Using the Application

1. Launch the app with `streamlit run app.py`.
2. Select a conversation topic in the sidebar.
3. Enable or disable grammar tips and spoken replies.
4. Type an answer or record it through the browser microphone.
5. Review the suggested correction and AI tutor response.
6. Play the generated audio if text-to-speech is enabled.
7. Select **Start a new conversation** to reset the session.

## Limitations

- The first launch can be slow while models are downloaded.
- CPU inference may be slower than CUDA inference.
- A GPU with limited memory may encounter out-of-memory errors.
- Speech input requires microphone permission.
- gTTS requires internet access.
- The repository does not include a complete published training dataset or
  formal quantitative LoRA evaluation report.
- AI-generated responses and grammar corrections may occasionally be inaccurate.

## Future Improvements

- Publish training dataset details and formal model evaluation results
- Add additional proficiency levels and conversation topics
- Improve response latency and add streaming generation
- Add conversation-history export and session persistence
- Add pronunciation analysis and detailed learner feedback
- Add Docker support and cloud deployment configuration

## Contributing

Contributions, bug reports, and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature
   ```
3. Make and test your changes.
4. Commit and push the branch.
5. Open a pull request.

## License

No project-level license is currently specified. Before redistributing or using
this project commercially, review the licenses of the dependencies and
upstream Hugging Face model weights.

## Author

**Samsure Rahman**

- GitHub: [@samsure13003](https://github.com/samsure13003)
- Repository: [English-Tutor-AI](https://github.com/samsure13003/English-Tutor-AI)

## Acknowledgements

- [Hugging Face](https://huggingface.co/) for model hosting and Transformers
- [HuggingFaceTB](https://huggingface.co/HuggingFaceTB) for SmolLM2
- [vennify](https://huggingface.co/vennify) for grammar correction
- [OpenAI](https://openai.com/) for Whisper
- [PEFT](https://github.com/huggingface/peft) for LoRA fine-tuning
- [Streamlit](https://streamlit.io/) for the application framework

---

<div align="center">
  If you find this project useful, consider giving it a ⭐ on GitHub!
  <br>
  <sub>Built to make everyday English conversation practice more accessible.</sub>
</div>
