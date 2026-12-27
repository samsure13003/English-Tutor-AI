<div align="center">

<img src="photo/English%20Tutor%20AI_%20Practice%20Smarter.png" alt="English Tutor AI Banner" width="100%">

# English Tutor AI

### Your Personal AI-Powered English Conversation Partner

Practice English conversations, improve your grammar, and develop speaking confidence with AI-powered feedback.

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
[![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://english-tutor-ai-5gxqqdaetjyke8hn7zs65j.streamlit.app/)

<br>

**[Open the live app](https://english-tutor-ai-5gxqqdaetjyke8hn7zs65j.streamlit.app/) · [Application Demo](#application-demo) · [Features](#key-features) · [Architecture](#system-architecture) · [Installation](#installation) · [Models](#models-and-technologies)**

</div>

---

## Overview

**English Tutor AI** is an interactive AI-powered application designed to help English learners improve their conversational skills through realistic conversations and instant feedback.

Instead of simply providing predefined responses, the application uses a fine-tuned conversational language model to simulate an English tutor.

Users can interact with the tutor through text or voice, receive AI-generated responses, identify grammatical mistakes, and listen to responses using text-to-speech.

The application integrates multiple NLP and speech-processing models into a single conversational learning experience.

### What Makes This Project Different?

- AI-powered conversational practice rather than predefined dialogue.
- Voice-based interaction with automatic speech recognition.
- Optional grammar correction to help learners improve sentence structure.
- Text-to-speech functionality for listening practice.
- LoRA fine-tuning to adapt a lightweight language model for English tutoring.

---

## Application Demo

<div align="center">

[**Launch English Tutor AI**](https://english-tutor-ai-5gxqqdaetjyke8hn7zs65j.streamlit.app/)

<img src="photo/Screenshot%202026-12-27%20110220.png" alt="English Tutor AI Application Screenshot" width="100%">

**English Tutor AI — Interactive Conversation Interface**

</div>

The interface allows learners to select a conversation topic, communicate through text or voice, receive grammar suggestions, and listen to AI-generated responses.

---

## Key Features

| Feature | Description |
|---|---|
| AI Conversation | Practice natural English conversations with an AI tutor. |
| Multiple Topics | Choose from five everyday conversation scenarios. |
| Voice Input | Record spoken English directly through the browser. |
| Speech Recognition | Convert recorded speech into text using Whisper. |
| Grammar Correction | Identify grammatical mistakes and receive improved sentences. |
| AI Tutor Responses | Generate contextual responses using a LoRA-adapted SmolLM2 model. |
| Text-to-Speech | Listen to generated responses using Google Text-to-Speech. |
| Conversation Management | Reset conversations and start fresh practice sessions. |
| Hardware Support | Automatically detect and use CPU or CUDA when available. |

### Supported Conversation Topics

1. Free Talk
2. Self Introduction
3. Job Interviews
4. Shopping
5. University Life

---

## System Architecture

The application combines conversational AI, speech recognition, grammar correction, and speech synthesis into one workflow.

### Conversation Workflow

```text
                  User
                    |
                    ▼
             Select a Topic
                    |
                    ▼
           Text or Voice Input
                    |
          ┌─────────┴─────────┐
          |                   |
          ▼                   ▼
      Text Input          Voice Input
                              |
                              ▼
                       Whisper Tiny
                              |
                              ▼
                       Transcribed Text
          |                   |
          └─────────┬─────────┘
                    |
                    ▼
           Grammar Correction
              (Optional)
                    |
                    ▼
          SmolLM2 + LoRA Adapter
                    |
                    ▼
          AI-Generated Response
                    |
             ┌──────┴──────┐
             |             |
             ▼             ▼
        Display Reply   gTTS Audio
             |             |
             ▼             ▼
          Conversation Practice
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| Streamlit | Interactive web application interface |
| Whisper Tiny English | Speech-to-text transcription |
| T5 Grammar Correction | Grammar correction and feedback |
| SmolLM2-360M-Instruct | Conversational response generation |
| LoRA Adapter | Domain adaptation for English tutoring |
| gTTS | Text-to-speech generation |

---

## Models and Technologies

The project uses lightweight deep learning and NLP models to provide conversational learning functionality.

### Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Frontend | Streamlit |
| Deep Learning Framework | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Model Fine-tuning | PEFT, LoRA |
| Conversational AI | SmolLM2-360M-Instruct |
| Speech Recognition | Whisper Tiny English |
| Grammar Correction | T5 Grammar Correction |
| Text-to-Speech | Google Text-to-Speech (gTTS) |
| Audio Processing | Librosa, SoundFile |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

### Conversational Language Model

**Base Model:** `HuggingFaceTB/SmolLM2-360M-Instruct`

The application uses SmolLM2-360M-Instruct as its conversational language model.

A Low-Rank Adaptation (LoRA) workflow is used to adapt the base model for English tutoring.

When the local `english-tutor-lora/` adapter is available, the application loads it and merges it with the base model. Otherwise, the application falls back to the original base model.

#### LoRA Configuration

| Parameter | Configuration |
|---|---|
| Rank (`r`) | 8 |
| Alpha | 16 |
| Dropout | 0.05 |
| Target Modules | Query, Key, Value, and Output Projections |

### Supporting Models

**1. Speech Recognition — Whisper Tiny English**

Converts spoken English into text, allowing users to interact with the tutor through their microphone.

**2. Grammar Correction — T5**

Analyzes user sentences and suggests grammatically improved alternatives.

**3. Text-to-Speech — gTTS**

Converts AI-generated responses into MP3 audio so learners can listen to the tutor.

---

## Model Development and Fine-tuning

The conversational model development workflow is documented in the Jupyter Notebook.

**Training Notebook:**

[`notebooks/english_tutor_workflow.ipynb`](notebooks/english_tutor_workflow.ipynb)

The notebook covers:

- Loading the pretrained SmolLM2 model.
- Preparing the conversational fine-tuning workflow.
- Configuring LoRA using PEFT.
- Fine-tuning the language model.
- Evaluating model outputs.
- Integrating the adapted model into the Streamlit application.

**Training Environment:** Google Colab with NVIDIA T4 GPU.

---

## Model Evaluation

Formal quantitative evaluation results for the complete application have not yet been published.

The following areas are relevant for evaluating the system:

| Evaluation Area | What to Evaluate |
|---|---|
| Conversation Quality | Relevance, coherence, and contextual accuracy |
| Grammar Correction | Accuracy and usefulness of suggested corrections |
| Speech Recognition | Transcription accuracy of spoken English |
| Topic Consistency | Response quality across different conversation topics |
| Performance | Inference speed and memory consumption |

Publishing quantitative evaluation results is planned as a future improvement.

---

## Project Structure

```text
English-Tutor-AI/
│
├── english-tutor-lora/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── README.md
│
├── notebooks/
│   └── english_tutor_workflow.ipynb
│
├── photo/
│   ├── English Tutor AI_ Practice Smarter.png
│   └── Screenshot 2026-12-27 110220.png
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

Follow these steps to run English Tutor AI locally.

### Prerequisites

- Python 3.11
- Git
- Internet connection for downloading pretrained models and using gTTS
- Optional: NVIDIA GPU with CUDA support

### 1. Clone the Repository

```bash
git clone https://github.com/samsure13003/English-Tutor-AI.git

cd English-Tutor-AI
```

### 2. Create a Virtual Environment

**Windows (PowerShell)**

```powershell
py -3.11 -m venv venv

.\venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python3 -m venv venv

source venv/bin/activate
```

### 3. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required packages:

```bash
pip install -r requirements.txt
```

### 4. Launch the Application

```bash
streamlit run app.py
```

Open your browser and navigate to:

```text
http://localhost:8501
```

### Model Downloads

On the first launch, the application downloads the required pretrained models from Hugging Face.

These models are cached locally for subsequent use.

Depending on your internet connection and available hardware, the initial setup may take several minutes.

---

## How to Use

1. Launch the application.
2. Select a conversation topic from the sidebar.
3. Enable or disable grammar feedback.
4. Enable or disable spoken responses.
5. Enter a message or record your voice.
6. Review the AI tutor's response.
7. Check the suggested grammar corrections.
8. Listen to the generated audio.
9. Start a new conversation whenever needed.

---

## Limitations

Although the application provides an integrated English learning experience, some limitations remain:

- Initial model downloads may take time.
- CPU inference can be slower than GPU inference.
- Limited GPU memory may cause out-of-memory errors.
- Speech recognition requires microphone permissions.
- gTTS requires an active internet connection.
- AI-generated responses may occasionally be inaccurate or contextually inconsistent.
- Grammar corrections may not always preserve the original intended meaning.
- Formal quantitative evaluation and complete training dataset documentation are not currently published.

### Microphone Troubleshooting

If microphone recording does not work:

1. Use `localhost` or an HTTPS-enabled deployment.
2. Allow microphone access in your browser.
3. Check microphone permissions in Windows settings.
4. Confirm that the correct input device is selected.
5. Try uploading an audio recording if browser recording fails.

**Note:** Browser microphone access generally requires HTTPS for deployed applications. Ordinary public HTTP addresses do not provide microphone access.

---

## Future Improvements

The project can be extended with several additional capabilities:

- Add English proficiency levels (Beginner, Intermediate, Advanced).
- Improve conversational response quality and consistency.
- Implement streaming AI responses.
- Introduce pronunciation assessment.
- Provide detailed grammar explanations.
- Add persistent conversation history.
- Implement user progress tracking.
- Add Docker-based deployment.
- Publish comprehensive model evaluation results.

---

## Contributing

Contributions, suggestions, and bug reports are welcome.

To contribute:

1. Fork this repository.
2. Create a new feature branch.
3. Implement your changes.
4. Test your implementation.
5. Submit a pull request.

```bash
git checkout -b feature/your-feature
```

---

## License

No project-level license is currently specified.

Please review the licenses of the pretrained models, dependencies, and other components before redistributing or using this project commercially.

---

## Author

**Samsure Rahman**

- GitHub: [@samsure13003](https://github.com/samsure13003)
- Project Repository: [English-Tutor-AI](https://github.com/samsure13003/English-Tutor-AI)

---

## Acknowledgements

Special thanks to the teams and communities behind the technologies used in this project:

- [Hugging Face](https://huggingface.co/) — Transformers and model hosting.
- [HuggingFaceTB](https://huggingface.co/HuggingFaceTB) — SmolLM2.
- [vennify](https://huggingface.co/vennify) — Grammar correction model.
- [OpenAI](https://openai.com/) — Whisper.
- [PEFT](https://github.com/huggingface/peft) — Parameter-Efficient Fine-Tuning.
- [Streamlit](https://streamlit.io/) — Application framework.

---

<div align="center">

### Practice. Improve. Communicate with Confidence.

If you find this project useful, consider giving it a ⭐ on GitHub!

**Built with Python, Deep Learning, and NLP.**

</div>