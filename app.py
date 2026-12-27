import io
import os

import librosa
import streamlit as st
import torch
from gtts import gTTS
from peft import PeftModel
from transformers import (AutoModelForCausalLM, AutoModelForSeq2SeqLM,
                          AutoTokenizer, pipeline)

BASE = "HuggingFaceTB/SmolLM2-360M-Instruct"
ADAPTER = "english-tutor-lora"
GRAMMAR = "vennify/t5-base-grammar-correction"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SYSTEM = ("Your name is Selena. You are a friendly English conversation partner. Use simple English, "
          "reply in 2-4 short sentences, and end with a question.")
TOPICS = ["Free talk", "Introducing myself", "Job interview", "Shopping", "University life"]

st.set_page_config(
    page_title="Selena | English practice",
    page_icon=":material/forum:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading the conversation model...")
def load_chat():
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
    if os.path.isdir(ADAPTER):
        model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload()
    return tok, model.to(DEVICE).eval()


@st.cache_resource(show_spinner="Loading the grammar checker...")
def load_grammar():
    model = AutoModelForSeq2SeqLM.from_pretrained(GRAMMAR).to(DEVICE).eval()
    return AutoTokenizer.from_pretrained(GRAMMAR), model


@st.cache_resource(show_spinner="Loading speech recognition...")
def load_speech():
    return pipeline("automatic-speech-recognition", model="openai/whisper-tiny.en", device=DEVICE)


def chat_reply(messages, topic):
    tok, model = load_chat()
    system = SYSTEM if topic == "Free talk" else f"{SYSTEM} The topic is: {topic}."
    x = tok.apply_chat_template([{"role": "system", "content": system}] + messages[-8:],
                                add_generation_prompt=True, return_tensors="pt",
                                return_dict=True).to(DEVICE)
    with torch.no_grad():
        out = model.generate(**x, max_new_tokens=150 if DEVICE == "cuda" else 60, do_sample=True, temperature=0.7,
                             top_p=0.9, repetition_penalty=1.1,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def correct(text):
    tok, model = load_grammar()
    x = tok("grammar: " + text, return_tensors="pt", truncation=True).to(DEVICE)
    out = model.generate(**x, max_new_tokens=128, num_beams=1)
    return tok.decode(out[0], skip_special_tokens=True)


def speak(text):
    try:
        buf = io.BytesIO()
        gTTS(text, lang="en").write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        st.warning("Could not create audio. Check your internet connection.")
        return None


st.session_state.setdefault("messages", [])
st.session_state.setdefault("turn", 0)
st.session_state.setdefault("topic", TOPICS[0])
st.session_state.setdefault("voice", True)
st.session_state.setdefault("check", DEVICE == "cuda")
st.session_state.setdefault("pending_text", None)

with st.sidebar:
    st.title("Selena")
    st.caption("Your friendly English practice partner")
    st.badge(f"{DEVICE.upper()} ready", icon=":material/check_circle:", color="green")
    st.space("small")
    st.toggle("Read replies aloud", key="voice")
    st.toggle("Show grammar tips", key="check")
    if not os.path.isdir(ADAPTER):
        st.caption("Using the base chat model.")
    if st.button(
        "New conversation",
        icon=":material/refresh:",
        use_container_width=True,
    ):
        st.session_state.messages = []
        st.session_state.turn = 0
        st.session_state.pending_text = None
        st.rerun()

hero_copy, hero_image = st.columns([1.1, 0.9], gap="large", vertical_alignment="center")
with hero_copy:
    st.caption("YOUR PERSONAL ENGLISH PRACTICE SPACE")
    st.title("Speak with more confidence.")
    st.write(
        "Build fluency one conversation at a time. Talk about everyday topics, "
        "get gentle grammar suggestions, and listen to Selena's replies."
    )
    with st.container(horizontal=True):
        st.badge("Conversation practice", icon=":material/forum:", color="blue")
        st.badge("Voice and text", icon=":material/mic:", color="violet")
        st.badge("Grammar support", icon=":material/auto_awesome:", color="green")
with hero_image:
    banner_path = os.path.join("photo", "English Tutor AI_ Practice Smarter.png")
    if os.path.isfile(banner_path):
        st.image(
            banner_path,
            alt="English-Tutor-AI for conversation practice, voice input, grammar correction, and text-to-speech",
            width="stretch",
        )

st.space("small")
with st.container(border=True):
    st.subheader("Set up your practice", icon=":material/tune:")
    st.pills("Choose a conversation topic", TOPICS, key="topic")

if not st.session_state.messages:
    st.subheader("Try a conversation starter", icon=":material/lightbulb:")
    prompt_cols = st.columns(3)
    starters = [
        "Tell Selena about your day",
        "Practise a job interview",
        "Introduce yourself",
    ]
    for col, prompt in zip(prompt_cols, starters):
        with col:
            if st.button(prompt, use_container_width=True):
                st.session_state.pending_text = prompt
                st.rerun()

st.subheader("Your conversation", icon=":material/chat:")
if not st.session_state.messages:
    with st.container(border=True):
        st.write("Hi! I'm Selena. Choose a topic and send me your first message.")
        st.caption("Type your answer below or record it with your microphone.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("tip"):
            st.success(
                f"Suggested improvement: {m['tip']}",
                icon=":material/auto_awesome:",
            )
        if m.get("audio"):
            st.audio(m["audio"], format="audio/mp3")

with st.container(border=True):
    st.subheader("Speak your answer", icon=":material/mic:")
    audio = st.audio_input("Record a voice message", key=f"mic{st.session_state.turn}")
typed = st.chat_input("Write a message to Selena...")

text = st.session_state.pop("pending_text", None) or typed
if audio and not typed and not text:
    with st.spinner("Listening..."):
        wave, _ = librosa.load(io.BytesIO(audio.getvalue()), sr=16000)
        text = load_speech()({"raw": wave, "sampling_rate": 16000},
                             return_timestamps=True)["text"].strip()

if text:
    user = {"role": "user", "content": text}
    if st.session_state.check:
        fixed = correct(text)
        if fixed.strip().lower() != text.strip().lower():
            user["tip"] = fixed
    st.session_state.messages.append(user)
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    with st.spinner("Thinking..."):
        answer = chat_reply(history, st.session_state.topic)
        bot = {"role": "assistant", "content": answer}
        if st.session_state.voice:
            bot["audio"] = speak(answer)
    st.session_state.messages.append(bot)
    st.session_state.turn += 1   # fresh recorder for the next answer
    st.rerun()
