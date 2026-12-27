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
SYSTEM = ("You are a friendly English conversation partner. Use simple English, "
          "reply in 1-3 short sentences, and end with a question.")
TOPICS = ["Free talk", "Introducing myself", "Job interview", "Shopping", "University life"]

st.set_page_config(page_title="English speaking practice", page_icon="💬")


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
        out = model.generate(**x, max_new_tokens=50, do_sample=True, temperature=0.7,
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


# Load once at startup so the first answer is not delayed
load_chat()
load_grammar()
load_speech()

st.title("English speaking practice")
st.caption("Speak or type. Mistakes are fine, that is how you learn.")

with st.sidebar:
    topic = st.selectbox("Topic", TOPICS)
    voice = st.toggle("Read replies aloud", value=True)
    check = st.toggle("Show grammar tips", value=True)
    st.caption(f"Running on: {DEVICE.upper()}")
    if st.button("Start a new conversation"):
        st.session_state.messages = []
    if not os.path.isdir(ADAPTER):
        st.info("Trained adapter not found, so the base model is being used.")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("turn", 0)

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("tip"):
            st.info(f"Better: {m['tip']}")
        if m.get("audio"):
            st.audio(m["audio"], format="audio/mp3")

audio = st.audio_input("Record your answer", key=f"mic{st.session_state.turn}")
typed = st.chat_input("Or type here")

text = typed
if audio and not typed:
    with st.spinner("Listening..."):
        wave, _ = librosa.load(io.BytesIO(audio.getvalue()), sr=16000)
        text = load_speech()({"raw": wave, "sampling_rate": 16000},
                             return_timestamps=True)["text"].strip()

if text:
    user = {"role": "user", "content": text}
    if check:
        fixed = correct(text)
        if fixed.strip().lower() != text.strip().lower():
            user["tip"] = fixed
    st.session_state.messages.append(user)
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    with st.spinner("Thinking..."):
        answer = chat_reply(history, topic)
        bot = {"role": "assistant", "content": answer}
        if voice:
            bot["audio"] = speak(answer)
    st.session_state.messages.append(bot)
    st.session_state.turn += 1   # fresh recorder for the next answer
    st.rerun()
