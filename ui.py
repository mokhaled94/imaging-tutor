import base64
import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
client = httpx.Client(base_url=API, timeout=180)

st.set_page_config(page_title="Imaging tutor")
st.title("Imaging tutor")
st.caption("For study only, not for diagnosis. Do not upload images that identify a patient.")
state = st.session_state


def show(turn: dict, autoplay: bool = False) -> None:
    with st.chat_message("user"):
        if turn["image_png_base64"]:
            st.image(base64.b64decode(turn["image_png_base64"]), width=360)
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["audio_mp3_base64"]:
            st.audio(base64.b64decode(turn["audio_mp3_base64"]), "audio/mp3", autoplay=autoplay)
        if turn["warning"]:
            st.warning(turn["warning"])


try:
    if "session" not in state:
        state.session = client.post("/sessions").raise_for_status().json()
        state.turns, state.fresh = [], False
    speech = state.session["speech_available"]

    with st.sidebar:
        quiz = st.toggle("Quiz me")
        speak = st.toggle("Read answers aloud", value=speech, disabled=not speech)
        if not speech:
            st.caption("Set TUTOR_OPENAI_API_KEY to turn on voice.")
        if st.button("New session"):
            client.delete(f"/sessions/{state.session['session_id']}")
            del state["session"]
            st.rerun()

    for i, turn in enumerate(state.turns):
        show(turn, autoplay=state.fresh and i == len(state.turns) - 1)
    state.fresh = False

    with st.form("ask", clear_on_submit=True):
        image = st.file_uploader("Image", ["dcm", "png", "jpg", "jpeg", "webp"])
        audio = st.audio_input("Ask by voice") if speech else None
        text = st.text_input("Or type a question")
        sent = st.form_submit_button("Ask")

    if sent:
        files = {}
        if image:
            files["image"] = (image.name, image.getvalue())
        if audio:
            files["audio"] = ("question.wav", audio.getvalue())
        with st.spinner("Looking and thinking"):
            r = client.post(
                f"/sessions/{state.session['session_id']}/turns",
                data={"text": text, "mode": "quiz" if quiz else "explain", "speak": speak},
                files=files or None,
            )
        if r.is_success:
            state.turns.append(r.json())
            state.fresh = True
            st.rerun()
        elif r.status_code == 404:
            del state["session"]
            st.warning("The session expired. Ask again to start a new one.")
        else:
            detail = r.json().get("detail")
            st.error(detail if isinstance(detail, str) else "That request was not valid.")
except httpx.HTTPError:
    st.error(f"Cannot reach the API at {API}. Start it with: uvicorn imaging_tutor.api:app")
