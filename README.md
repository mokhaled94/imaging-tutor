# Imaging Tutor

[![CI](https://github.com/mokhaled94/imaging-tutor/actions/workflows/ci.yml/badge.svg)](https://github.com/mokhaled94/imaging-tutor/actions/workflows/ci.yml)

A study tutor that sees, listens and speaks. Upload a DICOM slice or a picture, ask by voice or text, and hear an explanation, or switch to quiz mode and let it test you.

```mermaid
flowchart LR
    I[DICOM or photo] --> P[Apply window, strip metadata]
    V[Voice] --> S[Speech to text]
    P & S & T[Text] --> M[Vision model]
    H[(Session memory)] <--> M
    M --> A[Written answer]
    A --> O[Text to speech]
```

## Run it

```bash
cp .env.example .env    # add a vision model key, plus an OpenAI key for voice
docker compose up --build
```

Open http://localhost:8501. Voice is optional: without an OpenAI key the app works with text and images.

Without Docker:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui,dev]"
set -a; source .env; set +a
uvicorn imaging_tutor.api:app &
streamlit run ui.py
```

## Design notes

- **DICOM is rendered properly.** Stored values are converted to Hounsfield units and the file's own window is applied. `MONOCHROME1` images, where low values are bright, are inverted.
- **Only pixels leave the server.** Every upload is redrawn as a new PNG, which drops DICOM tags and EXIF. Files marked as having text burned into the image are refused.
- **Memory is bounded.** The model gets the last 20 messages and the last 3 images. Older images become a short note, so long sessions do not keep getting more expensive.
- **Failures stay small.** If speech output fails, you still get the written answer. If the model call fails, nothing is saved, so a retry does not repeat your question.

## Tests

```bash
pytest
```

The tests build DICOM files in memory and check windowing, inversion, metadata removal, memory limits and each failure path. Models are replaced by fakes, so no key is needed.

## Limits

- **For study only.** It does not diagnose, and vision models do make mistakes on medical images.
- Many files with burned-in names are not marked as such, so check before uploading.
- Images go to the vision provider, and voice goes to OpenAI. Use public teaching images.
- Sessions live in memory, so run one worker. There is no login, so keep it on localhost.

MIT licensed.
