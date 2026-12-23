import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from imaging_tutor.api import app, get_speech, get_store, get_tutor
from imaging_tutor.images import ImageError, to_clean_png
from imaging_tutor.tutor import SessionStore, Tutor


def make_dicom(**overrides) -> bytes:
    """A 4 x 4 CT slice in Hounsfield units -1000, 0, 40 and 1000, one value per row."""
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName = "Secret^Person"
    ds.Rows = ds.Columns = 4
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit, ds.PixelRepresentation = 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.WindowCenter, ds.WindowWidth = 40, 400
    hu = np.repeat([[-1000], [0], [40], [1000]], 4, axis=1)
    ds.PixelData = (hu + 1024).astype(np.uint16).tobytes()
    for key, value in overrides.items():
        setattr(ds, key, value)
    out = io.BytesIO()
    ds.save_as(out, enforce_file_format=True)
    return out.getvalue()


def pixels(png: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(png)))


class FakeModel:
    def __init__(self):
        self.seen, self.fail = [], False

    def invoke(self, messages):
        if self.fail:
            raise TimeoutError
        self.seen.append(messages)
        return AIMessage(f"Answer {len(self.seen)}")


class FakeSpeech:
    broken = False

    def transcribe(self, audio, filename):
        return "What is this bright area?"

    def speak(self, text):
        if self.broken:
            raise TimeoutError
        return b"mp3:" + text.encode()


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def speech():
    return FakeSpeech()


@pytest.fixture
def client(model, speech):
    store, tutor = SessionStore(5), Tutor(model, max_messages=6, max_images=2)
    app.dependency_overrides = {
        get_store: lambda: store,
        get_tutor: lambda: tutor,
        get_speech: lambda: speech,
    }
    yield TestClient(app)
    app.dependency_overrides = {}


@pytest.fixture
def turns(client):
    return f"/sessions/{client.post('/sessions').json()['session_id']}/turns"


def image_parts(messages):
    return [
        p
        for m in messages
        if isinstance(m.content, list)
        for p in m.content
        if p["type"] == "image"
    ]


def test_dicom_window_is_applied():
    rows = pixels(to_clean_png(make_dicom()))[:, 0]
    assert rows[0] == 0 and rows[3] == 255  # outside the window on either side
    assert 95 < rows[1] < 110 and 120 < rows[2] < 135


def test_monochrome1_is_inverted():
    normal = pixels(to_clean_png(make_dicom())).astype(int)
    inverted = pixels(to_clean_png(make_dicom(PhotometricInterpretation="MONOCHROME1")))
    assert np.abs(255 - normal - inverted).max() <= 1


def test_no_metadata_survives():
    assert b"Secret" not in to_clean_png(make_dicom())
    photo, exif = io.BytesIO(), Image.Exif()
    exif[0x010E] = "Secret name"
    Image.new("RGB", (8, 8)).save(photo, "JPEG", exif=exif)
    assert b"Secret" in photo.getvalue()
    assert b"Secret" not in to_clean_png(photo.getvalue())


def test_burned_in_text_and_junk_are_refused():
    with pytest.raises(ImageError, match="burned"):
        to_clean_png(make_dicom(BurnedInAnnotation="YES"))
    with pytest.raises(ImageError):
        to_clean_png(b"not an image")


def test_image_voice_and_spoken_answer(client, turns, model):
    body = client.post(
        turns,
        data={"speak": "true"},
        files={"image": ("slice.dcm", make_dicom()), "audio": ("q.wav", b"RIFF")},
    ).json()
    assert body["question"] == "What is this bright area?"
    assert base64.b64decode(body["audio_mp3_base64"]) == b"mp3:Answer 1"
    assert len(image_parts(model.seen[0])) == 1


def test_follow_up_remembers_the_image(client, turns, model):
    client.post(turns, files={"image": ("slice.dcm", make_dicom())})
    client.post(turns, data={"text": "And the dark part?"})
    assert len(image_parts(model.seen[1])) == 1
    assert model.seen[1][2].text == "Answer 1"


def test_history_and_images_are_bounded(client, turns, model):
    for _ in range(6):
        client.post(turns, files={"image": ("slice.dcm", make_dicom())})
    last = model.seen[-1]
    assert len(last) <= 7 and last[1].type == "human"
    assert len(image_parts(last)) == 2


def test_failed_model_call_can_be_retried(client, turns, model):
    model.fail = True
    assert client.post(turns, data={"text": "Hi"}).status_code == 502
    model.fail = False
    client.post(turns, data={"text": "Hi"})
    assert len(model.seen[0]) == 2  # system prompt and one question, no duplicate


def test_broken_speech_still_returns_text(client, turns, speech):
    speech.broken = True
    body = client.post(turns, data={"text": "Hi", "speak": "true"}).json()
    assert body["answer"] and body["warning"] and body["audio_mp3_base64"] is None


def test_quiz_mode_and_bad_requests(client, turns, model):
    client.post(turns, data={"text": "Go", "mode": "quiz"})
    assert "Quiz the student" in model.seen[0][0].text
    assert client.post(turns).status_code == 422
    assert client.post(turns, files={"audio": ("q.exe", b"x")}).status_code == 415
    assert client.post("/sessions/nope/turns", data={"text": "Hi"}).status_code == 404


def test_speech_off_without_a_key(client, turns):
    app.dependency_overrides[get_speech] = lambda: None
    assert client.post(turns, data={"text": "Hi", "speak": "true"}).status_code == 503
    assert client.post(turns, data={"text": "Hi"}).status_code == 200


def test_oldest_session_is_dropped():
    store = SessionStore(2)
    a, b = store.create(), store.create()
    store.get(a)
    store.create()
    assert store.get(b) is None and store.get(a)
