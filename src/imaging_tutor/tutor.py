"""Conversation state, and the call to the vision model."""

import base64
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

Mode = Literal["explain", "quiz"]

SYSTEM = """You are a patient tutor for students of medical imaging. Teach from the image and
the conversation: modality, plane, visible anatomy, contrast, artefacts and image physics.

- Say what you can and cannot tell from a single image. Never guess with false confidence.
- This is for study only. Do not diagnose, rate severity or advise on a real person's care.
  If someone asks about their own scan, say kindly that their doctor or radiologist should.
- Your reply may be read aloud: use short plain sentences, with no markdown, tables or lists."""

MODES = {
    "explain": "Answer the question, then add one thing worth noticing.",
    "quiz": "Quiz the student. If they just answered, say whether it was right and why. "
    "Then ask exactly one new question and wait.",
}


@dataclass(frozen=True)
class Turn:
    role: Literal["student", "tutor"]
    text: str
    png: bytes | None = None


@dataclass
class Session:
    turns: list[Turn] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    """Sessions in memory. The least recently used one goes when the store is full."""

    def __init__(self, limit: int):
        self.limit = limit
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def create(self) -> str:
        with self._lock:
            session_id = str(uuid.uuid4())
            self._sessions[session_id] = Session()
            while len(self._sessions) > self.limit:
                self._sessions.popitem(last=False)
            return session_id

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            if session_id in self._sessions:
                self._sessions.move_to_end(session_id)
            return self._sessions.get(session_id)

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


def build_messages(turns: list[Turn], mode: Mode, max_images: int) -> list[BaseMessage]:
    """Send recent images in full. Replace older ones by a note, which keeps cost bounded."""
    with_image = [i for i, t in enumerate(turns) if t.png]
    keep = set(with_image[-max_images:])
    messages: list[BaseMessage] = [SystemMessage(f"{SYSTEM}\n\n{MODES[mode]}")]
    for i, turn in enumerate(turns):
        if turn.role == "tutor":
            messages.append(AIMessage(turn.text))
            continue
        content: list[str | dict] = []
        if i in keep:
            data = base64.b64encode(turn.png).decode()
            content.append({"type": "image", "base64": data, "mime_type": "image/png"})
        elif turn.png:
            content.append({"type": "text", "text": "(An earlier image was here.)"})
        content.append({"type": "text", "text": turn.text})
        messages.append(HumanMessage(content))
    return messages


class Tutor:
    def __init__(self, llm: BaseChatModel, max_messages: int, max_images: int):
        self.llm = llm
        self.max_messages = max_messages
        self.max_images = max_images

    def reply(self, session: Session, text: str, png: bytes | None, mode: Mode) -> str:
        with session.lock:
            turns = [*session.turns, Turn("student", text, png)][-self.max_messages :]
            while turns[0].role == "tutor":  # a conversation has to open with the student
                turns.pop(0)
            answer = self.llm.invoke(build_messages(turns, mode, self.max_images)).text.strip()
            if not answer:
                raise RuntimeError("empty reply")
            # Saved only on success, so a failed call can simply be retried.
            session.turns = [*turns, Turn("tutor", answer)]
            return answer
