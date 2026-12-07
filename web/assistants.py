"""Persist named assistants and derive their local storage paths."""

import json
import threading
import uuid
from pathlib import Path

from atomic_file import atomic_writer

DEFAULT_ASSISTANT = "default"
DEFAULT_NAME = "原有资料"


class AssistantCatalog:
    def __init__(self, root: Path):
        self.root = root

    def read(self) -> dict[str, str]:
        path = self.root / "assistants.json"
        if not path.exists():
            return {DEFAULT_ASSISTANT: DEFAULT_NAME}
        return {DEFAULT_ASSISTANT: DEFAULT_NAME, **json.loads(path.read_text(encoding="utf-8"))}

    def save(self, assistant_id: str | None, name: str) -> str:
        assistants = self.read()
        if assistant_id is not None and assistant_id not in assistants:
            raise KeyError(assistant_id)
        if any(key != assistant_id and title.casefold() == name.casefold() for key, title in assistants.items()):
            raise ValueError("已有同名的学习助手")
        assistant_id = assistant_id or uuid.uuid4().hex
        assistants[assistant_id] = name
        self.root.mkdir(parents=True, exist_ok=True)
        with atomic_writer(self.root / "assistants.json", "w", encoding="utf-8") as output:
            json.dump(assistants, output, ensure_ascii=False, indent=2)
        return assistant_id


class AssistantSession:
    def __init__(self, assistant_id: str = DEFAULT_ASSISTANT):
        self.assistant_id = assistant_id
        self.agent = None
        self.kb_lock = threading.Lock()
        self.files_lock = threading.Lock()
        self.previous_raw: Path | None = None
        self.active_job_id: str | None = None

    def storage(self, default_raw: Path) -> Path | None:
        if self.assistant_id == DEFAULT_ASSISTANT:
            return None
        return default_raw.parent / "assistants" / self.assistant_id

    def raw_root(self, default_raw: Path) -> Path:
        storage = self.storage(default_raw)
        return storage / "raw" if storage else default_raw

    def index_dir(self, default_raw: Path) -> str | None:
        storage = self.storage(default_raw)
        return str(storage / "chroma") if storage else None
