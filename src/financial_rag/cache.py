from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)


def make_key(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class JsonCache(Generic[ModelT]):
    def __init__(self, directory: Path, model: type[ModelT]) -> None:
        self.directory = directory
        self.model = model
        directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> ModelT | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return self.model.model_validate_json(path.read_text(encoding="utf-8"))
        except ValidationError:
            logger.warning("Ignoring invalid cache entry %s", path.name)
            return None

    def put(self, key: str, value: ModelT) -> None:
        self._path(key).write_text(value.model_dump_json(), encoding="utf-8")
