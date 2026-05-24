from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from funasr import AutoModel


class ParaformerZH:
    DEFAULT_REPO_ID = "funasr/paraformer-zh"
    DEFAULT_MIRROR = "https://hf-mirror.com"

    def __init__(
        self,
        *,
        device: str = "cuda",
        disable_update: bool = True,
    ) -> None:
        self.model_dir: Path | None = None
        self.device = device
        self.disable_update = bool(disable_update)
        self._model = None

    def download_model(
        self,
        *,
        repo_id: str = DEFAULT_REPO_ID,
        endpoint: str | None = None,
        force_download: bool = False,
    ) -> Path:
        resolved_endpoint = endpoint or os.environ.get("HF_ENDPOINT") or self.DEFAULT_MIRROR
        self.model_dir = Path(snapshot_download(
            repo_id=repo_id,
            endpoint=resolved_endpoint,
            force_download=force_download,
            resume_download=not force_download,
        ))
        return self.model_dir

    def transcribe(self, audio: str | os.PathLike[str] | bytes) -> str:
        if self._model is None:
            self.download_model()
            self._model = AutoModel(
                model=str(self.model_dir),
                device=self.device,
                disable_update=self.disable_update,
            )
        result = self._model.generate(input=audio)
        return "".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in result).strip()
