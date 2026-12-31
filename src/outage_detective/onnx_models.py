import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from tokenizers import CompiledTokenizer, Padding, Tokenizer, Truncation

from .corpus.download import extract, fetch

Floats = NDArray[np.float32]


@dataclass(frozen=True)
class ModelFiles:
    name: str
    # (url, sha256). Either the archive, or model and tokenizer.
    archive: tuple[str, str] | None = None
    model: tuple[str, str] | None = None
    tokenizer: tuple[str, str] | None = None

    def ensure(self, cache_dir: Path) -> tuple[Path, Path]:
        folder = cache_dir / "models" / self.name
        if self.archive:
            url, sha256 = self.archive
            if not folder.exists():
                archive = fetch(url, folder.with_suffix(".tar.gz"), sha256)
                extract(archive, folder)
                archive.unlink()
            return folder / "onnx" / "model.onnx", folder / "onnx" / "tokenizer.json"
        if not self.model or not self.tokenizer:
            raise ValueError(f"{self.name} has no files")
        return (
            fetch(self.model[0], folder / "model.onnx", self.model[1]),
            fetch(self.tokenizer[0], folder / "tokenizer.json", self.tokenizer[1]),
        )


def hugging_face(repo: str, commit: str, model_sha256: str, tokenizer_sha256: str) -> ModelFiles:
    base = f"https://huggingface.co/{repo}/resolve/{commit}"
    return ModelFiles(
        repo.split("/")[1],
        model=(f"{base}/onnx/model.onnx", model_sha256),
        tokenizer=(f"{base}/tokenizer.json", tokenizer_sha256),
    )


class OnnxModel:
    def __init__(self, files: ModelFiles, cache_dir: Path, max_tokens: int) -> None:
        self._files = files
        self._cache_dir = cache_dir
        self._max_tokens = max_tokens

    @cached_property
    def _loaded(self) -> tuple[ort.InferenceSession, CompiledTokenizer, set[str]]:
        model_path, tokenizer_path = self._files.ensure(self._cache_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = os.cpu_count() or 1
        session = ort.InferenceSession(str(model_path), options, ["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.truncation = Truncation(self._max_tokens)
        tokenizer.padding = Padding()
        return session, tokenizer.compile(), {i.name for i in session.get_inputs()}

    def run(self, batch: list[str] | list[tuple[str, str]]) -> tuple[Floats, NDArray[np.int64]]:
        """Returns the first output and the attention mask."""
        session, tokenizer, names = self._loaded
        encoded = tokenizer.encode_batch(batch)
        inputs = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        output = session.run(None, {k: v for k, v in inputs.items() if k in names})[0]
        return np.asarray(output, dtype=np.float32), inputs["attention_mask"]
