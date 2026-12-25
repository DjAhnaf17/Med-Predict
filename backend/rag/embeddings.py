"""Local MiniLM with attention-mask mean pooling and unit normalization."""
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def encoder():
    path = snapshot_download(MODEL, allow_patterns=["onnx/model.onnx", "tokenizer.json"], local_files_only=True)
    tokenizer = Tokenizer.from_file(f"{path}/tokenizer.json")
    tokenizer.enable_padding()
    tokenizer.enable_truncation(max_length=256)
    session = ort.InferenceSession(f"{path}/onnx/model.onnx", providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed(texts):
    tokenizer, session = encoder()
    tokens = tokenizer.encode_batch(texts)
    ids = np.asarray([t.ids for t in tokens], dtype=np.int64)
    mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
    hidden = session.run(None, {"input_ids": ids, "attention_mask": mask,
                                "token_type_ids": np.zeros_like(ids)})[0]
    pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype("float32")


if __name__ == "__main__":
    print(snapshot_download(MODEL, allow_patterns=["onnx/model.onnx", "tokenizer.json"]))
