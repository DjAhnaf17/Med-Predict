"""Local text-only MedGemma for development on Apple silicon."""
import argparse
from functools import lru_cache

from backend.config import MEDGEMMA_MODEL_ID, ROOT

MODEL_DIR = ROOT / "models" / "medgemma-mlx-4bit"


def prepare():
    from huggingface_hub import snapshot_download
    from mlx_lm import convert

    if MODEL_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite {MODEL_DIR}")
    snapshot = snapshot_download(MEDGEMMA_MODEL_ID)
    convert(hf_path=snapshot, mlx_path=str(MODEL_DIR), quantize=True, q_bits=4)


@lru_cache(maxsize=1)
def load_local():
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError("Run python -m backend.ml.medgemma --prepare first")
    from mlx_lm import load

    return load(str(MODEL_DIR))


def generate_text(prompt: str, max_tokens: int = 256, *, choices=None) -> str:
    if not prompt.strip() or max_tokens < 1:
        raise ValueError("Provide a nonempty prompt and positive token limit")
    model, tokenizer = load_local()
    from mlx_lm import generate

    tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, return_dict=False
    )
    processors = []
    if choices:
        import mlx.core as mx
        ids = [tokenizer.encode(x, add_special_tokens=False) for x in choices]
        if any(len(x) != 1 for x in ids):
            raise ValueError("Choices must be single tokens")
        allowed = mx.array([x[0] for x in ids])
        def restrict(_, logits):
            mask = mx.full_like(logits, -float("inf"))
            mask[..., allowed] = 0
            return logits + mask
        processors.append(restrict)
        max_tokens = 1
        tokens += tokenizer.encode("<unused94>thought\n<unused95>", add_special_tokens=False)
    output = generate(model, tokenizer, prompt=tokens, max_tokens=max_tokens, verbose=False, logits_processors=processors)
    if "<unused94>" in output and "<unused95>" not in output:
        raise RuntimeError("Generation ended before the final answer")
    return output.rsplit("<unused95>", 1)[-1].strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("prompt", nargs="?", default="Reply with only the word READY.")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    print(generate_text(args.prompt))
