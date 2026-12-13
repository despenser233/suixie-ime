from pathlib import Path
import argparse
import hashlib
import json
import re
import sys

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed


MODEL_ID = "Qwen/Qwen3.5-0.8B-Base"
MODEL_REVISION = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
MODEL = Path(__file__).resolve().parent / MODEL_ID.split("/")[-1]
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
WEIGHTS_SHA256 = "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c"

TEST_CASES = (
    ("普通文章续写", "城市里的老树记录着街区的变化。沿着河堤向北走，最先映入眼帘的是"),
    ("日常中文续写", "下班路上突然下起了雨，我在小区门口买了一把伞。刚走到楼下，就看见"),
    ("工业技术文本续写", "离心泵启动前，应确认出口阀处于关闭状态，并检查轴承润滑情况。灌泵完成后，"),
)
SAMPLING = {
    "do_sample": True,
    "temperature": 0.8,
    "top_p": 0.9,
    "top_k": 40,
    "repetition_penalty": 1.08,
}
TOKEN_LIMIT = 48


def verify_model_weights():
    index = json.loads((MODEL / "model.safetensors.index.json").read_text(encoding="utf-8"))
    if (MODEL / "model.safetensors").exists() or set(index["weight_map"].values()) != {WEIGHTS}:
        raise ValueError(f"Unexpected safetensors layout in {MODEL}")
    with (MODEL / WEIGHTS).open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"Local weights do not match {MODEL_ID} at {MODEL_REVISION}")


def repetition_stats(token_ids, text):
    trigrams = list(zip(token_ids, token_ids[1:], token_ids[2:]))
    sentences = [
        match.strip()
        for match in re.findall(r"[^。！？!?；;\n]+[。！？!?；;]+", text)
    ]
    repeated_trigrams = len(trigrams) - len(set(trigrams))
    repeated_sentences = len(sentences) - len(set(sentences))
    return {
        "token_trigrams": len(trigrams),
        "repeated_token_trigrams": repeated_trigrams,
        "token_trigram_repetition_rate": repeated_trigrams / len(trigrams) if trigrams else None,
        "complete_sentences": len(sentences),
        "repeated_sentences": repeated_sentences,
        "sentence_repetition_rate": repeated_sentences / len(sentences) if sentences else None,
    }


def main():
    parser = argparse.ArgumentParser(description=f"Generate raw text continuations with {MODEL_ID}")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("prompt", nargs="?", help="Text to continue")
    mode.add_argument("--test", action="store_true", help="Run the three Chinese continuation cases")
    parser.add_argument("--max-new-tokens", type=int, default=TOKEN_LIMIT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log", type=Path, default=MODEL.parent / "qwen-base-continuations.jsonl")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= TOKEN_LIMIT:
        parser.error(f"--max-new-tokens must be between 1 and {TOKEN_LIMIT}")
    if args.prompt == "":
        parser.error("prompt must not be empty")

    verify_model_weights()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Verified {MODEL_ID} ({MODEL_REVISION}); loading {MODEL} on {device}", file=sys.stderr)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        local_files_only=True,
        use_safetensors=True,
    ).to(device).eval()
    eos_id = tokenizer.eos_token_id
    if eos_id is None or eos_id != model.config.get_text_config().eos_token_id:
        raise ValueError("Tokenizer and model do not agree on the Base EOS token")

    @torch.inference_mode()
    def generate(case, prefix):
        set_seed(args.seed)
        inputs = tokenizer(prefix, add_special_tokens=False, return_tensors="pt").to(device)
        output = model.generate(
            **inputs,
            **SAMPLING,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        generated_ids = output[0, inputs.input_ids.shape[1]:].tolist()
        stopped_at_eos = bool(generated_ids and generated_ids[-1] == eos_id)
        continuation_ids = generated_ids[:-1] if stopped_at_eos else generated_ids
        continuation = tokenizer.decode(
            continuation_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        stats = repetition_stats(continuation_ids, continuation)
        result = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "device": device,
            "case": case,
            "prefix": prefix,
            "seed": args.seed,
            "sampling": SAMPLING,
            "max_new_tokens": args.max_new_tokens,
            "eos_token_id": eos_id,
            "stop_reason": "eos" if stopped_at_eos else "token_limit",
            "generated_token_count": len(generated_ids),
            "generated_token_ids": generated_ids,
            "continuation": continuation,
            **stats,
        }
        with args.log.open("a", encoding="utf-8") as log:
            log.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(continuation, flush=True)
        print(
            f"{case}: {len(generated_ids)} tokens, {result['stop_reason']}; "
            f"repeated token trigrams {stats['repeated_token_trigrams']}/{stats['token_trigrams']}, "
            f"repeated sentences {stats['repeated_sentences']}/{stats['complete_sentences']}",
            file=sys.stderr,
        )

    if args.test:
        for case, prefix in TEST_CASES:
            generate(case, prefix)
    elif args.prompt is not None:
        generate("自定义续写", args.prompt)
    else:
        print("Enter a text prefix for continuation; Ctrl+C to exit.", file=sys.stderr)
        try:
            while True:
                print("Prefix> ", end="", flush=True, file=sys.stderr)
                prefix = input()
                if prefix.strip():
                    generate("交互续写", prefix)
        except (KeyboardInterrupt, EOFError):
            print(file=sys.stderr)


if __name__ == "__main__":
    main()
