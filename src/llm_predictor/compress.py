import argparse
import gzip, time, lzss
import struct
import sys
from functools import cache
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np

# Models for usage:
# google/gemma-4-E2B
# gpt2

MODEL_ID = "gpt2"
CTX = 128
HEADER = struct.Struct("<II")


@cache
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.model_max_length = 1 << 30
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(
        device
    )
    model.eval()
    return tok, model


def quantize(probs):
    M = 1 << 24
    p = probs.cpu().numpy()
    f = np.maximum((p * M).astype(np.int32), 1)
    f[p.argmax()] += M - int(f.sum(dtype=np.int64))
    cdf = np.zeros_like(f)
    np.cumsum(f[:-1], out=cdf[1:])
    return f, cdf, M


@torch.no_grad()
def model_encoder(data):
    if not data:
        return [], 0, 0

    tok, model = load_model()
    text = data.decode("latin-1") if isinstance(data, bytes) else data
    input_ids = tok(text, return_tensors="pt")["input_ids"].to(model.device)
    seq_len = input_ids.shape[1]
    L = 1 << 31
    X = L
    out = []
    B = 1 << 32

    total = seq_len - 1
    t0 = time.perf_counter()
    for step, token_i in enumerate(reversed(range(total)), 1):
        logits = model(input_ids[:, max(0, token_i + 1 - CTX) : token_i + 1]).logits[
            0, -1, :
        ]
        probs = F.softmax(logits.float(), dim=-1)
        f, cdf, M = quantize(probs)
        real_i = int(input_ids[0][token_i + 1])
        fs = int(f[real_i])

        x_max = (L // M) * B * fs
        while X >= x_max:
            out.append(X & (B - 1))
            X >>= 32
        X = M * (X // fs) + (X % fs) + int(cdf[real_i])

        if step % 500 == 0 or step == total:
            print(
                f"  encode {100 * step / total:5.1f}%  {step}/{total}  ({step / (time.perf_counter() - t0):.0f} tok/s)",
                flush=True,
            )
    out.append(X & (B - 1))
    X >>= 32
    out.append(X & (B - 1))
    X >>= 32
    return out, int(input_ids[0][0]), seq_len - 1


@torch.no_grad()
def model_decompress(bit_stream, first_id, n):
    if not bit_stream:
        return b""

    tok, model = load_model()
    L = 1 << 31
    B = 1 << 32
    pos = len(bit_stream)

    def pop():
        nonlocal pos
        pos -= 1
        return bit_stream[pos]

    X = pop()
    X = (X << 32) | pop()

    ids = [first_id]
    t0 = time.perf_counter()
    for step in range(1, n + 1):
        inp = torch.tensor([ids[-CTX:]]).to(model.device)
        logits = model(inp).logits[0, -1, :]
        probs = F.softmax(logits.float(), dim=-1)
        f, cdf, M = quantize(probs)
        slot = X % M
        s = int(np.searchsorted(cdf, slot, side="right")) - 1
        X = int(f[s]) * (X // M) + slot - int(cdf[s])
        while X < L:
            X = (X << 32) | pop()
        ids.append(s)
        if step % 500 == 0 or step == n:
            print(
                f"  decode {100 * step / n:5.1f}%  {step}/{n}  ({step / (time.perf_counter() - t0):.0f} tok/s)",
                file=sys.stderr,
                flush=True,
            )
    text = tok.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    return text.encode("latin-1")


def basic_codecs(data):
    codecs = {
        "lz77": (lzss.compress, lzss.decompress),
        "gzip": (gzip.compress, gzip.decompress),
    }

    for name, (comp, decomp) in codecs.items():
        c = comp(data)
        ok = decomp(c) == data
        print(f"{name}, ratio={len(data) / len(c):.3f}  ok={ok}")


def main():
    parser = argparse.ArgumentParser(
        description=f"Encode or decode a file with {MODEL_ID}."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--encode", metavar="FILE", help="write the encoded bits to FILE")
    mode.add_argument(
        "--decode", metavar="FILE", help="decode bits from FILE to standard output"
    )
    parser.add_argument("--input", metavar="FILE", help="input file to encode")
    args = parser.parse_args()

    if args.decode is not None:
        if args.input is not None:
            parser.error("--input can only be used with --encode")

        with open(args.decode, "rb") as f:
            encoded = f.read()

        # Older packed files have a zero high byte in the first token ID.
        if encoded[3:4] != b"\0":
            bit_text = b"".join(encoded.split())
            if len(bit_text) % 32 or bit_text.translate(None, b"01"):
                parser.error("encoded bits must be 0s and 1s in groups of 32")
            bits = np.frombuffer(bit_text, dtype=np.uint8) - ord("0")
            encoded = np.packbits(bits).tobytes()

        if len(encoded) < HEADER.size or len(encoded) % 4:
            parser.error("invalid encoded file size")
        first_id, n = HEADER.unpack_from(encoded)
        words = (len(encoded) - HEADER.size) // 4
        if words == 1 or (words == 0 and (first_id or n)):
            parser.error("invalid encoded file")

        out = struct.unpack_from(f"<{words}I", encoded, HEADER.size)
        decoded = model_decompress(out, first_id, n)

        sys.stdout.buffer.write(decoded)
        print()

        return

    if args.input is None:
        parser.error("--encode requires --input")

    with open(args.input, "rb") as f:
        data = f.read()

    print(
        f"input    : {len(data)} bytes, head={data[:48].hex()}{'...' if len(data) > 48 else ''}"
    )
    if data:
        basic_codecs(data)
    out, first_id, n = model_encoder(data)

    packed = HEADER.pack(first_id, n) + struct.pack(f"<{len(out)}I", *out)
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))
    encoded = (bits + ord("0")).tobytes()
    with open(args.encode, "wb") as f:
        f.write(encoded)

    comp_bytes = len(packed)
    print(f"\noriginal : {len(data)} bytes")
    print(
        f"encoded  : {bits.size} bits ({comp_bytes} packed bytes), ratio={len(data) / comp_bytes:.3f}"
    )


if __name__ == "__main__":
    main()
