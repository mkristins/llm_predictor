import os
import gzip, time, lzss
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np

# Models for usage:
# google/gemma-4-E2B
# gpt2

MODEL_ID = "gpt2"
CTX = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.model_max_length = 1 << 30 
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16).to(DEVICE)
model.eval()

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
        logits = model(input_ids[:, max(0, token_i + 1 - CTX):token_i + 1]).logits[0, -1, :]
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
            print(f"  encode {100 * step / total:5.1f}%  {step}/{total}  ({step / (time.perf_counter() - t0):.0f} tok/s)", flush=True)
    out.append(X & (B - 1)) 
    X >>= 32
    out.append(X & (B - 1))
    X >>= 32
    return out, int(input_ids[0][0]), seq_len - 1

@torch.no_grad()
def model_decompress(bit_stream, first_id, n):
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
            print(f"  decode {100 * step / n:5.1f}%  {step}/{n}  ({step / (time.perf_counter() - t0):.0f} tok/s)", flush=True)
    text = tok.decode(ids, skip_special_tokens=True) 
    return text.encode("latin-1")

def basic_codecs(data):
    codecs = {"lz77": (lzss.compress, lzss.decompress),
              "gzip": (gzip.compress, gzip.decompress)}

    for name, (comp, decomp) in codecs.items():
        c = comp(data)
        ok = decomp(c) == data
        print(f"{name}, ratio={len(data) / len(c):.3f}  ok={ok}")

if __name__ == "__main__":
    with open("data/hand/lecture.html", "rb") as f:
        data = f.read()

    
    print(f"input    : {len(data)} bytes, head={data[:48].hex()}{'...' if len(data) > 48 else ''}")
    basic_codecs(data)
    out, first_id, n = model_encoder(data)

    comp_bytes = len(out) * 4
    print(f"\noriginal : {len(data)} bytes")
    print(f"encoded  : {len(out)} words ({comp_bytes} bytes), ratio={len(data) / comp_bytes:.3f}")

    decoded = model_decompress(out, first_id, n)   # returns bytes now
    print(f"match    : {decoded == data}")

