"""
mini_gpt.py - a small character-level GPT you can train on your own text.

Based on Andrej Karpathy's "Let's build GPT: from scratch, in code" (nanoGPT-style).

    python mini_gpt.py train --data mytext.txt        # train on your own text
    python mini_gpt.py train                          # train on tiny Shakespeare (auto-download)
    python mini_gpt.py generate --prompt "Once upon"  # write text from the trained model
    python mini_gpt.py chat                           # interactive: type a prompt, get a continuation
"""
import argparse
import os
import sys
import urllib.request
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Config:
    vocab_size: int = 0
    block_size: int = 256   # context length (characters)
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2


# ---------------- model ----------------
class CausalSelfAttention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        assert c.n_embd % c.n_head == 0
        self.n_head = c.n_head
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)
        self.proj = nn.Linear(c.n_embd, c.n_embd)
        self.drop = nn.Dropout(c.dropout)
        self.p = c.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        return self.drop(self.proj(y.transpose(1, 2).contiguous().view(B, T, C)))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.n_embd), nn.LayerNorm(c.n_embd)
        self.attn = CausalSelfAttention(c)
        self.mlp = nn.Sequential(
            nn.Linear(c.n_embd, 4 * c.n_embd), nn.GELU(),
            nn.Linear(4 * c.n_embd, c.n_embd), nn.Dropout(c.dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.n_embd)
        self.pos_emb = nn.Embedding(c.block_size, c.n_embd)
        self.blocks = nn.Sequential(*[Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.lm_head = nn.Linear(c.n_embd, c.vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        logits = self.lm_head(self.ln_f(self.blocks(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.c.block_size:])
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
        return idx


# ---------------- helpers ----------------
def load_text(path):
    if path is None:
        path = "input.txt"
        if not os.path.exists(path):
            print("No --data given; downloading tiny Shakespeare...")
            try:
                urllib.request.urlretrieve(SHAKESPEARE_URL, path)
            except Exception as e:
                sys.exit(f"Download failed ({e}). Pass your own text file with --data yourfile.txt")
    if not os.path.exists(path):
        sys.exit(f"File not found: {path}")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    if len(text) < 1000:
        sys.exit("Training text is too short (need at least ~1,000 characters; 100k+ works much better).")
    return text


def load_model(path, device):
    if not os.path.exists(path):
        sys.exit(f"No model at {path}. Train one first:  python mini_gpt.py train --data yourtext.txt")
    ck = torch.load(path, map_location=device, weights_only=False)
    model = GPT(Config(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["chars"]


def complete(model, chars, prompt, tokens, temperature, top_k, device):
    stoi = {c: i for i, c in enumerate(chars)}
    ids = [stoi[c] for c in prompt if c in stoi]
    if prompt and len(ids) < len(prompt):
        print("(note: some prompt characters weren't in the training text and were skipped)")
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, tokens, temperature, top_k)[0].tolist()
    text = "".join(chars[i] for i in out)
    return text if prompt else text[1:]


# ---------------- commands ----------------
def cmd_train(a):
    device = pick_device()
    text = load_text(a.data)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    if a.size == "auto":
        a.size = "base" if device != "cpu" else "small"
    if a.size == "small":   # trains in minutes on a laptop CPU
        cfg = Config(block_size=128, n_embd=192, n_head=6, n_layer=4, dropout=0.1)
        batch, iters = 32, 3000
    else:                   # needs a GPU (or Apple Silicon) to be pleasant
        cfg = Config(block_size=256, n_embd=384, n_head=6, n_layer=6, dropout=0.2)
        batch, iters = 64, 5000
    cfg.vocab_size = len(chars)
    iters = a.iters or iters
    cfg.block_size = min(cfg.block_size, len(data) // 4)

    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}
    if len(splits["val"]) <= cfg.block_size + 1:
        splits["val"] = splits["train"]

    def get_batch(split):
        d = splits[split]
        ix = torch.randint(len(d) - cfg.block_size - 1, (batch,))
        x = torch.stack([d[i:i + cfg.block_size] for i in ix])
        y = torch.stack([d[i + 1:i + cfg.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    model = GPT(cfg).to(device)
    if a.resume and os.path.exists(a.out):
        model.load_state_dict(torch.load(a.out, map_location=device, weights_only=False)["model"])
        print(f"Resuming from {a.out}")
    print(f"{len(text):,} chars | vocab {len(chars)} | {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params | "
          f"{a.size} model | {device} | {iters} steps")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    @torch.no_grad()
    def evaluate():
        model.eval()
        res = {}
        for s in splits:
            res[s] = sum(model(*get_batch(s))[1].item() for _ in range(20)) / 20
        model.train()
        return res

    def save():
        torch.save({"model": model.state_dict(), "config": asdict(cfg), "chars": chars}, a.out)

    model.train()
    try:
        for it in range(iters):
            if it % max(iters // 10, 1) == 0 or it == iters - 1:
                r = evaluate()
                print(f"step {it:5d}/{iters}  train loss {r['train']:.3f}  val loss {r['val']:.3f}")
            _, loss = model(*get_batch("train"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    except KeyboardInterrupt:
        print("\nInterrupted - saving what we have.")
    save()
    print(f"\nSaved model to {a.out}\n--- sample ---")
    model.eval()
    print(complete(model, chars, "", 300, 0.8, 40, device))
    print("--------------\nTry:  python mini_gpt.py chat")


def cmd_generate(a):
    device = pick_device()
    model, chars = load_model(a.model, device)
    print(complete(model, chars, a.prompt, a.tokens, a.temperature, a.top_k, device))


def cmd_chat(a):
    device = pick_device()
    model, chars = load_model(a.model, device)
    print("Type a starting phrase and press Enter. The model continues it. Empty line or Ctrl+C to quit.")
    while True:
        try:
            p = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not p.strip():
            break
        print(complete(model, chars, p, a.tokens, a.temperature, a.top_k, device))


def main():
    ap = argparse.ArgumentParser(description="Train and run a small character-level GPT.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train a model on a text file")
    t.add_argument("--data", help="path to a .txt file (default: tiny Shakespeare)")
    t.add_argument("--out", default="mini_gpt.pt", help="where to save the model")
    t.add_argument("--size", choices=["auto", "small", "base"], default="auto")
    t.add_argument("--iters", type=int, help="training steps (default depends on --size)")
    t.add_argument("--resume", action="store_true", help="continue training from --out")
    t.set_defaults(fn=cmd_train)

    for name, fn, h in (("generate", cmd_generate, "generate text"), ("chat", cmd_chat, "interactive prompt loop")):
        g = sub.add_parser(name, help=h)
        g.add_argument("--model", default="mini_gpt.pt")
        g.add_argument("--tokens", type=int, default=400, help="characters to generate")
        g.add_argument("--temperature", type=float, default=0.8, help="lower = safer, higher = wilder")
        g.add_argument("--top-k", dest="top_k", type=int, default=40)
        if name == "generate":
            g.add_argument("--prompt", default="")
        g.set_defaults(fn=fn)

    a = ap.parse_args()
    torch.manual_seed(1337)
    a.fn(a)


if __name__ == "__main__":
    main()
