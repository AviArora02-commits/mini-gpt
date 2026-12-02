# mini-gpt

A small character-level GPT that you train on **your own text**. One file, one dependency (PyTorch).
Based on Andrej Karpathy's [Let's build GPT: from scratch, in code](https://www.youtube.com/watch?v=kCc8FmEb1nY).

## Quick start

```bash
git clone https://github.com/AviArora02-commits/mini-gpt.git
cd mini-gpt
pip install -r requirements.txt

python mini_gpt.py train --data mytext.txt   # train on your own text
python mini_gpt.py chat                      # type a phrase, the model continues it
```

No text file handy? `python mini_gpt.py train` downloads tiny Shakespeare and trains on that.

## Commands

| Command | What it does |
|---|---|
| `train --data FILE` | Trains a model and saves it to `mini_gpt.pt`. Options: `--size small\|base`, `--iters N`, `--out PATH`, `--resume` |
| `generate --prompt "..."` | Prints a continuation. Options: `--tokens`, `--temperature`, `--top-k` |
| `chat` | Interactive prompt loop |

## Tips

- **Your data decides what the model learns.** Use 100 KB or more of plain text: notes, transcripts, code, chat logs. A YouTube transcript works. Paste it into a `.txt` file.
- **CPU or GPU:** it picks automatically. On CPU it uses a smaller model (a few minutes). On a GPU or Apple Silicon it uses the larger one.
- **Output looks like gibberish?** Train longer (`--iters 10000`), use more text, or lower `--temperature` to 0.6.
- This is a tiny model for learning how GPTs work. It imitates style; it does not know facts or follow instructions.

## How it works

Token + position embeddings, N transformer blocks (causal multi-head self-attention + MLP, with residuals and LayerNorm), then a linear layer that predicts the next character. See `mini_gpt.py`, about 200 lines.
