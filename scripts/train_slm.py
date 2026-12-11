"""Fine-tune a small language model as the brief parser (LoRA, supervised).

    python scripts/make_slm_data.py                      # once: data/slm/*.jsonl
    python scripts/train_slm.py --out checkpoints/slm    # ~10-20 min on an 8 GB GPU (0.5B)
    python scripts/train_slm.py --base Qwen/Qwen2.5-1.5B-Instruct --out checkpoints/slm_1p5b --batch_size 8

The loss is computed on the answer (JSON) tokens only; the prompt is the
short SLM_SYSTEM instruction + the brief. LoRA (rank 16) on all attention and
MLP projections; the base model stays frozen. Saves the adapter, the
tokenizer and train_log.json (loss curve, validation loss and exact-match
accuracy on 100 validation briefs). Resume with --resume.

--tiny builds a random 2-layer model and a tokenizer trained on the data
itself (no download): a CPU smoke test of the whole pipeline.
"""
from __future__ import annotations

import argparse
import os

# transformers >= 5 loads optional "hub kernels" (Liger, needs Triton) by
# default; Triton does not exist for Windows, so they are switched off.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CHAT_TEMPLATE = (  # Qwen-style ChatML, used by the --tiny tokenizer
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def read(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def tiny_tokenizer(texts, out_dir: Path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=1500, special_tokens=["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(texts, tr)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                  additional_special_tokens=["<|im_start|>", "<|im_end|>"])
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(out_dir / "base")
    return tok


def encode(tok, row, max_len):
    """prompt ids + answer ids; labels mask the prompt."""
    msgs = row["messages"]
    p = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True)
    if not isinstance(p, list):  # transformers 5 returns a BatchEncoding
        p = p["input_ids"]
    a = tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids("<|im_end|>")]
    ids = (p + a)[:max_len]
    labels = ([-100] * len(p) + a)[:max_len]
    return ids, labels


def batches(encoded, bs, rng):
    idx = list(range(len(encoded)))
    while True:
        rng.shuffle(idx)
        for i in range(0, len(idx) - bs + 1, bs):
            yield [encoded[j] for j in idx[i:i + bs]]


def collate(batch, pad_id, device):
    import torch

    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids.to(device), lab.to(device), att.to(device)


def exact_match(model, tok, rows, device, max_new=160):
    """Greedy decoding on validation briefs: share of outputs equal to the gold
    fields (fpa/parser/briefgen.normalize)."""
    import torch

    from fpa.parser.briefgen import FIELDS, field_ok, normalize

    model.eval()
    ok = valid = 0
    for r in rows:
        ids = tok.apply_chat_template(r["messages"][:-1], add_generation_prompt=True, return_tensors="pt")
        ids = (ids["input_ids"] if not isinstance(ids, torch.Tensor) else ids).to(device)  # transformers 4 / 5
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        try:
            pred = normalize(json.loads(text[text.index("{"): text.rindex("}") + 1]))
            valid += 1
            ok += all(field_ok(f, pred, r["gold"]) for f in FIELDS)
        except Exception:
            pass
    model.train()
    return ok / max(len(rows), 1), valid / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", default="data/slm")
    ap.add_argument("--out", default="checkpoints/slm")
    ap.add_argument("--max_steps", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=320)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--val_em", type=int, default=100, help="validation briefs decoded for exact match at the end")
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--tiny", action="store_true", help="random tiny model + tokenizer, CPU smoke test")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    device = "cpu" if (a.cpu or not torch.cuda.is_available()) else "cuda"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = read(Path(a.data) / "train.jsonl", a.limit)
    val = read(Path(a.data) / "val.jsonl", None if not a.tiny else 8)

    if a.tiny:
        from transformers import Qwen2Config, Qwen2ForCausalLM

        tok = tiny_tokenizer([m["content"] for r in train for m in r["messages"]], out)
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                          tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        model = Qwen2ForCausalLM(cfg)
        model.save_pretrained(out / "base")
        dtype = torch.float32
    else:
        tok = AutoTokenizer.from_pretrained(a.base)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16 else torch.float32
        model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=dtype)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if a.resume and (out / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(out), is_trainable=True)
    else:
        lcfg = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lcfg)
    model.to(device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"device={device} dtype={dtype} trainable={n_tr / 1e6:.2f}M of {n_all / 1e6:.1f}M parameters", flush=True)

    enc_tr = [encode(tok, r, a.max_len) for r in train]
    enc_va = [encode(tok, r, a.max_len) for r in val]
    print(f"{len(enc_tr)} training pairs, mean length {sum(len(x[0]) for x in enc_tr) / len(enc_tr):.0f} tokens", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    state_p = out / "resume.pt"
    step, log = 0, {"args": vars(a), "train": [], "val": []}
    if a.resume and state_p.exists():
        st = torch.load(state_p, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])
        step, log = st["step"], st["log"]
        print(f"resumed at step {step}")
    sched = lambda s: min(1.0, (s + 1) / max(a.warmup, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, a.max_steps) / a.max_steps))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    it = batches(enc_tr, a.batch_size, rng)
    model.train()
    t0, run = time.time(), 0.0

    def val_loss():
        model.eval()
        tot = n = 0.0
        with torch.no_grad():
            for i in range(0, len(enc_va), a.batch_size):
                ids, lab, att = collate(enc_va[i:i + a.batch_size], pad, device)
                tot += model(input_ids=ids, attention_mask=att, labels=lab).loss.item()
                n += 1
        model.train()
        return tot / max(n, 1)

    def save():
        model.save_pretrained(out)
        tok.save_pretrained(out)
        torch.save({"opt": opt.state_dict(), "step": step, "log": log}, state_p)
        (out / "train_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")

    while step < a.max_steps:
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        for _ in range(a.grad_accum):
            ids, lab, att = collate(next(it), pad, device)
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / a.grad_accum
            loss.backward()
            run += loss.item()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % a.log_every == 0:
            log["train"].append({"step": step, "loss": round(run / a.log_every, 4), "lr": opt.param_groups[0]["lr"],
                                 "s": round(time.time() - t0, 1)})
            print(f"step {step}/{a.max_steps} loss {run / a.log_every:.4f} ({time.time() - t0:.0f}s)", flush=True)
            run = 0.0
        if step % a.val_every == 0 or step == a.max_steps:
            vl = val_loss()
            log["val"].append({"step": step, "loss": round(vl, 4)})
            print(f"  val loss {vl:.4f}", flush=True)
            save()
    em, valid = exact_match(model, tok, val[: a.val_em], device)
    log["val_exact_match"], log["val_valid_json"] = round(em, 4), round(valid, 4)
    log["seconds"] = round(time.time() - t0, 1)
    save()
    print(f"done: validation exact match {em:.3f}, valid JSON {valid:.3f}; adapter in {out}")


if __name__ == "__main__":
    main()
