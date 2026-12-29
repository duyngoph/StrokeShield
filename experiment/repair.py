"""Train/evaluate a blind, text-conditioned raster edge restorer for ControlNet.

Run from the project root with the SD1.5 tokenizer/text encoder in runs/weights/sd15.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/sketch_repair_v1"


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def encode_text(prompts, model_dir, device):
    from transformers import CLIPTextModel, CLIPTokenizer
    tokenizer = CLIPTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    # The distribution may use fp16 variant filenames or the default filename.
    encoder_dir = model_dir / "text_encoder"
    kwargs = {"variant": "fp16"} if list(encoder_dir.glob("*.fp16.safetensors")) else {}
    encoder = CLIPTextModel.from_pretrained(encoder_dir, local_files_only=True, **kwargs)
    encoder = encoder.to(device).eval().requires_grad_(False)
    if device.type == "cuda":
        encoder.half()
    features, masks = [], []
    with torch.inference_mode():
        for i in range(0, len(prompts), 32):
            tokens = tokenizer(prompts[i:i + 32], padding="max_length", max_length=77,
                               truncation=True, return_tensors="pt")
            hidden = encoder(input_ids=tokens.input_ids.to(device)).last_hidden_state
            features.append(hidden.cpu().half())
            masks.append(tokens.attention_mask.bool())
    return torch.cat(features), torch.cat(masks)


def text_bank(prompts, model_dir, output, device):
    prompts = sorted(set(prompts) | {""})
    digest = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()[:16]
    file_info = [(p.name, p.stat().st_size) for d in ("tokenizer", "text_encoder")
                 for p in sorted((model_dir / d).glob("*")) if p.is_file()]
    signature = hashlib.sha256(json.dumps(file_info).encode()).hexdigest()[:10]
    path = output / f"clip_{digest}_{signature}.pt"
    if path.exists():
        bank = torch.load(path, map_location="cpu", weights_only=True)
    else:
        print(f"Encoding {len(prompts)} distinct prompts with frozen SD 1.5 CLIP", flush=True)
        features, masks = encode_text(prompts, model_dir, device)
        bank = {"features": features, "masks": masks}
        tmp = path.with_suffix(".part")
        torch.save(bank, tmp)
        tmp.replace(path)
    return {p: i for i, p in enumerate(prompts)}, bank["features"], bank["masks"]


class Edges(Dataset):
    def __init__(self, rows, prompt_index, crop=0, root=DATA):
        self.rows, self.prompt_index, self.crop, self.root = rows, prompt_index, crop, root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(self.root / row["source"]) as s, Image.open(self.root / row["clean"]) as c:
            if self.crop and self.crop < s.width:
                # Uniform spatial crops. Keep one out of four crops centered on a changed
                # pixel to give the model enough repair examples. Labels only guide sampling.
                if row["corruption"] != "identity" and random.random() < 0.25:
                    with Image.open(self.root / row["changed_mask"]) as m:
                        ys, xs = np.nonzero(np.asarray(m))
                    if len(ys):
                        j = random.randrange(len(ys))
                        x = int(np.clip(xs[j] - self.crop // 2, 0, s.width - self.crop))
                        y = int(np.clip(ys[j] - self.crop // 2, 0, s.height - self.crop))
                    else:
                        x, y = 0, 0
                else:
                    x = random.randrange(s.width - self.crop + 1)
                    y = random.randrange(s.height - self.crop + 1)
                box = (x, y, x + self.crop, y + self.crop)
                s, c = s.crop(box), c.crop(box)
            x, y = np.array(s), np.array(c)
        return torch.from_numpy(x)[None], torch.from_numpy(y)[None], self.prompt_index[row["prompt"]]


class CompactEdges(Dataset):
    """Expose the same compact training tuple for procedurally corrupted sketches."""
    def __init__(self, dataset, prompt_index, without_text):
        self.dataset = dataset
        self.prompt_index = prompt_index
        self.without_text = without_text

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        prompt = "" if self.without_text else sample["prompt"]
        return sample["input"], sample["target"], self.prompt_index[prompt]


class Conv(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(nn.Conv2d(cin, cout, 3, stride, padding=1, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


class PromptRepair(nn.Module):
    """Patch tokens attend to visual context and token-level CLIP prompt embeddings."""
    def __init__(self):
        super().__init__()
        self.local = Conv(1, 8)
        self.down2 = Conv(8, 16, 2)
        self.down4 = Conv(16, 24, 2)
        self.down8 = Conv(24, 32, 2)
        self.patch = nn.Conv2d(32, 64, 2, 2)
        self.coord = nn.Linear(2, 64)
        self.norm1 = nn.LayerNorm(64)
        self.self_attn = nn.MultiheadAttention(64, 4, batch_first=True)
        self.text_proj = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64))
        self.norm2 = nn.LayerNorm(64)
        self.cross_attn = nn.MultiheadAttention(64, 4, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.up8 = Conv(64 + 32, 32)
        self.up4 = Conv(32 + 24, 24)
        self.up2 = Conv(24 + 16, 16)
        self.up1 = Conv(16 + 8, 8)
        self.output = nn.Conv2d(8, 1, 1)

    def forward(self, x, text, mask):
        local = self.local(x)
        h2 = self.down2(local)
        h4 = self.down4(h2)
        h8 = self.down8(h4)
        patches = self.patch(h8)
        h, w = patches.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                                torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        coords = torch.stack([xx, yy], -1).reshape(1, h*w, 2)
        seq = patches.flatten(2).transpose(1, 2) + self.coord(coords)
        z = self.norm1(seq)
        seq = seq + self.self_attn(z, z, z, need_weights=False)[0]
        context = self.text_proj(text.float())
        seq = seq + self.cross_attn(self.norm2(seq), context, context,
                                     key_padding_mask=~mask, need_weights=False)[0]
        seq = seq + self.ff(seq)
        z = seq.transpose(1, 2).reshape_as(patches)
        for skip, block in [(h8, self.up8), (h4, self.up4), (h2, self.up2), (local, self.up1)]:
            z = F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            z = block(torch.cat([z, skip], 1))
        # Finite copy bias preserves observed strokes at initialization; all pixels
        # can still be changed by the learned logit residual.
        return self.output(z) + 2.0 * (2.0*x - 1.0)


def loss_fn(logits, x, y):
    # Weight changed pixels to prevent identity mapping from dominating.
    weights = 1.0 + 2.0*y + 9.0*(x != y)
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * weights).sum() / weights.sum()
    p = logits.sigmoid()
    dice = 1.0 - (2.0*(p*y).sum() + 1.0) / (p.sum() + y.sum() + 1.0)
    return bce + 0.5*dice


def select_val(rows, limit, seed):
    ids = sorted({r["id"] for r in rows})
    random.Random(seed).shuffle(ids)
    chosen = set(ids[:limit])
    return [r for r in rows if r["id"] in chosen and r["severity"] == 2
            and r["corruption"] in {"erase", "extra", "mixed"}]


def pass_model(model, x, embeddings, masks, device):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(x, embeddings, masks).float()


@torch.inference_mode()
def validation(model, loader, features, masks, device):
    model.eval()
    thresholds = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    scores = {t: [] for t in thresholds}
    for x, y, idx in loader:
        x = x.to(device).float()/255
        y = y.to(device).bool()
        logits = pass_model(model, x, features[idx].to(device), masks[idx].to(device), device)
        probs = logits.sigmoid()
        for t in thresholds:
            p = probs >= t
            f1 = (2*(p & y).sum((1,2,3)) + 1) / (p.sum((1,2,3)) + y.sum((1,2,3)) + 1)
            scores[t].extend(f1.tolist())
    model.train()
    means = {t: float(np.mean(v)) for t,v in scores.items()}
    threshold = max(means, key=means.get)
    return means[threshold], threshold


def manifest_data(a, device):
    tr = records(a.data/"train.jsonl")
    val = select_val(records(a.data/"val.jsonl"), a.val_images, a.seed)
    if a.train_images:
        ids = list(dict.fromkeys(r["id"] for r in tr))[:a.train_images]
        chosen = set(ids)
        tr = [r for r in tr if r["id"] in chosen]
    if a.without_text:
        tr = [dict(r, prompt="") for r in tr]
        val = [dict(r, prompt="") for r in val]
    index, features, masks = text_bank([r["prompt"] for r in tr+val], a.weights, a.out, device)
    return Edges(tr, index, a.crop, a.data), Edges(val, index, root=a.data), index, features, masks


def compact_data(a, device):
    from compact_dataset import CompactSketchDataset
    train_count = CompactSketchDataset.source_count(a.compact_db, "train")
    val_count = CompactSketchDataset.source_count(a.compact_db, "val")
    if not min(train_count, val_count):
        raise ValueError("A compact training experiment requires nonempty train and val splits")
    rng = random.Random(a.seed)
    val_indices = sorted(rng.sample(range(val_count), min(a.val_images, val_count)))
    train_indices = (sorted(rng.sample(range(train_count), min(a.train_images, train_count)))
                     if a.train_images else None)
    tr = CompactSketchDataset(a.compact_db, split="train", source_indices=train_indices,
                              seed=a.seed, crop=a.crop, include_changed=False)
    val = CompactSketchDataset(a.compact_db, split="val", source_indices=val_indices,
                               seed=a.seed, variants=[("erase", 2), ("extra", 2), ("mixed", 2)],
                               include_changed=False)
    prompts = [] if a.without_text else list(tr.prompts) + list(val.prompts)
    index, features, masks = text_bank(prompts, a.weights, a.out, device)
    return CompactEdges(tr, index, a.without_text), CompactEdges(val, index, a.without_text), index, features, masks


def train(a, device):
    tr, val, index, features, masks = compact_data(a, device) if a.compact_db else manifest_data(a, device)
    # Keep independent runs matched whether their frozen embedding cache hit or missed.
    torch.manual_seed(a.seed)
    kwargs = dict(num_workers=a.workers, persistent_workers=a.workers > 0)
    train_loader = DataLoader(tr, batch_size=a.batch, shuffle=True, **kwargs)
    val_loader = DataLoader(val, batch_size=a.eval_batch, **kwargs)
    model = PromptRepair().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    start = time.monotonic()
    best = -1.0
    history = []
    steps = 0
    for epoch in range(1, a.epochs+1):
        if a.compact_db:
            tr.dataset.set_epoch(epoch - 1)
        losses = []
        model.train()
        for x, y, idx in train_loader:
            x, y = x.to(device).float()/255, y.to(device).float()/255
            # Train the same model on occasional empty captions for the inference ablation.
            idx[torch.rand(idx.shape) < 0.12] = index[""]
            logits = pass_model(model, x, features[idx].to(device), masks[idx].to(device), device)
            loss = loss_fn(logits, x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(loss.item())
            steps += 1
            if steps % 50 == 0:
                print(f"step={steps} loss={np.mean(losses[-50:]):.4f} elapsed_s={time.monotonic()-start:.1f}", flush=True)
            if a.steps_per_epoch and len(losses) >= a.steps_per_epoch:
                break
        score, threshold = validation(model, val_loader, features, masks, device)
        stat = dict(epoch=epoch, steps=steps, loss=float(np.mean(losses)),
                    validation_macro_f1=score, threshold=threshold, elapsed_s=time.monotonic()-start)
        print(json.dumps(stat), flush=True)
        history.append(stat)
        if score > best:
            best = score
            torch.save(dict(model=model.state_dict(), epoch=epoch, score=score, threshold=threshold,
                            without_text=a.without_text), a.out/"best.pt")
        (a.out/"training.json").write_text(json.dumps(dict(
            config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
            torch=torch.__version__, device=str(device), parameters=sum(p.numel() for p in model.parameters()),
            train_pool=len(tr), val_examples=len(val), history=history), indent=2))


@torch.inference_mode()
def predict(a, device):
    cases = records(a.cases)
    checkpoint = torch.load(a.out/"best.pt", map_location=device, weights_only=True)
    image_only = checkpoint["without_text"]
    index, features, masks = text_bank([] if image_only else [r["prompt"] for r in cases],
                                       a.weights, a.out, device)
    model = PromptRepair().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    wrong_prompts = []
    for i, row in enumerate(cases):
        candidates = [r["prompt"] for r in cases if r["dataset"] == row["dataset"] and r["prompt"] != row["prompt"]]
        wrong_prompts.append(candidates[i % len(candidates)] if candidates else None)
    details = []
    for start in range(0, len(cases), a.eval_batch):
        batch = cases[start:start+a.eval_batch]
        arrays = []
        for r in batch:
            with Image.open(a.data/r["source"]) as image:
                arrays.append(np.array(image.convert("L")))
        x = torch.from_numpy(np.stack(arrays)).unsqueeze(1).to(device).float()/255
        conditions = [("predictions", [""]*len(batch))] if image_only else [
            ("predictions", [r["prompt"] for r in batch]), ("blank", [""]*len(batch)),
            ("mismatched", wrong_prompts[start:start+len(batch)])]
        for mode, prompts in conditions:
            valid = [j for j, p in enumerate(prompts) if p is not None]
            if not valid:
                continue
            ids = [index[prompts[j]] for j in valid]
            logits = pass_model(model, x[valid], features[ids].to(device), masks[ids].to(device), device)
            out = (logits.sigmoid() >= checkpoint["threshold"]).to(torch.uint8).mul(255).cpu().numpy()
            (a.out/mode).mkdir(exist_ok=True)
            for j, pred in zip(valid, out):
                r, prompt = batch[j], prompts[j]
                Image.fromarray(pred[0]).save(a.out/mode/(r["case_id"]+".png"))
                details.append(dict(case_id=r["case_id"], mode=mode, repair_prompt=prompt))
    (a.out/"prediction_prompts.json").write_text(json.dumps(details, indent=2))
    print(f"Saved {len(details)} repair predictions and prompt ablations.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "predict"])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--compact-db", type=Path,
                   help="Train from the SQLite QuickDraw corpus with online rasterization/corruption.")
    p.add_argument("--weights", type=Path, default=ROOT/"runs/weights/sd15")
    p.add_argument("--out", type=Path, default=ROOT/"runs/repair")
    p.add_argument("--cases", type=Path, default=ROOT/"runs/cases.jsonl")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--steps-per-epoch", type=int, default=0, help="Zero runs a full epoch.")
    p.add_argument("--without-text", action="store_true",
                   help="Train a matched repair model with an empty prompt on every example.")
    p.add_argument("--train-images", type=int, default=0, help="Zero uses all train sources.")
    p.add_argument("--val-images", type=int, default=24)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--seed", type=int, default=342)
    p.add_argument("--lr", type=float, default=0.001)
    a = p.parse_args()
    if a.compact_db and a.action != "train":
        p.error("--compact-db applies to training. Predict accepts a fixed evaluation manifest via --data and --cases.")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(exist_ok=True, parents=True)
    print(f"Running {a.action} on {device}", flush=True)
    (train if a.action == "train" else predict)(a, device)


if __name__ == "__main__":
    main()
