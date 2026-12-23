"""One-time preparation (needs internet): downloads the data and both models, pre-computes all embeddings.
After this, app.py runs fully offline."""
import json, os, time
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModel, AutoProcessor
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"; IMG_DIR = DATA / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
DATASET_ID = "nlphuji/flickr_1k_test_image_text_retrieval"
MODEL_SPECS = {
    "CLIP ViT-B/32": ("openai/clip-vit-base-patch32", dict(padding=True, truncation=True, max_length=77)),
    "SigLIP B/16": ("google/siglip-base-patch16-224", dict(padding="max_length", truncation=True, max_length=64)),
}
print("Device:", DEVICE)

def as_tensor(out):
    if torch.is_tensor(out):
        return out
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        if getattr(out, key, None) is not None:
            return getattr(out, key)
    raise TypeError(type(out))

def l2n(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

t0 = time.time()
print("1/5  Downloading the Flickr30k 1K test split ...")
try:
    ds = load_dataset(DATASET_ID, split="test")
except Exception:
    ds = load_dataset(DATASET_ID, split="test", revision="refs/convert/parquet")
images, captions, img2txts = [], [], []
for i, ex in enumerate(ds):
    im = ex["image"].convert("RGB")
    im.save(IMG_DIR / f"{i:04d}.jpg", quality=92)
    images.append(im)
    caps = [c.strip() for c in ex["caption"]]
    img2txts.append(list(range(len(captions), len(captions) + len(caps))))
    captions.extend(caps)
json.dump({"captions": captions, "img2txts": img2txts}, open(DATA / "captions.json", "w"))
print(f"     {len(images)} images, {len(captions)} captions saved")

for n, (name, (mid, kw)) in enumerate(MODEL_SPECS.items()):
    print(f"{2 + n}/5  {name}: downloading and encoding the gallery ...")
    model = AutoModel.from_pretrained(mid).to(DEVICE).eval()
    proc = AutoProcessor.from_pretrained(mid)
    with torch.no_grad():
        I = []
        for s in range(0, len(images), 32):
            px = proc(images=images[s:s + 32], return_tensors="pt")["pixel_values"].to(DEVICE)
            I.append(as_tensor(model.get_image_features(pixel_values=px)).float().cpu())
        T = []
        for s in range(0, len(captions), 128):
            inp = proc(text=captions[s:s + 128], return_tensors="pt", **kw)
            inp = {k: v.to(DEVICE) for k, v in inp.items() if k in ("input_ids", "attention_mask")}
            T.append(as_tensor(model.get_text_features(**inp)).float().cpu())
    tag = "clip" if "clip" in mid else "siglip"
    torch.save({"IMG": l2n(torch.cat(I)), "TXT": l2n(torch.cat(T))}, DATA / f"emb_{tag}.pt")
    del model
print("4/5  Multilingual CLIP (TR+EN): downloading and encoding the captions ...")
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1", device=DEVICE)
T = torch.as_tensor(st.encode(captions, batch_size=128, convert_to_numpy=True)).float()
torch.save({"TXT": l2n(T)}, DATA / "emb_mclip.pt")
print("5/5  Computing the 2-D map (t-SNE) ...")
clip_img = torch.load(DATA / "emb_clip.pt")["IMG"].numpy()
XY = TSNE(n_components=2, init="pca", random_state=0, perplexity=30).fit_transform(clip_img)
np.save(DATA / "tsne_xy.npy", XY)
(DATA / "READY").write_text(time.strftime("%Y-%m-%d %H:%M"))
print(f"Done in {time.time() - t0:.0f} s. Now double-click 2_Demoyu_Baslat.command")
