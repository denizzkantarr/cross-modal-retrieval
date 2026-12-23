"""CENG 596 · Cross-modal search engine (CLIP vs SigLIP) — offline local demo.
Run with 2_Demoyu_Baslat.command (or: .venv/bin/python app.py). Needs prepare.py to have run once."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"; os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import json, time, platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import gradio as gr
from PIL import Image
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
if not (DATA / "READY").exists():
    raise SystemExit("Data not prepared yet: double-click 1_Kurulum.command first.")
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
GPU = {"mps": f"Apple GPU (MPS) · {platform.machine()}", "cuda": "CUDA GPU", "cpu": "CPU"}[DEVICE]
if DEVICE == "cuda":
    GPU = torch.cuda.get_device_name(0)
MODEL_SPECS = {
    "CLIP ViT-B/32": ("openai/clip-vit-base-patch32", dict(padding=True, truncation=True, max_length=77), "clip"),
    "SigLIP B/16": ("google/siglip-base-patch16-224", dict(padding="max_length", truncation=True, max_length=64), "siglip"),
}
t_start = time.time()
meta = json.load(open(DATA / "captions.json"))
captions, img2txts = meta["captions"], meta["img2txts"]
txt2img = np.array([i for i, t in enumerate(img2txts) for _ in t])
images = [Image.open(p).convert("RGB") for p in sorted((DATA / "images").glob("*.jpg"))]
thumbs = [im.copy() for im in images]
for t in thumbs:
    t.thumbnail((320, 320))
XY = np.load(DATA / "tsne_xy.npy")

def as_tensor(out):
    if torch.is_tensor(out):
        return out
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        if getattr(out, key, None) is not None:
            return getattr(out, key)
    raise TypeError(type(out))

def l2n(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

M = {}
for name, (mid, kw, tag) in MODEL_SPECS.items():
    emb = torch.load(DATA / f"emb_{tag}.pt")
    M[name] = dict(model=AutoModel.from_pretrained(mid).to(DEVICE).eval(),
                   proc=AutoProcessor.from_pretrained(mid), kw=kw, id=mid, IMG=emb["IMG"], TXT=emb["TXT"])
# Turkish + English: multilingual text encoder distilled from CLIP; images use CLIP's (unchanged) image encoder
from sentence_transformers import SentenceTransformer
MCLIP_NAME, MCLIP_ID = "Multilingual CLIP (TR+EN)", "sentence-transformers/clip-ViT-B-32-multilingual-v1"
M[MCLIP_NAME] = dict(st=SentenceTransformer(MCLIP_ID, device=DEVICE), id=MCLIP_ID,
                     IMG=M["CLIP ViT-B/32"]["IMG"], TXT=torch.load(DATA / "emb_mclip.pt")["TXT"])

@torch.no_grad()
def enc_images(name, imgs, bs=32):
    if "st" in M[name]:
        return enc_images("CLIP ViT-B/32", imgs, bs)
    m = M[name]; out = []
    for s in range(0, len(imgs), bs):
        px = m["proc"](images=imgs[s:s + bs], return_tensors="pt")["pixel_values"].to(DEVICE)
        out.append(as_tensor(m["model"].get_image_features(pixel_values=px)).float().cpu())
    return l2n(torch.cat(out))

@torch.no_grad()
def enc_texts(name, texts, bs=128):
    if "st" in M[name]:
        return l2n(torch.as_tensor(M[name]["st"].encode(list(texts), batch_size=bs, convert_to_numpy=True)).float())
    m = M[name]; out = []
    for s in range(0, len(texts), bs):
        inp = m["proc"](text=list(texts[s:s + bs]), return_tensors="pt", **m["kw"])
        inp = {k: v.to(DEVICE) for k, v in inp.items() if k in ("input_ids", "attention_mask")}
        out.append(as_tensor(m["model"].get_text_features(**inp)).float().cpu())
    return l2n(torch.cat(out))

def evaluate(name):
    S = M[name]["TXT"] @ M[name]["IMG"].T
    gt = torch.as_tensor(txt2img)
    r_t2i = (S > S[torch.arange(len(gt)), gt][:, None]).sum(1).numpy()
    St = S.T
    r_i2t = np.array([min(int((St[i] > St[i, g]).sum()) for g in gts) for i, gts in enumerate(img2txts)])
    row = {"model": name}
    for d, r in (("T→I", r_t2i), ("I→T", r_i2t)):
        for k in (1, 5, 10):
            row[f"{d} R@{k}"] = round(100 * float(np.mean(r < k)), 1)
    return row

METRICS = pd.DataFrame([evaluate(n) for n in M])

MODEL_NAMES = list(M)

def _rank(name, q_emb, k):
    scores = (q_emb @ M[name]["IMG"].T)[0]
    top = torch.argsort(scores, descending=True)[:k]
    return scores, top.tolist()

def text_to_image(query, k, name):
    if not query.strip():
        return [], "Type a query."
    t0 = time.perf_counter()
    scores, top = _rank(name, enc_texts(name, [query]), int(k))
    ms = 1000 * (time.perf_counter() - t0)
    gallery = [(thumbs[i], f"#{r + 1} · cos {scores[i]:.3f} · img {i}") for r, i in enumerate(top)]
    return gallery, f"**{name}** searched {len(images):,} images in **{ms:.0f} ms** on {GPU}."

def image_to_text(upload, idx, k, name):
    if upload is not None:
        pil, gts, src = upload.convert("RGB"), set(), "uploaded photo"
    else:
        i = int(idx); pil, gts, src = images[i], set(img2txts[i]), f"gallery image {i}"
    t0 = time.perf_counter()
    scores = (enc_images(name, [pil]) @ M[name]["TXT"].T)[0]
    top = torch.argsort(scores, descending=True)[:int(k)].tolist()
    ms = 1000 * (time.perf_counter() - t0)
    df = pd.DataFrame({"rank": range(1, len(top) + 1),
                       "cosine": [round(float(scores[c]), 3) for c in top],
                       "own": ["✓" if c in gts else "" for c in top],
                       "caption": [captions[c] for c in top]})
    return pil, df, f"**{name}** ranked {len(captions):,} captions for the {src} in **{ms:.0f} ms**."

def compare_models(query, k):
    out = []
    for name in MODEL_NAMES:
        g, info = text_to_image(query, k, name)
        out += [g, info]
    return out

def one_word_test(idx, a, b):
    i = int(idx)
    rows, verdict = [], []
    for name in MODEL_NAMES:
        s = (M[name]["IMG"][i:i + 1] @ enc_texts(name, [a, b]).T)[0].tolist()
        rows.append({"model": name, "sentence A": round(s[0], 4), "sentence B": round(s[1], 4),
                     "difference A−B": round(s[0] - s[1], 4)})
        verdict.append(f"**{name}** prefers **{'A' if s[0] > s[1] else 'B'}** (gap {abs(s[0] - s[1]):.4f})")
    return images[i], pd.DataFrame(rows), " · ".join(verdict)

def embedding_map(query, name):
    """2-D map of the gallery (t-SNE of CLIP image embeddings), coloured by similarity to the query."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image as PILImage
    import io
    if not query.strip():
        query = "a dog running on the beach"
    scores, top = _rank(name, enc_texts(name, [query]), 10)
    s = scores.numpy()
    w = np.exp((s[top] - s[top].max()) * 50); w /= w.sum()
    cx, cy = (XY[top] * w[:, None]).sum(0)
    fig, ax = plt.subplots(figsize=(10, 7), dpi=110)
    sc = ax.scatter(XY[:, 0], XY[:, 1], c=s, cmap="viridis", s=18)
    ax.scatter(XY[top, 0], XY[top, 1], s=160, facecolors="none", edgecolors="#E4572E", linewidths=2.2,
               label="top-10 results")
    ax.scatter([cx], [cy], marker="*", s=600, c="#E4572E", edgecolors="white", linewidths=1.2, label="query", zorder=5)
    ax.annotate(f'"{query}"', (cx, cy), xytext=(0, 18), textcoords="offset points", ha="center",
                fontsize=12, fontweight="bold", color="#B3261E",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#E4572E", alpha=0.9))
    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.01).set_label(f"{name} cosine with the query")
    ax.set_xticks([]); ax.set_yticks([]); ax.legend(loc="lower right")
    ax.set_title("t-SNE of the 1,000 gallery images (CLIP image embeddings)", fontsize=13)
    plt.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig); buf.seek(0)
    gallery = [(thumbs[i], f"#{r + 1} · cos {s[i]:.3f}") for r, i in enumerate(top[:5])]
    return PILImage.open(buf), gallery

with gr.Blocks(title="CENG 596 · Cross-Modal Search") as demo:
    gr.Markdown(f"# Cross-Modal Search Engine · CLIP vs SigLIP · TR + EN\n"
                f"Gallery: Flickr30k 1K test (1,000 images, 5,000 captions) · running locally on **{GPU}** · "
                f"cosine similarity and ranking implemented by us · **Turkish queries: choose *{MCLIP_NAME}***.")
    with gr.Accordion("Live evaluation on the full test split (Recall@K, %)", open=False):
        gr.Dataframe(METRICS, interactive=False)

    with gr.Tab("1 · Text → Image"):
        with gr.Row():
            q1 = gr.Textbox(label="Query", value="a dog running on the beach", scale=4)
            k1 = gr.Slider(1, 10, value=5, step=1, label="top K", scale=1)
            m1 = gr.Radio(MODEL_NAMES, value=MODEL_NAMES[0], label="Model", scale=2)
        b1 = gr.Button("Search", variant="primary")
        g1 = gr.Gallery(label="Results", columns=5, height=420, object_fit="contain")
        i1 = gr.Markdown()
        gr.Examples([["two children playing soccer on a field"], ["a man in a red shirt riding a bicycle"],
                     ["people sitting at a table in a restaurant"], ["a snowboarder in the air"]], inputs=[q1])
        gr.Examples([["sahilde koşan bir köpek", MCLIP_NAME], ["kırmızı tişörtlü bisiklet süren bir adam", MCLIP_NAME],
                     ["çimenlerde futbol oynayan iki çocuk", MCLIP_NAME], ["karda kayak yapan bir kişi", MCLIP_NAME]],
                    inputs=[q1, m1], label="Türkçe örnekler (Multilingual CLIP)")
        b1.click(text_to_image, [q1, k1, m1], [g1, i1]); q1.submit(text_to_image, [q1, k1, m1], [g1, i1])

    with gr.Tab("2 · Image → Text"):
        with gr.Row():
            up2 = gr.Image(type="pil", label="Upload a photo (optional)")
            with gr.Column():
                idx2 = gr.Slider(0, len(images) - 1, value=0, step=1, label="…or pick a gallery image")
                k2 = gr.Slider(1, 10, value=5, step=1, label="top K")
                m2 = gr.Radio(MODEL_NAMES, value=MODEL_NAMES[0], label="Model")
                b2 = gr.Button("Find captions", variant="primary")
        with gr.Row():
            p2 = gr.Image(label="Query image", height=320)
            d2 = gr.Dataframe(label="Closest captions (✓ = one of the image's own references)", wrap=True,
                              column_widths=["10%", "14%", "10%", "66%"])
        i2 = gr.Markdown()
        b2.click(image_to_text, [up2, idx2, k2, m2], [p2, d2, i2])

    with gr.Tab("3 · Compare models"):
        with gr.Row():
            q3 = gr.Textbox(label="Query", value="a man with glasses wearing an orange hat", scale=4)
            k3 = gr.Slider(1, 10, value=5, step=1, label="top K", scale=1)
        b3 = gr.Button("Compare", variant="primary")
        outs3 = []
        for name in MODEL_NAMES:
            gr.Markdown(f"### {name}")
            outs3 += [gr.Gallery(columns=5, height=300, object_fit="contain", label=name), gr.Markdown()]
        b3.click(compare_models, [q3, k3], outs3); q3.submit(compare_models, [q3, k3], outs3)

    with gr.Tab("4 · One-word test"):
        gr.Markdown("Score **one image** against two sentences that differ in **one word**. "
                    "Image 42: a man sits on the **left**, a woman on the right.")
        with gr.Row():
            idx4 = gr.Slider(0, len(images) - 1, value=42, step=1, label="Gallery image")
            a4 = gr.Textbox(label="Sentence A", value="a man sitting to the left of a woman on a train")
            b4 = gr.Textbox(label="Sentence B", value="a man sitting to the right of a woman on a train")
        btn4 = gr.Button("Score both sentences", variant="primary")
        with gr.Row():
            p4 = gr.Image(label="Image", height=320)
            with gr.Column():
                d4 = gr.Dataframe(label="Cosine similarity")
                v4 = gr.Markdown()
        gr.Examples([[42, "a man sitting to the left of a woman on a train", "a man sitting to the right of a woman on a train"],
                     [42, "a man sitting next to a woman on a train", "a dog sitting next to a cat on a train"],
                     [0, "a man wearing an orange hat", "a man wearing a blue hat"]], inputs=[idx4, a4, b4])
        btn4.click(one_word_test, [idx4, a4, b4], [p4, d4, v4])

    with gr.Tab("5 · Embedding map"):
        gr.Markdown("Each dot is one of the 1,000 gallery images (t-SNE of CLIP image embeddings; similar images sit close). "
                    "Colour = cosine similarity with your query. Red circles = top-10 results; "
                    "the star is placed at the score-weighted centre of those 10 images.")
        with gr.Row():
            q5 = gr.Textbox(label="Query", value="a dog running on the beach", scale=4)
            m5 = gr.Radio(MODEL_NAMES, value=MODEL_NAMES[0], label="Model", scale=2)
        b5 = gr.Button("Show on map", variant="primary")
        plot5 = gr.Image(label="Map", height=640)
        g5 = gr.Gallery(label="Top-5 images", columns=5, height=220, object_fit="contain")
        b5.click(embedding_map, [q5, m5], [plot5, g5]); q5.submit(embedding_map, [q5, m5], [plot5, g5])

    demo.load(text_to_image, [q1, k1, m1], [g1, i1])

if __name__ == "__main__":
    for name in M:
        enc_texts(name, ["warm up"])          # first call compiles kernels; do it before the audience sees it
    print(f"Ready in {time.time() - t_start:.0f} s on {GPU}. Opening http://127.0.0.1:7860")
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, share=False)
