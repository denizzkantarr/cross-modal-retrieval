# CENG 596 · Offline demo (Mac)

## 1 · Setup (once, at home, with internet, ~10 min)
If you installed an earlier version: run `1_Kurulum.command` again (it adds the Turkish model).
Double-click `1_Kurulum.command`.
- If macOS says "cannot be opened": right-click the file → **Open** → **Open**.
- It installs Python 3.11 + the packages into a `.venv` folder in this folder, downloads the
  1,000 images and both models (CLIP, SigLIP), and pre-computes all embeddings.
- It is finished when you see "Setup finished".

## 2 · Demo (in class, no internet needed)
Double-click `2_Demoyu_Baslat.command`. After ~10–20 s the app opens in the browser at
http://127.0.0.1:7860. Keep the Terminal window open; closing it stops the app.

## Demo script (tab by tab)
1. **Text → Image:** "a dog running on the beach" → then ask the professor for a query.
   Turkish: choose **Multilingual CLIP (TR+EN)** and type e.g. "sahilde koşan bir köpek".
2. **Image → Text:** gallery image 0 (orange hat) → all 5 captions are its own (✓).
3. **CLIP vs SigLIP:** "a man with glasses wearing an orange hat" → SigLIP is more precise.
4. **One-word test:** image 42 (man on the LEFT) → CLIP prefers "right": spatial relations are weak.
5. **Embedding map:** "a dog running on the beach" → the top-10 images sit in one cluster.
The "Live evaluation" bar at the top recomputes Recall@K (CLIP R@1 58.8, SigLIP 74.6).

## If something goes wrong
- Port in use: close the other Terminal window running the demo, then start again.
- Before the presentation, test once with Wi-Fi turned off.
- Backup: the Colab notebooks in Google Drive (CENG596_A3_Search_App.ipynb).
