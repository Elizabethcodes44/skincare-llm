"""
Dry-Skin Moisturiser Ingredient Analyser: interactive demo.

Paste a product's ingredient list; the app retrieves each ingredient from the
EU CosIng database (hybrid BM25 + bge-m3 search), builds the same prompt the
model was trained on, and asks the fine-tuned model served by Ollama.

Run from the project folder, with `ollama serve` running in another window:
    pip install gradio
    python demo.py
Then open the printed link (usually http://127.0.0.1:7860).
"""

import re

import gradio as gr
import numpy as np
import ollama
import pandas as pd
from rank_bm25 import BM25Okapi

MODEL = "skincare-qwen"
EMBEDDER = "bge-m3"

SYSTEM = (
    "You analyse skin moisturisers for people with dry skin. Use the reference entries from the EU "
    "CosIng database given with the question. List every ingredient on its own line in this format:\n"
    "- INGREDIENT NAME: role1, role2 | formula (chemical name)\n"
    "Use only these roles: humectant, emollient, skin conditioning, skin protecting, fragrance, other. "
    "Add the formula only for single, defined substances. List ingredients you do not recognise on one "
    "line starting with '- Not found in CosIng:'. Then write 'Possible irritants:' followed by any "
    "fragrance, fragrance allergens or drying alcohol in the product, or 'none'. End with one line "
    "starting with 'Verdict:' for dry skin."
)

# ---------- Load the search index (built in 04_rag.ipynb) ----------
print("Loading CosIng index...")
index = pd.read_parquet("data/cosing_index.parquet")
names = index["name"].tolist()
E = np.load("data/cosing_name_emb.npy")


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


bm25 = BM25Okapi([tok(n) for n in names])

raw = pd.read_csv("data/cosing.csv")
raw["name"] = raw["INCI name"].str.upper().str.strip()


def merge(functions):
    tags = []
    for f in functions:
        for t in str(f).split(","):
            t = t.strip()
            if t and t.upper() != "NAN" and t not in tags:
                tags.append(t)
    return ", ".join(tags)


merged = raw.groupby("name")["Function"].apply(merge).to_dict()
formulas = pd.read_csv("data/formulas.csv", index_col=0)["formula"].to_dict()
print("Index ready:", len(names), "ingredients")


# ---------- Same splitting and retrieval as in training ----------
def split_ings(text):
    text = re.sub(r"^\s*(ingredients?|ingrédients|inci|zutaten)\s*:\s*", "", text, flags=re.I)
    parts, depth, cur = [], 0, ""
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        between_digits = 0 < i < len(text) - 1 and text[i - 1].isdigit() and text[i + 1].isdigit()
        if ch == "," and depth == 0 and not between_digits:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def hybrid_top1(queries, k=20):
    sparse = [list(np.argsort(-bm25.get_scores(tok(q)))[:k]) for q in queries]
    Q = np.array(ollama.embed(model=EMBEDDER, input=queries)["embeddings"], dtype=np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    dense = [list(np.argsort(-row)[:k]) for row in Q @ E.T]
    best = []
    for a, b in zip(sparse, dense):
        score = {}
        for ranking in (a, b):
            for r, i in enumerate(ranking):
                score[i] = score.get(i, 0) + 1 / (60 + r)
        best.append(names[max(score, key=score.get)])
    return best


def reference_block(ings):
    lines, seen = [], set()
    for raw_name, n in zip(ings, hybrid_top1(ings)):
        if n in seen:
            continue
        seen.add(n)
        line = f"- {raw_name} -> {n}: functions: {merged.get(n) or 'none'}"
        if isinstance(formulas.get(n), str):
            line += f"; formula: {formulas[n]}"
        lines.append(line)
    return "Reference entries from the EU CosIng database (best match for each label name):\n" + "\n".join(lines)


# ---------- The app ----------
def analyse(ingredient_text):
    ingredient_text = (ingredient_text or "").strip()
    if not ingredient_text:
        return "Please paste an ingredient list.", ""
    ings = split_ings(ingredient_text)
    context = reference_block(ings)
    question = context + "\n\nAnalyse this moisturiser for dry skin.\nIngredients: " + ingredient_text
    reply = ollama.chat(
        model=MODEL,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        options={"temperature": 0, "num_ctx": 8192, "num_predict": 1600},
    )
    return reply["message"]["content"], context


EXAMPLES = [
    ["Aqua, Glycerin, Petrolatum, Butyrospermum Parkii Butter, Cetyl Alcohol, Dimethicone, Parfum, Phenoxyethanol"],
    ["Aqua, Theobroma Cacao Seed Butter, Glycerin, Mineral Oil, Cetearyl Alcohol, Tocopheryl Acetate, Fragrance, Limonene, Linalool"],
]

with gr.Blocks(title="Dry-Skin Moisturiser Ingredient Analyser") as app:
    gr.Markdown(
        "# Dry-Skin Moisturiser Ingredient Analyser\n"
        "Paste a moisturiser's ingredient list. A fine-tuned Qwen3-4B model, grounded in the EU CosIng "
        "database, explains each ingredient's role, its formula where one exists, possible irritants and "
        "a verdict for dry skin.\n\n"
        "*This tool explains ingredient chemistry. It is not medical advice and does not diagnose skin conditions.*"
    )
    box = gr.Textbox(lines=6, label="Ingredient list", placeholder="Aqua, Glycerin, ...")
    button = gr.Button("Analyse", variant="primary")
    answer = gr.Textbox(lines=20, label="Analysis")
    with gr.Accordion("CosIng entries used (retrieval)", open=False):
        context_box = gr.Textbox(lines=12, label="Reference block given to the model")
    button.click(analyse, inputs=box, outputs=[answer, context_box])
    gr.Examples(EXAMPLES, inputs=box)

if __name__ == "__main__":
    app.launch()
