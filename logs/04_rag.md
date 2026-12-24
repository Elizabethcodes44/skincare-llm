```python
import pandas as pd, numpy as np, re, json, time, ollama
from rank_bm25 import BM25Okapi

df = pd.read_csv("data/cosing.csv")
df["name"] = df["INCI name"].str.upper().str.strip()
df = df.drop_duplicates("name").reset_index(drop=True)
names = df["name"].tolist()

def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())

bm25 = BM25Okapi([tok(n) for n in names])

start = time.time()
vecs = []
for i in range(0, len(names), 256):
    vecs += ollama.embed(model="bge-m3", input=names[i:i + 256])["embeddings"]
E = np.array(vecs, dtype=np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)

np.save("data/cosing_name_emb.npy", E)
df.to_parquet("data/cosing_index.parquet")
print("Indexed", len(names), "CosIng ingredients in", int(time.time() - start), "seconds")
```

    Indexed 30079 CosIng ingredients in 359 seconds



```python
good = pd.read_parquet("data/products_split.parquet")
v = good[good["split"] == "val"]
pairs = {}
for ings, matched in zip(v["ings"], v["matched"]):
    for raw, gold in zip(ings, matched):
        if gold is not None:
            pairs[raw.strip()] = gold
queries = list(pairs.items())
hard = [(q, g) for q, g in queries if q.upper().strip() != g]
name_idx = {n: i for i, n in enumerate(names)}
print("Test queries:", len(queries), "| hard ones (label name differs from CosIng):", len(hard))

def bm25_rank(qs, k=20):
    return [list(np.argsort(-bm25.get_scores(tok(q)))[:k]) for q in qs]

def dense_rank(qs, k=20):
    out = []
    for i in range(0, len(qs), 100):
        Q = np.array(ollama.embed(model="bge-m3", input=qs[i:i + 100])["embeddings"], dtype=np.float32)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        out += [list(np.argsort(-row)[:k]) for row in Q @ E.T]
    return out

def hybrid_rank(a, b, k=20):
    out = []
    for ra, rb in zip(a, b):
        s = {}
        for ranking in (ra, rb):
            for r, i in enumerate(ranking):
                s[i] = s.get(i, 0) + 1 / (60 + r)
        out.append(sorted(s, key=lambda i: -s[i])[:k])
    return out

def evaluate(rankings, qs_gold):
    r1 = r4 = mrr = 0
    for ranking, (_, g) in zip(rankings, qs_gold):
        gi = name_idx[g]
        if gi in ranking:
            pos = ranking.index(gi)
            r1 += pos == 0; r4 += pos < 4; mrr += 1 / (pos + 1)
    n = len(qs_gold)
    return {"Recall@1": round(r1 / n, 3), "Recall@4": round(r4 / n, 3), "MRR": round(mrr / n, 3)}

for label, qs in [("ALL", queries), ("HARD", hard)]:
    texts = [q for q, _ in qs]
    b = bm25_rank(texts)
    d = dense_rank(texts)
    h = hybrid_rank(b, d)
    print(f"\n{label} ({len(qs)} queries)")
    print("  BM25:  ", evaluate(b, qs))
    print("  Dense: ", evaluate(d, qs))
    print("  Hybrid:", evaluate(h, qs))
```

    Test queries: 981 | hard ones (label name differs from CosIng): 164
    
    ALL (981 queries)
      BM25:   {'Recall@1': 0.949, 'Recall@4': 0.992, 'MRR': 0.971}
      Dense:  {'Recall@1': 0.945, 'Recall@4': 0.987, 'MRR': 0.963}
      Hybrid: {'Recall@1': 0.977, 'Recall@4': 0.992, 'MRR': 0.984}
    
    HARD (164 queries)
      BM25:   {'Recall@1': 0.848, 'Recall@4': 0.951, 'MRR': 0.901}
      Dense:  {'Recall@1': 0.787, 'Recall@4': 0.927, 'MRR': 0.852}
      Hybrid: {'Recall@1': 0.909, 'Recall@4': 0.951, 'MRR': 0.932}



```python
fm = pd.read_csv("data/formulas.csv", index_col=0)["formula"].to_dict()
df_idx = df.set_index("name")
ings_by_code = dict(zip(good["code"].astype(str), good["ings"]))

def retrieve_many(qs):
    h = hybrid_rank(bm25_rank(qs), dense_rank(qs))
    return [names[r[0]] for r in h]

def context_for(ings):
    ings = [x.strip() for x in ings]
    top = retrieve_many(ings)
    lines, seen = [], set()
    for raw, n in zip(ings, top):
        if n in seen:
            continue
        seen.add(n)
        f = df_idx.loc[n, "Function"]
        line = f"- {raw} -> {n}: functions: {f if isinstance(f, str) else 'none'}"
        if isinstance(fm.get(n), str):
            line += f"; formula: {fm[n]}"
        lines.append(line)
    return "Reference entries from the EU CosIng database (best match for each label name):\n" + "\n".join(lines)

val = [json.loads(l) for l in open("data/val.jsonl", encoding="utf-8")]
VAL20 = val[:20]
contexts = {e["code"]: context_for(ings_by_code[e["code"]]) for e in VAL20}
print(contexts[VAL20[0]["code"]])
```

    Reference entries from the EU CosIng database (best match for each label name):
    - Aqua -> AQUA: functions: SOLVENT; formula: H2O
    - Cocos Nucifera Oil (Kokosöl) -> COCOS NUCIFERA OIL: functions: FRAGRANCE, HAIR CONDITIONING, PERFUMING, SKIN CONDITIONING
    - Simmondsia Chinensis Seed Oil (Jojobaöl) -> SIMMONDSIA CHINENSIS SEED OIL: functions: HAIR CONDITIONING, SKIN CONDITIONING, SKIN CONDITIONING - EMOLLIENT
    - Alcohol -> ALCOHOL: functions: ANTIFOAMING, ANTIMICROBIAL, ASTRINGENT, FRAGRANCE, SOLVENT, VISCOSITY CONTROLLING; formula: C2H6O
    - Persea Gratissima Oil (Avocadoöl) -> PERSEA GRATISSIMA OIL: functions: SKIN CONDITIONING
    - Cannabis Sativa Seed Oil (Hanföl) -> CANNABIS SATIVA SEED OIL: functions: SKIN CONDITIONING, SKIN CONDITIONING - EMOLLIENT
    - Pogostemon Cablin Leaf Oil (Patchouliöl) -> POGOSTEMON CABLIN LEAF OIL: functions: FRAGRANCE
    - Citrus Aurantifolia Oil (Limonenöl) -> CITRUS AURANTIFOLIA OIL: functions: CLEANSING, FRAGRANCE, HAIR CONDITIONING, PERFUMING, SKIN CONDITIONING, TONIC
    - Quillaja Saponaria Wood Extract -> QUILLAJA SAPONARIA WOOD EXTRACT: functions: SKIN CONDITIONING
    - Xanthan Gum -> XANTHAN GUM: functions: BINDING, EMULSION STABILISING, GEL FORMING, SKIN CONDITIONING, SURFACTANT - CLEANSING, SURFACTANT - EMULSIFYING, VISCOSITY CONTROLLING
    - Tocopherol (Vitamin E) -> TOCOPHEROL: functions: ANTIOXIDANT, FRAGRANCE, SKIN CONDITIONING - MISCELLANEOUS, SKIN CONDITIONING - OCCLUSIVE
    - Limonene -> LIMONENE: functions: DEODORANT, PERFUMING, SOLVENT; formula: C10H16
    - Linalool -> LINALOOL: functions: DEODORANT, PERFUMING; formula: C10H18O
    - Citral -> CITRAL: functions: FLAVOURING, FRAGRANCE, PERFUMING; formula: C10H16O
    - Geraniol -> GERANIOL: functions: PERFUMING, TONIC; formula: C10H18O
    - Coumarin -> COUMARIN: functions: PERFUMING; formula: C9H6O2



```python
import os, shutil
os.environ["CC"] = shutil.which("gcc")
from unsloth import FastLanguageModel
import torch

model, tokenizer = FastLanguageModel.from_pretrained("outputs/lora_run2", max_seq_length=4096, load_in_4bit=True)
FastLanguageModel.for_inference(model)

def generate(messages, max_new_tokens=2048):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(input_ids=inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)

LINE = re.compile(r"^-\s*([^:\n]+?)\s*:\s*([^|\n]*)", re.M)
def clean(x):
    return x.strip().upper().rstrip(".")

def parse(text):
    roles = {}
    for name, r in LINE.findall(text):
        if name.strip().upper().startswith("NOT FOUND"):
            continue
        roles[clean(name)] = {x.strip().lower() for x in r.split(",") if x.strip()}
    m = re.search(r"Possible irritants:\s*(.*)", text)
    irritants = set()
    if m and not m.group(1).strip().lower().startswith("none"):
        irritants = {clean(x) for x in m.group(1).split(",") if x.strip()}
    v = re.search(r"Verdict:\s*(\w+)", text)
    return roles, irritants, (v.group(1).lower() if v else None)

def score(outputs, examples):
    tp = fp = fn = itp = ifp = ifn = verdict_ok = fmt_ok = covered = total_ing = 0
    for out, e in zip(outputs, examples):
        g_roles, g_irr, g_v = parse(e["completion"][0]["content"])
        p_roles, p_irr, p_v = parse(out)
        gold = {(n, r) for n, rs in g_roles.items() for r in rs}
        pred = {(n, r) for n, rs in p_roles.items() if n in g_roles for r in rs}
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
        itp += len(g_irr & p_irr); ifp += len(p_irr - g_irr); ifn += len(g_irr - p_irr)
        verdict_ok += (p_v == g_v)
        fmt_ok += bool(p_roles) and p_v is not None and "Possible irritants:" in out
        covered += len(set(p_roles) & set(g_roles)); total_ing += len(g_roles)
    n = len(examples)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    ip = itp / max(itp + ifp, 1); ir = itp / max(itp + ifn, 1)
    return {"role_F1": round(2 * p * r / max(p + r, 1e-9), 3),
            "irritant_precision": round(ip, 3), "irritant_recall": round(ir, 3),
            "verdict_accuracy": round(verdict_ok / n, 3), "format_ok": round(fmt_ok / n, 3),
            "ingredients_covered": round(covered / max(total_ing, 1), 3)}

def with_rag(e):
    system, user = e["prompt"]
    return [system, {"role": "user", "content": contexts[e["code"]] + "\n\n" + user["content"]}]

def run(condition, use_adapter=True):
    outs, start = [], time.time()
    for i, e in enumerate(VAL20):
        if use_adapter:
            outs.append(generate(with_rag(e)))
        else:
            with model.disable_adapter():
                outs.append(generate(with_rag(e)))
        print(f"{condition}: {i + 1}/20 ({int(time.time() - start)} s)")
    with open(f"results/{condition}.jsonl", "w", encoding="utf-8") as f:
        for out, e in zip(outs, VAL20):
            f.write(json.dumps({"code": e["code"], "output": out}, ensure_ascii=False) + "\n")
    return outs

base_rag = run("val20_base_rag", use_adapter=False)
ft_rag = run("val20_qlora_run2_rag", use_adapter=True)

print("\nBASE zero-shot (earlier): role_F1 0.479")
print("BASE + RAG:              ", score(base_rag, VAL20))
print("FINE-TUNED (earlier):     role_F1 0.962")
print("FINE-TUNED + RAG:        ", score(ft_rag, VAL20))
```

    🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.


    /home/meta8/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    W1221 17:07:06.933000 2588 site-packages/torch/utils/_pytree.py:630] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
    W1221 17:07:06.957000 2588 site-packages/torch/utils/_pytree.py:630] <enum 'ScaleCalculationMode'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.


    Unsloth: xformers does not load with torch 2.14.1+cu130, using PyTorch attention (UNSLOTH_ENABLE_LOGGING=1 for the fix).
    🦥 Unsloth Zoo will now patch everything to make training faster!
    ==((====))==  Unsloth 2026.11.13: Fast Qwen3 patching. Transformers: 5.17.0.
       \\   /|    NVIDIA GeForce RTX 3060. Num GPUs = 1. Max memory: 12.0 GB. Platform: Linux.
    O^O/ \_/ \    Torch: 2.14.1+cu130. CUDA: 8.6. CUDA Toolkit: 13.0. Triton: 3.8.0
    \        /    Bfloat16 = TRUE. FA [Xformers = None. FA2 = False]
     "-____-"     Free license: http://github.com/unslothai/unsloth
    Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!


    Loading weights: 100%|███████████████████████████████████████████████████████████████| 398/398 [00:05<00:00, 78.68it/s]
    Unsloth 2026.11.13 patched 36 layers with 36 QKV layers, 36 O layers and 36 MLP layers.


    Unsloth: compiling each transformer block as one region (Qwen3DecoderLayer).


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 1/20 (13 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 2/20 (30 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 3/20 (47 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 4/20 (67 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 5/20 (85 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 6/20 (95 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 7/20 (106 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 8/20 (119 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 9/20 (140 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 10/20 (151 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 11/20 (178 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 12/20 (195 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 13/20 (220 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 14/20 (233 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 15/20 (249 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 16/20 (265 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 17/20 (280 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 18/20 (296 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 19/20 (313 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_base_rag: 20/20 (326 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 1/20 (13 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 2/20 (35 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 3/20 (54 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 4/20 (78 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 5/20 (96 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 6/20 (110 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 7/20 (121 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 8/20 (138 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 9/20 (171 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 10/20 (186 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 11/20 (226 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 12/20 (247 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 13/20 (280 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 14/20 (303 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 15/20 (326 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 16/20 (342 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 17/20 (360 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 18/20 (384 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_qlora_run2_rag: 19/20 (407 s)
    val20_qlora_run2_rag: 20/20 (424 s)
    
    BASE zero-shot (earlier): role_F1 0.479
    BASE + RAG:               {'role_F1': 0.396, 'irritant_precision': 0.418, 'irritant_recall': 0.569, 'verdict_accuracy': 0.0, 'format_ok': 1.0, 'ingredients_covered': 0.976}
    FINE-TUNED (earlier):     role_F1 0.962
    FINE-TUNED + RAG:         {'role_F1': 0.229, 'irritant_precision': 0.982, 'irritant_recall': 0.948, 'verdict_accuracy': 0.55, 'format_ok': 1.0, 'ingredients_covered': 0.986}



```python
cache = json.load(open("data/pubchem_cache.json"))

def roles_from(f):
    tags = [t.strip() for t in str(f).upper().split(",") if t.strip() and t.strip() != "NAN"]
    roles = []
    if any("HUMECTANT" in t for t in tags): roles.append("humectant")
    if any("EMOLLIENT" in t or "OCCLUSIVE" in t for t in tags): roles.append("emollient")
    if any(t.startswith("SKIN CONDITIONING") and not any(k in t for k in ("EMOLLIENT", "HUMECTANT", "OCCLUSIVE")) for t in tags):
        roles.append("skin conditioning")
    if "SKIN PROTECTING" in tags: roles.append("skin protecting")
    if "PERFUMING" in tags or "FRAGRANCE" in tags: roles.append("fragrance")
    return roles or ["other"]

role_lookup = {n: roles_from(f) for n, f in zip(df["name"], df["Function"])}

FORMULA_SKIP = re.compile(r"PEG-|PPG-|POLY|COPOLYMER|CROSSPOLYMER| SE\b|SILICATE|EXTRACT|OIL|BUTTER|WAX")
IRRITANTS = {
    "PARFUM", "AROMA", "FRAGRANCE", "ALCOHOL DENAT.",
    "AMYL CINNAMAL", "AMYLCINNAMYL ALCOHOL", "ANISE ALCOHOL", "BENZYL ALCOHOL", "BENZYL BENZOATE",
    "BENZYL CINNAMATE", "BENZYL SALICYLATE", "CINNAMAL", "CINNAMYL ALCOHOL", "CITRAL", "CITRONELLOL",
    "COUMARIN", "EUGENOL", "FARNESOL", "GERANIOL", "HEXYL CINNAMAL", "HYDROXYCITRONELLAL",
    "HYDROXYISOHEXYL 3-CYCLOHEXENE CARBOXALDEHYDE", "ISOEUGENOL", "BUTYLPHENYL METHYLPROPIONAL",
    "LIMONENE", "LINALOOL", "METHYL 2-OCTYNOATE", "ALPHA-ISOMETHYL IONONE",
    "EVERNIA PRUNASTRI EXTRACT", "EVERNIA FURFURACEA EXTRACT",
}

def fmt_ing(name):
    line = f"- {name}: {', '.join(role_lookup.get(name, ['other']))}"
    c = cache.get(name)
    if c and c.get("formula") and not FORMULA_SKIP.search(name) and ";" not in str(c.get("iupac")):
        iupac = c.get("iupac")
        line += f" | {c['formula']}" + (f" ({iupac})" if iupac and len(iupac) <= 60 else "")
    return line

def verdict(names):
    hum = any("humectant" in role_lookup.get(n, []) for n in names)
    emo = any("emollient" in role_lookup.get(n, []) for n in names)
    irritants = [n for n in names if n in IRRITANTS]
    lines = ["Possible irritants: " + (", ".join(irritants) if irritants else "none")]
    if hum and emo and not irritants:
        lines.append("Verdict: Good choice for dry skin (has humectants and emollients, no common irritants).")
    elif hum and emo:
        lines.append("Verdict: Can help dry skin (has humectants and emollients), but contains possible irritants for itchy or sensitive skin.")
    else:
        missing = " and ".join(x for x, ok in [("humectants", hum), ("emollients", emo)] if not ok)
        lines.append(f"Verdict: Less suited for dry skin (no {missing}).")
    return "\n".join(lines)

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

uniq = sorted({x.strip() for ings in good["ings"] for x in ings})
top_by_raw = {}
for i in range(0, len(uniq), 200):
    batch = uniq[i:i + 200]
    for q, n in zip(batch, retrieve_many(batch)):
        top_by_raw[q] = n
print("Retrieved", len(top_by_raw), "unique label names")

def context_from(ings):
    lines, seen = [], set()
    for raw in [x.strip() for x in ings]:
        n = top_by_raw[raw]
        if n in seen:
            continue
        seen.add(n)
        f = df_idx.loc[n, "Function"]
        line = f"- {raw} -> {n}: functions: {f if isinstance(f, str) else 'none'}"
        if isinstance(fm.get(n), str):
            line += f"; formula: {fm[n]}"
        lines.append(line)
    return "Reference entries from the EU CosIng database (best match for each label name):\n" + "\n".join(lines)

def build_rag(row):
    seen, names = set(), []
    for x in row["matched"]:
        if x is not None and x not in seen:
            seen.add(x); names.append(x)
    unknown = [x for x, y in zip(row["ings"], row["matched"]) if y is None]
    answer = "\n".join(fmt_ing(n) for n in names)
    if unknown:
        answer += "\n- Not found in CosIng: " + ", ".join(unknown)
    answer += "\n" + verdict(names)
    question = context_from(row["ings"]) + "\n\nAnalyse this moisturiser for dry skin.\nIngredients: " + row["ing_text"].strip()
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
            "completion": [{"role": "assistant", "content": answer}],
            "code": str(row["code"]), "split": row["split"]}

examples = [build_rag(r) for _, r in good.iterrows()]
for split in ["train", "val", "test"]:
    rows = [e for e in examples if e["split"] == split]
    with open(f"data/{split}_rag.jsonl", "w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(split, len(rows), "RAG examples saved")

ex = [e for e in examples if e["split"] == "val"][0]
print("\n--- New answer key for the first validation product ---\n" + ex["completion"][0]["content"])
```

    Retrieved 4417 unique label names
    train 674 RAG examples saved
    val 104 RAG examples saved
    test 124 RAG examples saved
    
    --- New answer key for the first validation product ---
    - AQUA: other | H2O (oxidane)
    - COCOS NUCIFERA OIL: skin conditioning, fragrance
    - SIMMONDSIA CHINENSIS SEED OIL: emollient, skin conditioning
    - ALCOHOL: fragrance | C2H6O (ethanol)
    - PERSEA GRATISSIMA OIL: skin conditioning
    - CANNABIS SATIVA SEED OIL: emollient, skin conditioning
    - POGOSTEMON CABLIN LEAF OIL: fragrance
    - CITRUS AURANTIFOLIA OIL: skin conditioning, fragrance
    - QUILLAJA SAPONARIA WOOD EXTRACT: skin conditioning
    - XANTHAN GUM: skin conditioning
    - TOCOPHEROL: emollient, skin conditioning, fragrance
    - LIMONENE: fragrance | C10H16 (1-methyl-4-prop-1-en-2-ylcyclohexene)
    - LINALOOL: fragrance | C10H18O (3,7-dimethylocta-1,6-dien-3-ol)
    - CITRAL: fragrance | C10H16O ((2E)-3,7-dimethylocta-2,6-dienal)
    - GERANIOL: fragrance | C10H18O ((2E)-3,7-dimethylocta-2,6-dien-1-ol)
    - COUMARIN: fragrance | C9H6O2 (chromen-2-one)
    Possible irritants: LIMONENE, LINALOOL, CITRAL, GERANIOL, COUMARIN
    Verdict: Less suited for dry skin (no humectants).



```python
import pandas as pd, numpy as np, re, json, ollama
from rank_bm25 import BM25Okapi

# --- Load the saved search index ---
df = pd.read_parquet("data/cosing_index.parquet")
names = df["name"].tolist()
E = np.load("data/cosing_name_emb.npy")
def tok(s): return re.findall(r"[a-z0-9]+", s.lower())
bm25 = BM25Okapi([tok(n) for n in names])

# --- Merge functions across duplicate CosIng records ---
raw = pd.read_csv("data/cosing.csv")
raw["name"] = raw["INCI name"].str.upper().str.strip()
def merge(fs):
    tags = []
    for f in fs:
        for t in str(f).split(","):
            t = t.strip()
            if t and t.upper() != "NAN" and t not in tags:
                tags.append(t)
    return ", ".join(tags)
merged = raw.groupby("name")["Function"].apply(merge).to_dict()
n_diff = (raw.groupby("name")["Function"].nunique() > 1).sum()
print("Ingredients with duplicate records that have different functions:", n_diff)

def roles_from(f):
    tags = [t.strip() for t in str(f).upper().split(",") if t.strip()]
    roles = []
    if any("HUMECTANT" in t for t in tags): roles.append("humectant")
    if any("EMOLLIENT" in t or "OCCLUSIVE" in t for t in tags): roles.append("emollient")
    if any(t.startswith("SKIN CONDITIONING") and not any(k in t for k in ("EMOLLIENT", "HUMECTANT", "OCCLUSIVE")) for t in tags):
        roles.append("skin conditioning")
    if "SKIN PROTECTING" in tags: roles.append("skin protecting")
    if "PERFUMING" in tags or "FRAGRANCE" in tags: roles.append("fragrance")
    return roles or ["other"]
role_lookup = {n: roles_from(f) for n, f in merged.items()}

# --- Answer format (same rules as before) ---
cache = json.load(open("data/pubchem_cache.json"))
fm = pd.read_csv("data/formulas.csv", index_col=0)["formula"].to_dict()
FORMULA_SKIP = re.compile(r"PEG-|PPG-|POLY|COPOLYMER|CROSSPOLYMER| SE\b|SILICATE|EXTRACT|OIL|BUTTER|WAX")
IRRITANTS = {
    "PARFUM", "AROMA", "FRAGRANCE", "ALCOHOL DENAT.",
    "AMYL CINNAMAL", "AMYLCINNAMYL ALCOHOL", "ANISE ALCOHOL", "BENZYL ALCOHOL", "BENZYL BENZOATE",
    "BENZYL CINNAMATE", "BENZYL SALICYLATE", "CINNAMAL", "CINNAMYL ALCOHOL", "CITRAL", "CITRONELLOL",
    "COUMARIN", "EUGENOL", "FARNESOL", "GERANIOL", "HEXYL CINNAMAL", "HYDROXYCITRONELLAL",
    "HYDROXYISOHEXYL 3-CYCLOHEXENE CARBOXALDEHYDE", "ISOEUGENOL", "BUTYLPHENYL METHYLPROPIONAL",
    "LIMONENE", "LINALOOL", "METHYL 2-OCTYNOATE", "ALPHA-ISOMETHYL IONONE",
    "EVERNIA PRUNASTRI EXTRACT", "EVERNIA FURFURACEA EXTRACT",
}

def fmt_ing(name):
    line = f"- {name}: {', '.join(role_lookup.get(name, ['other']))}"
    c = cache.get(name)
    if c and c.get("formula") and not FORMULA_SKIP.search(name) and ";" not in str(c.get("iupac")):
        iupac = c.get("iupac")
        line += f" | {c['formula']}" + (f" ({iupac})" if iupac and len(iupac) <= 60 else "")
    return line

def verdict(names_):
    hum = any("humectant" in role_lookup.get(n, []) for n in names_)
    emo = any("emollient" in role_lookup.get(n, []) for n in names_)
    irritants = [n for n in names_ if n in IRRITANTS]
    lines = ["Possible irritants: " + (", ".join(irritants) if irritants else "none")]
    if hum and emo and not irritants:
        lines.append("Verdict: Good choice for dry skin (has humectants and emollients, no common irritants).")
    elif hum and emo:
        lines.append("Verdict: Can help dry skin (has humectants and emollients), but contains possible irritants for itchy or sensitive skin.")
    else:
        missing = " and ".join(x for x, ok in [("humectants", hum), ("emollients", emo)] if not ok)
        lines.append(f"Verdict: Less suited for dry skin (no {missing}).")
    return "\n".join(lines)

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

# --- Hybrid search (same as before) ---
def bm25_rank(qs, k=20):
    return [list(np.argsort(-bm25.get_scores(tok(q)))[:k]) for q in qs]
def dense_rank(qs, k=20):
    out = []
    for i in range(0, len(qs), 100):
        Q = np.array(ollama.embed(model="bge-m3", input=qs[i:i + 100])["embeddings"], dtype=np.float32)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        out += [list(np.argsort(-row)[:k]) for row in Q @ E.T]
    return out
def hybrid_rank(a, b, k=20):
    out = []
    for ra, rb in zip(a, b):
        s = {}
        for ranking in (ra, rb):
            for r, i in enumerate(ranking):
                s[i] = s.get(i, 0) + 1 / (60 + r)
        out.append(sorted(s, key=lambda i: -s[i])[:k])
    return out

good = pd.read_parquet("data/products_split.parquet")
uniq = sorted({x.strip() for ings in good["ings"] for x in ings})
top_by_raw = {}
for i in range(0, len(uniq), 200):
    batch = uniq[i:i + 200]
    for q, h in zip(batch, hybrid_rank(bm25_rank(batch), dense_rank(batch))):
        top_by_raw[q] = names[h[0]]
print("Retrieved", len(top_by_raw), "label names")

def context_from(ings):
    lines, seen = [], set()
    for r in [x.strip() for x in ings]:
        n = top_by_raw[r]
        if n in seen:
            continue
        seen.add(n)
        line = f"- {r} -> {n}: functions: {merged.get(n) or 'none'}"
        if isinstance(fm.get(n), str):
            line += f"; formula: {fm[n]}"
        lines.append(line)
    return "Reference entries from the EU CosIng database (best match for each label name):\n" + "\n".join(lines)

def build_rag(row):
    seen, nm = set(), []
    for x in row["matched"]:
        if x is not None and x not in seen:
            seen.add(x); nm.append(x)
    unknown = [x for x, y in zip(row["ings"], row["matched"]) if y is None]
    answer = "\n".join(fmt_ing(n) for n in nm)
    if unknown:
        answer += "\n- Not found in CosIng: " + ", ".join(unknown)
    answer += "\n" + verdict(nm)
    question = context_from(row["ings"]) + "\n\nAnalyse this moisturiser for dry skin.\nIngredients: " + row["ing_text"].strip()
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
            "completion": [{"role": "assistant", "content": answer}],
            "code": str(row["code"]), "split": row["split"]}

examples = [build_rag(r) for _, r in good.iterrows()]
for split in ["train", "val", "test"]:
    rows = [e for e in examples if e["split"] == split]
    with open(f"data/{split}_rag.jsonl", "w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(split, len(rows), "RAG examples saved")

for n in ["STEARIC ACID", "GLYCINE SOJA OIL", "POGOSTEMON CABLIN LEAF OIL", "TOCOPHEROL"]:
    print(n, "->", role_lookup.get(n), "|", merged.get(n))
```

    Ingredients with duplicate records that have different functions: 1
    Retrieved 4417 label names
    train 674 RAG examples saved
    val 104 RAG examples saved
    test 124 RAG examples saved
    STEARIC ACID -> ['fragrance'] | CLEANSING, EMULSION STABILISING, FRAGRANCE, REFATTING, SURFACTANT - CLEANSING, SURFACTANT - EMULSIFYING
    GLYCINE SOJA OIL -> ['emollient', 'skin conditioning', 'fragrance'] | PERFUMING, SKIN CONDITIONING, SKIN CONDITIONING - EMOLLIENT
    POGOSTEMON CABLIN LEAF OIL -> ['fragrance'] | FRAGRANCE
    TOCOPHEROL -> ['emollient', 'skin conditioning', 'fragrance'] | ANTIOXIDANT, FRAGRANCE, SKIN CONDITIONING - MISCELLANEOUS, SKIN CONDITIONING - OCCLUSIVE



```python

```
