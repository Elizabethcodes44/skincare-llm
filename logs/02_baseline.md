```python
import os, shutil
os.environ["CC"] = shutil.which("gcc")
print("Compiler:", os.environ["CC"])

from unsloth import FastLanguageModel
import json, torch

model, tokenizer = FastLanguageModel.from_pretrained(
    "unsloth/Qwen3-4B-Instruct-2507", max_seq_length=4096, load_in_4bit=True)
FastLanguageModel.for_inference(model)

print("Model loaded. GPU memory used:", round(torch.cuda.memory_allocated() / 1e9, 1), "GB")
```

    Compiler: /home/meta8/miniconda3/envs/skincare-llm/bin/gcc
    🦥 Unsloth: Will patch your computer to enable 2x faster free finetuning.


    /home/meta8/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    W1216 12:40:03.762000 1017 site-packages/torch/utils/_pytree.py:630] <enum 'KernelPreference'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.
    W1216 12:40:03.783000 1017 site-packages/torch/utils/_pytree.py:630] <enum 'ScaleCalculationMode'> is an Enum subclass and is now natively supported by torch.compile as an opaque value type. Calling register_constant() on Enum subclasses is deprecated and will be an error in a future release.


    Unsloth: xformers does not load with torch 2.14.1+cu130, using PyTorch attention (UNSLOTH_ENABLE_LOGGING=1 for the fix).
    🦥 Unsloth Zoo will now patch everything to make training faster!
    ==((====))==  Unsloth 2026.11.13: Fast Qwen3 patching. Transformers: 5.17.0.
       \\   /|    NVIDIA GeForce RTX 3060. Num GPUs = 1. Max memory: 12.0 GB. Platform: Linux.
    O^O/ \_/ \    Torch: 2.14.1+cu130. CUDA: 8.6. CUDA Toolkit: 13.0. Triton: 3.8.0
    \        /    Bfloat16 = TRUE. FA [Xformers = None. FA2 = False]
     "-____-"     Free license: http://github.com/unslothai/unsloth
    Unsloth: Fast downloading is enabled - ignore downloading bars which are red colored!


    Loading weights: 100%|██████████████████████████████████████████████████████████████| 398/398 [00:01<00:00, 303.47it/s]


    Model loaded. GPU memory used: 3.6 GB



```python
import re, os, time

val = [json.loads(l) for l in open("data/val.jsonl", encoding="utf-8")]
train = [json.loads(l) for l in open("data/train.jsonl", encoding="utf-8")]
os.makedirs("results", exist_ok=True)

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

shots = sorted(train, key=lambda e: len(e["completion"][0]["content"]))[:2]

def run(condition, examples, few_shot=False):
    outputs = []
    start = time.time()
    for i, e in enumerate(examples):
        system, user = e["prompt"]
        messages = [system]
        if few_shot:
            for s in shots:
                messages += [s["prompt"][1], s["completion"][0]]
        messages.append(user)
        outputs.append(generate(messages))
        print(f"{condition}: {i + 1}/{len(examples)} done ({int(time.time() - start)} s)")
    with open(f"results/{condition}.jsonl", "w", encoding="utf-8") as f:
        for out, e in zip(outputs, examples):
            f.write(json.dumps({"code": e["code"], "output": out}, ensure_ascii=False) + "\n")
    return outputs

VAL20 = val[:20]
zero = run("val20_zero_shot", VAL20)
few = run("val20_few_shot", VAL20, few_shot=True)

print("\nZERO-SHOT:", score(zero, VAL20))
print("FEW-SHOT: ", score(few, VAL20))
print("\n--- Example zero-shot answer ---\n", zero[0][:1500])
```

    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 1/20 done (8 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 2/20 done (29 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 3/20 done (44 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 4/20 done (67 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 5/20 done (85 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 6/20 done (94 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 7/20 done (107 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 8/20 done (122 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 9/20 done (143 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 10/20 done (154 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 11/20 done (183 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 12/20 done (199 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 13/20 done (226 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 14/20 done (244 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 15/20 done (261 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 16/20 done (276 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 17/20 done (291 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 18/20 done (309 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 19/20 done (327 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_zero_shot: 20/20 done (339 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 1/20 done (9 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 2/20 done (21 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 3/20 done (32 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 4/20 done (46 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 5/20 done (57 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 6/20 done (64 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 7/20 done (111 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 8/20 done (120 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 9/20 done (136 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 10/20 done (143 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 11/20 done (160 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 12/20 done (185 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 13/20 done (203 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 14/20 done (219 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 15/20 done (229 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 16/20 done (238 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 17/20 done (246 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 18/20 done (265 s)


    Both `max_new_tokens` (=2048) and `max_length`(=262144) seem to have been set. `max_new_tokens` will take precedence. Please refer to the documentation for more information. (https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)


    val20_few_shot: 19/20 done (283 s)
    val20_few_shot: 20/20 done (290 s)
    
    ZERO-SHOT: {'role_F1': 0.479, 'irritant_precision': 0.619, 'irritant_recall': 0.672, 'verdict_accuracy': 0.0, 'format_ok': 1.0, 'ingredients_covered': 0.906}
    FEW-SHOT:  {'role_F1': 0.461, 'irritant_precision': 0.71, 'irritant_recall': 0.845, 'verdict_accuracy': 0.0, 'format_ok': 0.95, 'ingredients_covered': 0.849}
    
    --- Example zero-shot answer ---
     - Aqua: skin conditioning | H₂O  
    - Cocos Nucifera Oil: emollient, skin conditioning | cocos nucifera oil  
    - Simmondsia Chinensis Seed Oil: emollient, skin conditioning | simmondsia chinensis seed oil  
    - Alcohol: skin protecting, other | ethanol  
    - Persea Gratissima Oil: emollient, skin conditioning | persea gratissima oil  
    - Cannabis Sativa Seed Oil: emollient, skin conditioning | cannabis sativa seed oil  
    - Pogostemon Cablin Leaf Oil: fragrance, other | pogostemon cablin leaf oil  
    - Citrus Aurantifolia Oil: fragrance, other | citrus aurantifolia oil  
    - Quillaja Saponaria Wood Extract: skin conditioning, skin protecting | quillaja saponaria wood extract  
    - Xanthan Gum: skin conditioning | xanthan gum  
    - Tocopherol: skin protecting, skin conditioning | tocopherol  
    - Limonene: fragrance, other | limonene  
    - Linalool: fragrance, fragrance allergen | linalool  
    - Citral: fragrance, fragrance allergen | citral  
    - Geraniol: fragrance, fragrance allergen | geraniol  
    - Coumarin: fragrance, fragrance allergen | coumarin  
    
    - Not found in CosIng: none  
    
    Possible irritants: Linalool, Citral, Geraniol, Coumarin  
    
    Verdict: Suitable for dry skin, with strong emollient and conditioning support from oils, but contains fragrance allergens and alcohol (which can be drying) — use with caution, especially in sensitive or very dry skin types.



```python

```
