```python
import pandas as pd
from datasets import load_dataset

cosing = load_dataset("nad949/CosIng")
print(cosing)
```

    /home/meta8/miniconda3/envs/skincare-llm/lib/python3.11/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.


    DatasetDict({
        train: Dataset({
            features: ['COSING Ref No', 'INCI name', 'INN name', 'Ph. Eur. Name', 'CAS No', 'EC No', 'Chem/IUPAC Name / Description', 'Restriction', 'Function', 'Update Date'],
            num_rows: 30080
        })
    })



```python
import os
os.makedirs("data", exist_ok=True)

df = cosing["train"].to_pandas()
df.to_csv("data/cosing.csv", index=False)

func = df["Function"].fillna("").str.upper()
df["humectant"] = func.str.contains("HUMECTANT")
df["emollient"] = func.str.contains("EMOLLIENT")
df["occlusive"] = func.str.contains("OCCLUSIVE")
df["perfuming"] = func.str.contains("PERFUMING")

print("Humectants:", df["humectant"].sum())
print("Emollients:", df["emollient"].sum())
print("Occlusives:", df["occlusive"].sum())
print("Perfuming:", df["perfuming"].sum())
print(df[df["humectant"]][["INCI name", "Function"]].head(10))
```

    Humectants: 2279
    Emollients: 3339
    Occlusives: 26
    Perfuming: 2711
                                                INCI name  \
    22  (ADONIS AMURENSIS/AKEBIA QUINATA/ALBIZIA JULIB...   
    28  (ANGELICA GIGAS/CNIDIUM OFFICINALE/PAEONIA LAC...   
    29  (ANGELICA GIGAS/GLYCYRRHIZA URALENSIS/REHMANNI...   
    33  (ARCTIUM LAPPA/CARROT/COLOCASIA ESCULENTA/DIOS...   
    35  (ARNICA MONTANA/ARTEMISIA CAPILLARIS/CALENDULA...   
    36  (ARNICA MONTANA/ARTEMISIA CAPILLARIS/CALENDULA...   
    37  (ARNICA MONTANA/CALENDULA OFFICINALIS/MATRICAR...   
    45   (BIFIDOBACTERIUM LYSATE & POLOXAMER 407) EXTRACT   
    56  (CODONOPSIS TANGSHEN/DIOSCOREA JAPONICA) ROOT/...   
    58  (CRYPTOMERIA JAPONICA/CHAMAECYPARIS OBTUSA) ST...   
    
                                                 Function  
    22     SKIN CONDITIONING - HUMECTANT, SKIN PROTECTING  
    28  SKIN CONDITIONING - EMOLLIENT, SKIN CONDITIONI...  
    29      HUMECTANT, SKIN CONDITIONING, SKIN PROTECTING  
    33  HUMECTANT, SKIN CONDITIONING - HUMECTANT, SKIN...  
    35                      SKIN CONDITIONING - HUMECTANT  
    36                      SKIN CONDITIONING - HUMECTANT  
    37                      SKIN CONDITIONING - HUMECTANT  
    45                      SKIN CONDITIONING - HUMECTANT  
    56      HUMECTANT, SKIN CONDITIONING, SKIN PROTECTING  
    58              ANTIMICROBIAL, ANTIOXIDANT, HUMECTANT  



```python
from huggingface_hub import hf_hub_download

path = hf_hub_download("openfoodfacts/product-database", "beauty.parquet",
                       repo_type="dataset", local_dir="data")
obf = pd.read_parquet(path)
print(obf.shape)
print(obf.columns.tolist())
```

    (83179, 91)
    ['additives_n', 'additives_tags', 'allergens_tags', 'brands_tags', 'brands', 'categories', 'categories_tags', 'checkers_tags', 'cities_tags', 'code', 'complete', 'completeness', 'correctors_tags', 'countries_tags', 'created_t', 'creator', 'data_quality_errors_tags', 'data_quality_info_tags', 'data_quality_warnings_tags', 'data_sources_tags', 'editors', 'emb_codes_tags', 'emb_codes', 'entry_dates_tags', 'generic_name', 'images', 'informers_tags', 'ingredients_analysis_tags', 'ingredients_from_palm_oil_n', 'ingredients_n', 'ingredients_original_tags', 'ingredients_percent_analysis', 'ingredients_tags', 'ingredients_text', 'ingredients_with_specified_percent_n', 'ingredients_with_unspecified_percent_n', 'ingredients', 'known_ingredients_n', 'labels_tags', 'labels', 'lang', 'languages_tags', 'last_edit_dates_tags', 'last_editor', 'last_image_t', 'last_modified_by', 'last_modified_t', 'last_updated_t', 'link', 'main_countries_tags', 'manufacturing_places_tags', 'manufacturing_places', 'max_imgid', 'minerals_tags', 'misc_tags', 'nucleotides_tags', 'nutrient_levels_tags', 'nutrition_data_per', 'obsolete', 'origins_tags', 'origins', 'owner_fields', 'owner', 'packagings_complete', 'packaging_recycling_tags', 'packaging_shapes_tags', 'packaging_tags', 'packaging_text', 'packaging', 'packagings', 'photographers', 'popularity_key', 'popularity_tags', 'product_name', 'product_quantity_unit', 'product_quantity', 'purchase_places_tags', 'quantity', 'rev', 'scans_n', 'serving_quantity', 'serving_size', 'states_tags', 'stores_tags', 'stores', 'traces_tags', 'unique_scans_n', 'unknown_ingredients_n', 'unknown_nutrients_tags', 'vitamins_tags', 'schema_version']



```python
for name in ["GLYCERIN", "PETROLATUM", "DIMETHICONE", "PARAFFINUM LIQUIDUM",
             "MINERAL OIL", "LANOLIN", "CERA ALBA", "BUTYROSPERMUM PARKII BUTTER"]:
    print(name, "->", df.loc[df["INCI name"] == name, "Function"].values)

print("\n--- Example ingredient list ---")
print(obf["ingredients_text"].dropna().iloc[0])

print("\n--- Top categories ---")
print(obf["categories_tags"].explode().value_counts().head(30))

print("\n--- Top countries ---")
print(obf["countries_tags"].explode().value_counts().head(10))
```

    GLYCERIN -> <ArrowStringArray>
    ['DENATURANT, HAIR CONDITIONING, HUMECTANT, ORAL CARE, PERFUMING, SKIN CONDITIONING, SKIN PROTECTING, SOLVENT, VISCOSITY CONTROLLING']
    Length: 1, dtype: str
    PETROLATUM -> <ArrowStringArray>
    ['ANTISTATIC, SKIN CONDITIONING - EMOLLIENT']
    Length: 1, dtype: str
    DIMETHICONE -> <ArrowStringArray>
    ['ANTIFOAMING, SKIN CONDITIONING, SKIN CONDITIONING - EMOLLIENT, SKIN PROTECTING']
    Length: 1, dtype: str
    PARAFFINUM LIQUIDUM -> <ArrowStringArray>
    ['ANTISTATIC, SKIN CONDITIONING - EMOLLIENT, SKIN PROTECTING, SOLVENT']
    Length: 1, dtype: str
    MINERAL OIL -> <ArrowStringArray>
    []
    Length: 0, dtype: str
    LANOLIN -> <ArrowStringArray>
    ['ANTISTATIC, HAIR CONDITIONING, SKIN CONDITIONING, SKIN CONDITIONING - EMOLLIENT, SURFACTANT - CLEANSING, SURFACTANT - EMULSIFYING']
    Length: 1, dtype: str
    CERA ALBA -> <ArrowStringArray>
    ['FILM FORMING, PERFUMING, SKIN CONDITIONING - EMOLLIENT, SURFACTANT - EMULSIFYING']
    Length: 1, dtype: str
    BUTYROSPERMUM PARKII BUTTER -> <ArrowStringArray>
    ['SKIN CONDITIONING, VISCOSITY CONTROLLING']
    Length: 1, dtype: str
    
    --- Example ingredient list ---
    []
    
    --- Top categories ---
    categories_tags
    en:open-beauty-facts          4678
    en:hygiene                    4590
    en:non-food-products          4250
    en:cosmetic-products          3984
    en:hair                       2596
    nl:Beauty                     1968
    en:shampoos                   1957
    en:face                       1356
    nl:Verzorging                 1254
    en:deodorants                 1176
    en:body                       1142
    en:showers-and-baths          1023
    en:toothpastes                1002
    en:soaps                       976
    en:makeup                      975
    en:shower-gels                 851
    en:suncare                     766
    en:in-sun-protections          692
    en:Cosmetics                   690
    en:non-open-products-facts     646
    en:sunscreen                   641
    nl:Parfum                      618
    nl:Make-up                     525
    en:facial-creams               508
    en:hair-care                   503
    en:perfumes                    465
    nl:Skincare                    439
    en:body-creams                 431
    en:hand-creams                 365
    en:accessories                 364
    Name: count, dtype: int64
    
    --- Top countries ---
    countries_tags
    en:france            21760
    en:germany            7983
    en:united-states      6297
    en:morocco            5891
    en:netherlands        5240
    en:spain              3794
    en:united-kingdom     2755
    en:india              2414
    en:italy              1978
    en:australia          1969
    Name: count, dtype: int64



```python
import re

def get_text(x):
    if isinstance(x, str):
        return x
    try:
        for d in x:
            if d.get("text"):
                return d["text"]
    except TypeError:
        pass
    return None

obf["ing_text"] = obf["ingredients_text"].apply(get_text)

def is_moisturiser(tags):
    try:
        joined = " ".join(tags).lower()
    except TypeError:
        return False
    return bool(re.search(r"cream|lotion|moistur|balm|butter|body-milk", joined)) and "sun" not in joined

obf["moist"] = obf["categories_tags"].apply(is_moisturiser)
m = obf[obf["moist"] & obf["ing_text"].notna()]

print("Moisturisers with ingredient lists:", len(m))
print("\nExample structure:", obf["ingredients_text"].dropna().iloc[5])
print("\nExample list:\n", m["ing_text"].iloc[0])
m.to_parquet("data/moisturisers.parquet")

```

    Moisturisers with ingredient lists: 1533
    
    Example structure: []
    
    Example list:
     Aqua, Cocos Nucifera Oil (Kokosöl), Simmondsia Chinensis Seed Oil (Jojobaöl), Alcohol, Persea Gratissima Oil (Avocadoöl), Cannabis Sativa Seed Oil (Hanföl), Pogostemon Cablin Leaf Oil (Patchouliöl), Citrus Aurantifolia Oil (Limonenöl), Quillaja Saponaria Wood Extract, Xanthan Gum, Tocopherol (Vitamin E), Limonene, Linalool, Citral, Geraniol, Coumarin



```python
from collections import Counter

cos_names = set(df["INCI name"].str.upper().str.strip())

SYN = {
    "WATER": "AQUA", "MINERAL OIL": "PARAFFINUM LIQUIDUM",
    "FRAGRANCE": "PARFUM", "PERFUME": "PARFUM",
    "SHEA BUTTER": "BUTYROSPERMUM PARKII BUTTER", "VITAMIN E": "TOCOPHEROL",
}

def split_ings(text):
    text = re.sub(r"^\s*(ingredients?|ingrédients|inci|zutaten)\s*:\s*", "", text, flags=re.I)
    parts, depth, cur = [], 0, ""
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]

def normalise(name):
    n = name.upper().replace("*", "").strip(" .;")
    n = SYN.get(n, n)
    if n in cos_names:
        return n
    n2 = re.sub(r"\s*\(.*?\)\s*", " ", n).strip()
    n2 = SYN.get(n2, n2)
    if n2 in cos_names:
        return n2
    for piece in re.split(r"\s*/\s*", n2):
        piece = SYN.get(piece, piece)
        if piece in cos_names:
            return piece
    return None

m = m.copy()
m["ings"] = m["ing_text"].apply(split_ings)
m["matched"] = m["ings"].apply(lambda xs: [normalise(x) for x in xs])
m["match_rate"] = m["matched"].apply(lambda xs: sum(x is not None for x in xs) / max(len(xs), 1))

print("Products with at least 90% matched:", (m["match_rate"] >= 0.9).sum())
print("Products with at least 80% matched:", (m["match_rate"] >= 0.8).sum())

unmatched = Counter(x.upper() for xs, ms in zip(m["ings"], m["matched"]) for x, y in zip(xs, ms) if y is None)
print("\nMost common unmatched names:")
for name, count in unmatched.most_common(30):
    print(count, name)

m.to_parquet("data/moisturisers_matched.parquet")
```

    Products with at least 90% matched: 924
    Products with at least 80% matched: 1128
    
    Most common unmatched names:
    72 1
    70 2-HEXANEDIOL
    67 ALCOHOL DENAT.
    15 ALCOHOL DENAT
    15 ALPHA-ISOMETHYL LONONE
    11 GLYCERINE
    11 HELIANTHUS ANNUS SEED OIL
    10 EAU
    10 METHYL PARABEN
    9 PURIFIED WATER
    9 CAPRIC TRIGLYCERIDE
    9 FLAVOR
    8 BUTYROSPERMUM PARKII (SHEA BUTTER)
    8 PROPYL PARABEN
    8 HELIANTHUS ANNUS (SUNFLOWER) SEED OIL
    7 CARBOPOL
    7 EMULSIFYING WAX
    7 OLIVE FRUIT OIL
    7 JOJOBA SEED OIL
    7 TETRASILOXANE
    6 STEARATE
    6 GLYCÉRINE
    6 XANTHAN
    6 ALCOHOL* DENAT.
    6 SWEET ALMOND OIL
    6 CARL-FRIEDRICH-GAUSS-STR. 2
    6 APRICOT KERNEL OIL
    5 CAPRYLIC / CAPRIC TRIGLYCERIDE
    5 ACIDE HYALURONIQUE
    5 CAPRYLIC TRIGLYCERIDE



```python
SYN = {
    "WATER": "AQUA", "EAU": "AQUA", "PURIFIED WATER": "AQUA", "AQUA/WATER": "AQUA", "WATER/AQUA": "AQUA",
    "MINERAL OIL": "PARAFFINUM LIQUIDUM",
    "FRAGRANCE": "PARFUM", "PERFUME": "PARFUM", "FLAVOR": "AROMA",
    "SHEA BUTTER": "BUTYROSPERMUM PARKII BUTTER", "BUTYROSPERMUM PARKII": "BUTYROSPERMUM PARKII BUTTER",
    "VITAMIN E": "TOCOPHEROL",
    "ALCOHOL DENAT": "ALCOHOL DENAT.",
    "ALPHA-ISOMETHYL LONONE": "ALPHA-ISOMETHYL IONONE",
    "GLYCERINE": "GLYCERIN", "GLYCÉRINE": "GLYCERIN",
    "HELIANTHUS ANNUS SEED OIL": "HELIANTHUS ANNUUS SEED OIL",
    "METHYL PARABEN": "METHYLPARABEN", "PROPYL PARABEN": "PROPYLPARABEN",
    "CAPRIC TRIGLYCERIDE": "CAPRYLIC/CAPRIC TRIGLYCERIDE",
    "CAPRYLIC TRIGLYCERIDE": "CAPRYLIC/CAPRIC TRIGLYCERIDE",
    "CARBOPOL": "CARBOMER", "XANTHAN": "XANTHAN GUM",
    "OLIVE FRUIT OIL": "OLEA EUROPAEA FRUIT OIL",
    "JOJOBA SEED OIL": "SIMMONDSIA CHINENSIS SEED OIL",
    "SWEET ALMOND OIL": "PRUNUS AMYGDALUS DULCIS OIL",
    "APRICOT KERNEL OIL": "PRUNUS ARMENIACA KERNEL OIL",
    "ACIDE HYALURONIQUE": "HYALURONIC ACID",
}

missing = [v for v in set(SYN.values()) if v not in cos_names]
print("Synonym targets NOT found in CosIng:", missing)

def split_ings(text):
    text = re.sub(r"^\s*(ingredients?|ingrédients|inci|zutaten)\s*:\s*", "", text, flags=re.I)
    parts, depth, cur = [], 0, ""
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        between_digits = 0 < i < len(text) - 1 and text[i-1].isdigit() and text[i+1].isdigit()
        if ch == "," and depth == 0 and not between_digits:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]

def normalise(name):
    n = name.upper().replace("*", "").strip(" .;")
    n = re.sub(r"\s*/\s*", "/", n)
    n = SYN.get(n, n)
    if n in cos_names:
        return n
    n2 = re.sub(r"\s*\(.*?\)\s*", " ", n).strip()
    n2 = SYN.get(n2, n2)
    if n2 in cos_names:
        return n2
    for piece in n2.split("/"):
        piece = SYN.get(piece.strip(), piece.strip())
        if piece in cos_names:
            return piece
    return None

m["ings"] = m["ing_text"].apply(split_ings)
m["matched"] = m["ings"].apply(lambda xs: [normalise(x) for x in xs])
m["match_rate"] = m["matched"].apply(lambda xs: sum(x is not None for x in xs) / max(len(xs), 1))

print("Products with at least 90% matched:", (m["match_rate"] >= 0.9).sum())

unmatched = Counter(x.upper() for xs, ms in zip(m["ings"], m["matched"]) for x, y in zip(xs, ms) if y is None)
for name, count in unmatched.most_common(20):
    print(count, name)

m.to_parquet("data/moisturisers_matched.parquet")
```

    Synonym targets NOT found in CosIng: []
    Products with at least 90% matched: 962
    7 EMULSIFYING WAX
    7 TETRASILOXANE
    6 STEARATE
    6 CARL-FRIEDRICH-GAUSS-STR. 2
    5 DE-50259 PULHEIM
    5 *AUS KONTROLLIERT BIOLOGISCHEM ANBAU
    5 EVENING PRIMROSE OIL
    5 ARGAN KERNEL OIL
    5 ROSEHIP FRUIT EXTRACT
    5 MANGO FRUIT EXTRACT
    5 COLOR PIGMENTS (VARY BY SHADE).
    4 POLYGLYCERYL-3
    4 OCTYDODECANOL
    4 HYDROGENATED MICROCRISTALLINE WAX
    4 _MACADAMIA_ TERNIFOLIA SEED OIL
    4 GLYCERYL
    4 POLYSORBATE-60
    4 LIQUIDUM
    4 AVENE THERMAL SPRING WATER (AVENE AQUA)
    4 SUNFLOWER SEED OIL



```python
import random

role_lookup = {}
for name, f in zip(df["INCI name"].str.upper().str.strip(), df["Function"].fillna("").str.upper()):
    roles = []
    if "HUMECTANT" in f: roles.append("humectant")
    if "EMOLLIENT" in f: roles.append("emollient")
    if "SKIN PROTECTING" in f: roles.append("skin protecting")
    if "PERFUMING" in f: roles.append("fragrance")
    role_lookup[name] = roles or ["other"]

good = m[m["match_rate"] >= 0.9].copy()
good["key"] = good["matched"].apply(lambda xs: tuple(x for x in xs if x))
good = good.drop_duplicates("key")
good["roles"] = good["matched"].apply(lambda xs: [role_lookup[x] if x else None for x in xs])

good["brand"] = good["brands"].fillna("").str.split(",").str[0].str.strip().str.lower()
no_brand = good["brand"] == ""
good.loc[no_brand, "brand"] = "nobrand_" + good.loc[no_brand, "code"].astype(str)

brands = sorted(good["brand"].unique())
random.Random(42).shuffle(brands)
n = len(brands)
train_b = set(brands[:int(0.7 * n)])
val_b = set(brands[int(0.7 * n):int(0.85 * n)])
good["split"] = good["brand"].apply(lambda b: "train" if b in train_b else "val" if b in val_b else "test")

print("After removing duplicates:", len(good))
print(good["split"].value_counts())
print("\nBiggest brands:")
print(good["brand"].value_counts().head(15))

ex = good.iloc[0]
print("\nExample:", ex["product_name"])
for ing, r in zip(ex["matched"], ex["roles"]):
    print(" ", ing, "->", r)

good.to_parquet("data/products_split.parquet")
```

    After removing duplicates: 902
    split
    train    675
    test     123
    val      104
    Name: count, dtype: int64
    
    Biggest brands:
    brand
    nivea                    63
    unilever                 40
    l'oréal                  31
    neutrogena               29
    balea                    13
    cerave                   11
    swiss toniq geneva       11
    thalia natural beauty    11
    cien                     10
    carrefour                10
    blistex                  10
    yves rocher               9
    burt's bees               8
    mixa                      8
    isana                     8
    Name: count, dtype: int64
    
    Example: [{'lang': 'main', 'text': "Dr. Bronner's Bio Körperlotion Patchouli-Limette"}
     {'lang': 'de', 'text': "Dr. Bronner's Bio Körperlotion Patchouli-Limette"}]
      AQUA -> ['other']
      COCOS NUCIFERA OIL -> ['fragrance']
      SIMMONDSIA CHINENSIS SEED OIL -> ['emollient']
      ALCOHOL -> ['other']
      PERSEA GRATISSIMA OIL -> ['other']
      CANNABIS SATIVA SEED OIL -> ['emollient']
      POGOSTEMON CABLIN LEAF OIL -> ['other']
      CITRUS AURANTIFOLIA OIL -> ['fragrance']
      QUILLAJA SAPONARIA WOOD EXTRACT -> ['other']
      XANTHAN GUM -> ['other']
      TOCOPHEROL -> ['other']
      LIMONENE -> ['fragrance']
      LINALOOL -> ['fragrance']
      CITRAL -> ['fragrance']
      GERANIOL -> ['fragrance']
      COUMARIN -> ['fragrance']



```python
role_lookup = {}
for name, f in zip(df["INCI name"].str.upper().str.strip(), df["Function"].fillna("").str.upper()):
    tags = [t.strip() for t in f.split(",")]
    roles = []
    if any("HUMECTANT" in t for t in tags): roles.append("humectant")
    if any("EMOLLIENT" in t for t in tags): roles.append("emollient")
    if "SKIN CONDITIONING" in tags: roles.append("skin conditioning")
    if "SKIN PROTECTING" in tags: roles.append("skin protecting")
    if "PERFUMING" in tags: roles.append("fragrance")
    role_lookup[name] = roles or ["other"]

good["roles"] = good["matched"].apply(lambda xs: [role_lookup[x] if x else None for x in xs])

ex = good.iloc[0]
for ing, r in zip(ex["matched"], ex["roles"]):
    print(" ", ing, "->", r)

good.to_parquet("data/products_split.parquet")
```

      AQUA -> ['other']
      COCOS NUCIFERA OIL -> ['skin conditioning', 'fragrance']
      SIMMONDSIA CHINENSIS SEED OIL -> ['emollient', 'skin conditioning']
      ALCOHOL -> ['other']
      PERSEA GRATISSIMA OIL -> ['skin conditioning']
      CANNABIS SATIVA SEED OIL -> ['emollient', 'skin conditioning']
      POGOSTEMON CABLIN LEAF OIL -> ['other']
      CITRUS AURANTIFOLIA OIL -> ['skin conditioning', 'fragrance']
      QUILLAJA SAPONARIA WOOD EXTRACT -> ['skin conditioning']
      XANTHAN GUM -> ['skin conditioning']
      TOCOPHEROL -> ['other']
      LIMONENE -> ['fragrance']
      LINALOOL -> ['fragrance']
      CITRAL -> ['fragrance']
      GERANIOL -> ['fragrance']
      COUMARIN -> ['fragrance']



```python
pattern = (r"palmer|fair ?(and|&) ?white|dark ?(and|&) ?lovely|cantu|shea ?moisture|african pride"
           r"|nivea|dove|aveeno|e45|cerave|olay|st\.? ?ives|dr\.? ?teal|cetaphil")

obf["brand_l"] = obf["brands"].fillna("").str.lower()
hits = obf[obf["moist"] & obf["ing_text"].notna() & obf["brand_l"].str.contains(pattern)]
print("Your brands, moisturisers with ingredient lists:", len(hits))
print(hits["brand_l"].value_counts().head(20))

black_pattern = r"palmer|fair ?(and|&) ?white|dark ?(and|&) ?lovely|cantu|shea ?moisture|african pride"
butter = obf["ing_text"].fillna("").str.lower().str.contains("cocoa butter|theobroma cacao|shea|butyrospermum")
subset = obf[obf["moist"] & obf["ing_text"].notna() & (obf["brand_l"].str.contains(black_pattern) | butter)]
print("\nBlack skin subset candidates:", len(subset))
print(subset["brand_l"].value_counts().head(15))
```

    /tmp/ipykernel_128/3415476721.py:5: UserWarning: This pattern is interpreted as a regular expression, and has match groups. To actually get the groups, use str.extract.
      hits = obf[obf["moist"] & obf["ing_text"].notna() & obf["brand_l"].str.contains(pattern)]
    /tmp/ipykernel_128/3415476721.py:11: UserWarning: This pattern is interpreted as a regular expression, and has match groups. To actually get the groups, use str.extract.
      subset = obf[obf["moist"] & obf["ing_text"].notna() & (obf["brand_l"].str.contains(black_pattern) | butter)]


    Your brands, moisturisers with ingredient lists: 153
    brand_l
    nivea                                  71
    unilever, dove                         17
    cerave                                 15
    aveeno                                 13
    palmer's                                5
    beiersdorf, nivea                       4
    cetaphil                                4
    nivea, nivea men                        2
    baby dove                               2
    dr teal's                               2
    shea moisture                           2
    nivea men                               2
    beiersdorf, nivea, nivea soft, soft     1
    nivea, nivea body                       1
    nivea, soft                             1
    nestlé, cetaphil, galderma              1
    unilever, dove, baby dove               1
    palmer’s                                1
    aveeno, j&j                             1
    st. ives                                1
    Name: count, dtype: int64
    
    Black skin subset candidates: 603
    brand_l
                            25
    nivea                   22
    unilever, vaseline      10
    yves rocher              9
    la roche-posay           9
    henkel, diadermine       7
    le petit marseillais     7
    l'occitane               5
    eucerin                  5
    lavera                   5
    burt's bees              5
    palmer's                 5
    alverde                  5
    mixa                     5
    rom&nd                   5
    Name: count, dtype: int64



```python
import random

black_pattern = r"palmer|fair ?(?:and|&) ?white|dark ?(?:and|&) ?lovely|cantu|shea ?moisture|african pride"
good["black_subset"] = good["brands"].fillna("").str.lower().str.contains(black_pattern)

print("Black-brand products and where they were:")
print(good[good["black_subset"]].groupby("split").size())

good.loc[good["black_subset"], "split"] = "test"
print("\nNew split:")
print(good["split"].value_counts())
good.to_parquet("data/products_split.parquet")

used = sorted({x for xs in good["matched"] for x in xs if x is not None})
print("\nUnique ingredients used in the products:", len(used))

pick = random.Random(7).sample(used, 50)
check = df[df["INCI name"].str.upper().str.strip().isin(pick)][["INCI name", "Function"]].copy()
check["official_site_function"] = ""
check["same (yes/no)"] = ""
check.to_csv("data/cosing_check_50.csv", index=False)
print("Checklist saved:", len(check), "ingredients")
```

    Black-brand products and where they were:
    split
    test    6
    dtype: int64
    
    New split:
    split
    train    674
    test     124
    val      104
    Name: count, dtype: int64
    
    Unique ingredients used in the products: 1807
    Checklist saved: 50 ingredients



```python
brand_sets = good.groupby("split")["brand"].apply(set)
print("Brands shared by train and test:", len(brand_sets["train"] & brand_sets["test"]))
print("Brands shared by train and val:", len(brand_sets["train"] & brand_sets["val"]))
print("Brands shared by val and test:", len(brand_sets["val"] & brand_sets["test"]))

key_sets = good.groupby("split")["key"].apply(set)
print("\nIdentical ingredient lists in train and test:", len(key_sets["train"] & key_sets["test"]))
```

    Brands shared by train and test: 0
    Brands shared by train and val: 0
    Brands shared by val and test: 0
    
    Identical ingredient lists in train and test: 0



```python
import requests, time, json, os

cache_file = "data/pubchem_cache.json"
cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}

cas_pattern = re.compile(r"\b\d{2,7}-\d{2}-\d\b")
info = df.assign(name=df["INCI name"].str.upper().str.strip()).drop_duplicates("name").set_index("name")

todo = []
for name in used:
    if name in info.index:
        found = cas_pattern.findall(str(info.loc[name, "CAS No"]))
        if len(found) == 1:
            todo.append((name, found[0]))
print("Ingredients with exactly one CAS number:", len(todo))

for i, (name, cas) in enumerate(todo):
    if name in cache:
        continue
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{cas}/property/MolecularFormula,IUPACName/JSON"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            p = r.json()["PropertyTable"]["Properties"][0]
            cache[name] = {"cas": cas, "formula": p.get("MolecularFormula"), "iupac": p.get("IUPACName")}
        else:
            cache[name] = {"cas": cas, "formula": None, "iupac": None}
    except Exception as e:
        print("Problem with", name, e)
        continue
    if i % 100 == 0:
        print(i, "done")
        json.dump(cache, open(cache_file, "w"))
    time.sleep(0.25)

json.dump(cache, open(cache_file, "w"))

formulas = pd.DataFrame.from_dict(cache, orient="index")
formulas.to_csv("data/formulas.csv")
print("\nFormulas found:", formulas["formula"].notna().sum(), "of", len(formulas))
print(formulas.loc[["GLYCERIN", "AQUA", "ALCOHOL"], ["cas", "formula", "iupac"]])
```

    Ingredients with exactly one CAS number: 1186
    0 done
    Problem with ANETHOLE HTTPSConnectionPool(host='pubchem.ncbi.nlm.nih.gov', port=443): Read timed out. (read timeout=15)
    100 done
    200 done
    300 done
    400 done
    500 done
    600 done
    700 done
    800 done
    900 done
    1000 done
    1100 done
    
    Formulas found: 595 of 1185
                    cas formula                iupac
    GLYCERIN    56-81-5  C3H8O3  propane-1,2,3-triol
    AQUA      7732-18-5     H2O              oxidane
    ALCOHOL     64-17-5   C2H6O              ethanol



```python
import json

SYSTEM = ("You analyse skin moisturisers for people with dry skin. For each ingredient, give its "
          "official EU CosIng role(s) and, when known, its chemical formula and name. "
          "End with a one-line verdict for dry skin.")

def fmt_ing(name):
    line = f"- {name}: {', '.join(role_lookup.get(name, ['other']))}"
    c = cache.get(name)
    if c and c.get("formula"):
        iupac = c.get("iupac")
        line += f" | {c['formula']}" + (f" ({iupac})" if iupac and len(iupac) <= 60 else "")
    return line

def verdict(names):
    roles = {n: role_lookup.get(n, ["other"]) for n in names}
    hum = [n for n, r in roles.items() if "humectant" in r]
    emo = [n for n, r in roles.items() if "emollient" in r]
    frag = [n for n, r in roles.items() if r == ["fragrance"]]
    if hum and emo and not frag:
        return "Verdict: Good choice for dry skin (has humectants and emollients, no added fragrance)."
    if hum and emo:
        return "Verdict: Can help dry skin (has humectants and emollients), but contains added fragrance, which may irritate itchy or sensitive skin."
    missing = " and ".join(x for x, ok in [("humectants", hum), ("emollients", emo)] if not ok)
    return f"Verdict: Less suited for dry skin (no {missing})."

def build(row):
    seen, names = set(), []
    for x in row["matched"]:
        if x is not None and x not in seen:
            seen.add(x)
            names.append(x)
    unknown = [x for x, y in zip(row["ings"], row["matched"]) if y is None]
    answer = "\n".join(fmt_ing(n) for n in names)
    if unknown:
        answer += "\n- Not found in CosIng: " + ", ".join(unknown)
    answer += "\n" + verdict(names)
    question = "Analyse this moisturiser for dry skin.\nIngredients: " + row["ing_text"].strip()
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
            "completion": [{"role": "assistant", "content": answer}],
            "code": str(row["code"]), "split": row["split"]}

examples = [build(r) for _, r in good.iterrows()]

for split in ["train", "val", "test"]:
    rows = [e for e in examples if e["split"] == split]
    with open(f"data/{split}.jsonl", "w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(split, len(rows), "examples saved")

ex = [e for e in examples if e["split"] == "train"][0]
print("\n--- QUESTION ---\n" + ex["prompt"][1]["content"])
print("\n--- ANSWER ---\n" + ex["completion"][0]["content"])

lengths = [len(e["prompt"][1]["content"] + e["completion"][0]["content"]) / 4 for e in examples]
print("\nApprox. tokens per example: average", int(sum(lengths) / len(lengths)), "| longest", int(max(lengths)))
```

    train 674 examples saved
    val 104 examples saved
    test 124 examples saved
    
    --- QUESTION ---
    Analyse this moisturiser for dry skin.
    Ingredients: AQUA, GLYCERIN, DIETHYLHEXYL CARBONATE, STEARIC ACID, PARAFFINUM LIQUIDUM, SODIUM HYDROXYPROPYL STARCH PHOSPHATE, GLYCERYL STEARATE SE, DIMETHICONE, GLYCINE SOJA OIL, HELIANTHUS ANNUUS SEED OIL, POTASSIUM LACTATE, GLYCERYL STEARATE, CETYL ALCOHOL, LACTIC ACID, GLYCOL STEARATE, PEG-100 STEARATE, KERATIN AMINO ACIDS, SOY LECITHIN, TOCOPHERYL ACETATE, STEARAMIDE AMP, PETROLATUM, PROPYLENE GLYCOL,MAGNESIUM ALUMINUM SILICATE, ETHYLHEXYL METHOXYCINNAMATE, UREA, TETRASODIUM EDTA, XANTHAN GUM, METHYLPARABEN, PROPYLPARABEN, RETINYL PALMITATE, DIAZOLIDINYL UREA, PARFUM
    
    --- ANSWER ---
    - AQUA: other | H2O (oxidane)
    - GLYCERIN: humectant, skin conditioning, skin protecting, fragrance | C3H8O3 (propane-1,2,3-triol)
    - DIETHYLHEXYL CARBONATE: emollient, skin conditioning | C17H34O3 (bis(2-ethylhexyl) carbonate)
    - STEARIC ACID: other | C18H36O2 (octadecanoic acid)
    - PARAFFINUM LIQUIDUM: emollient, skin protecting
    - SODIUM HYDROXYPROPYL STARCH PHOSPHATE: other
    - GLYCERYL STEARATE SE: other | C21H44O5 (octadecanoic acid;propane-1,2,3-triol)
    - DIMETHICONE: emollient, skin conditioning, skin protecting
    - GLYCINE SOJA OIL: emollient, skin conditioning, fragrance
    - HELIANTHUS ANNUUS SEED OIL: emollient
    - POTASSIUM LACTATE: humectant, skin conditioning
    - GLYCERYL STEARATE: emollient | C21H42O4 (2,3-dihydroxypropyl octadecanoate)
    - CETYL ALCOHOL: emollient | C16H34O (hexadecan-1-ol)
    - LACTIC ACID: humectant, skin conditioning | C3H6O3 (2-hydroxypropanoic acid)
    - GLYCOL STEARATE: emollient | C20H40O3 (2-hydroxyethyl octadecanoate)
    - PEG-100 STEARATE: other | C20H40O3 (2-hydroxyethyl octadecanoate)
    - KERATIN AMINO ACIDS: skin conditioning
    - TOCOPHERYL ACETATE: skin conditioning
    - STEARAMIDE AMP: other | C22H45NO2 (N-(1-hydroxy-2-methylpropan-2-yl)octadecanamide)
    - PETROLATUM: emollient
    - PROPYLENE GLYCOL: humectant | C3H8O2 (propane-1,2-diol)
    - MAGNESIUM ALUMINUM SILICATE: other | AlMgO4Si+ (aluminum;magnesium;silicate)
    - ETHYLHEXYL METHOXYCINNAMATE: other
    - UREA: humectant, skin conditioning | CH4N2O (urea)
    - TETRASODIUM EDTA: other | C10H12N2Na4O8
    - XANTHAN GUM: skin conditioning
    - METHYLPARABEN: other | C8H8O3 (methyl 4-hydroxybenzoate)
    - PROPYLPARABEN: fragrance | C10H12O3 (propyl 4-hydroxybenzoate)
    - RETINYL PALMITATE: skin conditioning | C36H60O2
    - DIAZOLIDINYL UREA: other | C8H14N4O7
    - PARFUM: fragrance
    - Not found in CosIng: SOY LECITHIN
    Verdict: Can help dry skin (has humectants and emollients), but contains added fragrance, which may irritate itchy or sensitive skin.
    
    Approx. tokens per example: average 473 | longest 1604



```python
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

examples = [build(r) for _, r in good.iterrows()]
for split in ["train", "val", "test"]:
    rows = [e for e in examples if e["split"] == split]
    with open(f"data/{split}.jsonl", "w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(split, len(rows), "examples saved")

ex = [e for e in examples if e["split"] == "train"][0]
print("\n--- ANSWER ---\n" + ex["completion"][0]["content"])
```

    train 674 examples saved
    val 104 examples saved
    test 124 examples saved
    
    --- ANSWER ---
    - AQUA: other | H2O (oxidane)
    - GLYCERIN: humectant, skin conditioning, skin protecting, fragrance | C3H8O3 (propane-1,2,3-triol)
    - DIETHYLHEXYL CARBONATE: emollient, skin conditioning | C17H34O3 (bis(2-ethylhexyl) carbonate)
    - STEARIC ACID: other | C18H36O2 (octadecanoic acid)
    - PARAFFINUM LIQUIDUM: emollient, skin protecting
    - SODIUM HYDROXYPROPYL STARCH PHOSPHATE: other
    - GLYCERYL STEARATE SE: other
    - DIMETHICONE: emollient, skin conditioning, skin protecting
    - GLYCINE SOJA OIL: emollient, skin conditioning, fragrance
    - HELIANTHUS ANNUUS SEED OIL: emollient
    - POTASSIUM LACTATE: humectant, skin conditioning
    - GLYCERYL STEARATE: emollient | C21H42O4 (2,3-dihydroxypropyl octadecanoate)
    - CETYL ALCOHOL: emollient | C16H34O (hexadecan-1-ol)
    - LACTIC ACID: humectant, skin conditioning | C3H6O3 (2-hydroxypropanoic acid)
    - GLYCOL STEARATE: emollient | C20H40O3 (2-hydroxyethyl octadecanoate)
    - PEG-100 STEARATE: other
    - KERATIN AMINO ACIDS: skin conditioning
    - TOCOPHERYL ACETATE: skin conditioning
    - STEARAMIDE AMP: other | C22H45NO2 (N-(1-hydroxy-2-methylpropan-2-yl)octadecanamide)
    - PETROLATUM: emollient
    - PROPYLENE GLYCOL: humectant | C3H8O2 (propane-1,2-diol)
    - MAGNESIUM ALUMINUM SILICATE: other
    - ETHYLHEXYL METHOXYCINNAMATE: other
    - UREA: humectant, skin conditioning | CH4N2O (urea)
    - TETRASODIUM EDTA: other
    - XANTHAN GUM: skin conditioning
    - METHYLPARABEN: other | C8H8O3 (methyl 4-hydroxybenzoate)
    - PROPYLPARABEN: fragrance | C10H12O3 (propyl 4-hydroxybenzoate)
    - RETINYL PALMITATE: skin conditioning | C36H60O2
    - DIAZOLIDINYL UREA: other | C8H14N4O7
    - PARFUM: fragrance
    - Not found in CosIng: SOY LECITHIN
    Possible irritants: PARFUM
    Verdict: Can help dry skin (has humectants and emollients), but contains possible irritants for itchy or sensitive skin.



```python
SYSTEM = (
    "You analyse skin moisturisers for people with dry skin. List every ingredient on its own line "
    "in this format:\n"
    "- INGREDIENT NAME: role1, role2 | formula (chemical name)\n"
    "Use only these roles, as in the EU CosIng database: humectant, emollient, skin conditioning, "
    "skin protecting, fragrance, other. Add the formula only for single, defined substances. "
    "List ingredients you do not recognise on one line starting with '- Not found in CosIng:'. "
    "Then write 'Possible irritants:' followed by any fragrance, fragrance allergens or drying "
    "alcohol in the product, or 'none'. End with one line starting with 'Verdict:' for dry skin."
)

examples = [build(r) for _, r in good.iterrows()]
for split in ["train", "val", "test"]:
    rows = [e for e in examples if e["split"] == split]
    with open(f"data/{split}.jsonl", "w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(split, len(rows), "examples saved")
```

    train 674 examples saved
    val 104 examples saved
    test 124 examples saved



```python

```
