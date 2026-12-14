"""Tutorial 3 - Content validity with a fine-tuned embedding model (dwulff/mpnet-personality)."""
import numpy as np, pandas as pd
from sentence_transformers import SentenceTransformer

items = pd.read_csv("data/ipip50_big_five.csv")
defs = pd.read_csv("data/big_five_definitions.csv")
constructs = defs["construct"].tolist()
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()

MODELS = {"base": "sentence-transformers/all-mpnet-base-v2",
          "personality": "dwulff/mpnet-personality"}

def similarity_table(model_name):
    model = SentenceTransformer(model_name)
    e_items = model.encode(item_text, normalize_embeddings=True)
    e_defs = model.encode(defs["definition"].tolist(), normalize_embeddings=True)
    return pd.DataFrame(e_items @ e_defs.T, columns=constructs), model

def content_validity_indices(sim):
    out = items[["item_id", "item", "construct", "keying"]].copy()
    target = np.array([sim.loc[i, c] for i, c in enumerate(items["construct"])])
    others = np.array([sim.loc[i, [k for k in constructs if k != c]].values for i, c in enumerate(items["construct"])])
    out["assigned"] = sim.idxmax(axis=1)
    out["correct"] = out["assigned"] == out["construct"]
    out["correspondence"] = target                          # similarity to the intended definition
    out["distinctiveness"] = target - others.mean(axis=1)   # intended minus mean of the other four
    out["margin"] = target - others.max(axis=1)             # intended minus the strongest competitor
    return out

results = {}
for label, name in MODELS.items():
    sim, model = similarity_table(name)
    res = content_validity_indices(sim)
    results[label] = (sim, res, model)
    print(f"\n=== {label}: {name}")
    print(f"accuracy = {res['correct'].mean():.2f} (chance = .20)")
    print(res.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))
    print(res.groupby("keying")[["correct", "correspondence", "distinctiveness"]].mean().round(2))

sim, res, model = results["personality"]
print("\nItems NOT assigned to their intended construct (fine-tuned model):")
print(res.loc[~res["correct"], ["item", "construct", "assigned", "margin"]].round(2).to_string(index=False))
print("\nFive weakest items by margin:")
print(res.nsmallest(5, "margin")[["item", "construct", "assigned", "margin"]].round(2).to_string(index=False))

# The direction problem: opposite-keyed items of the same trait
pairs = [("I am the life of the party.", "I keep in the background."),
         ("I am always prepared.", "I shirk my duties."),
         ("I get stressed out easily.", "I am relaxed most of the time."),
         ("I am the life of the party.", "I am always prepared.")]
print("\nCosine similarity of item pairs (same trait, opposite keying vs. different traits):")
for label in MODELS:
    m = results[label][2]
    for a, b in pairs:
        ea, eb = m.encode([a, b], normalize_embeddings=True)
        print(f"{label:12s} {float(ea @ eb):5.2f}  {a}  |  {b}")

res.assign(method="fine_tuned_embedding", model=MODELS["personality"]).to_csv("results/03_fine_tuned_embedding.csv", index=False)
