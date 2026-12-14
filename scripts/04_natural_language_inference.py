"""Tutorial 4 - Content validity with natural language inference (NLI).

Premise = the item as a first-person statement; hypothesis = a statement built from the
construct definition. Run from the tutorials/ folder: python scripts/04_natural_language_inference.py
"""
import gc
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)

items = pd.read_csv("data/ipip50_big_five.csv")
defs = pd.read_csv("data/big_five_definitions.csv")
constructs = defs["construct"].tolist()
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()

MODELS = ["cross-encoder/nli-deberta-v3-base",
          "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
          "facebook/bart-large-mnli",
          "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"]

# Three ways to turn a construct into a hypothesis. The paraphrases were written for this
# tutorial before any model was run and were not edited afterwards.
PARAPHRASE = {"Extraversion": "This person is outgoing and likes being with other people.",
              "Agreeableness": "This person is kind and cares about other people.",
              "Conscientiousness": "This person is orderly, careful, and hard-working.",
              "Neuroticism": "This person is often anxious, upset, or moody.",
              "Openness": "This person is imaginative and likes ideas and learning."}
HYPOTHESES = {
    "label": ("This person is " + defs["short_label"] + ".").tolist(),
    "definition": defs["definition"].str.replace("The tendency", "This person tends", n=1).tolist(),
    "paraphrase": [PARAPHRASE[c] for c in constructs],
}
SCORES = ["entailment", "ent_plus_con", "max_ent_con"]
CLASSES = ["entailment", "neutral", "contradiction"]


def load(name):
    return AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name).eval()


def nli_probs(tok, model, premises, hypotheses, batch_size=32):
    """Probabilities of entailment, neutral, contradiction for each premise-hypothesis pair."""
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    out = []
    for i in range(0, len(premises), batch_size):
        enc = tok(premises[i:i + batch_size], hypotheses[i:i + batch_size], return_tensors="pt", padding=True)
        with torch.no_grad():
            out.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
    return pd.DataFrame(np.vstack(out), columns=labels)[CLASSES]


def score_matrix(tok, model, hyps, swap=False):
    """Three 50 x 5 tables (entailment, neutral, contradiction): every item against every hypothesis."""
    prem = [it for it in item_text for _ in hyps]
    hyp = [h for _ in item_text for h in hyps]
    p = nli_probs(tok, model, hyp, prem) if swap else nli_probs(tok, model, prem, hyp)
    return {k: pd.DataFrame(p[k].values.reshape(len(item_text), len(hyps)), columns=constructs) for k in CLASSES}


def relevance(P, score):
    if score == "entailment":
        return P["entailment"]
    if score == "ent_plus_con":
        return P["entailment"] + P["contradiction"]
    return np.maximum(P["entailment"], P["contradiction"])  # max_ent_con


def content_validity_indices(sim):
    out = items[["item_id", "item", "construct", "keying"]].copy()
    target = np.array([sim.loc[i, c] for i, c in enumerate(items["construct"])])
    others = np.array([sim.loc[i, [k for k in constructs if k != c]].values for i, c in enumerate(items["construct"])])
    out["assigned"] = sim.idxmax(axis=1)
    out["correct"] = out["assigned"] == out["construct"]
    out["correspondence"] = target                          # relevance to the intended construct
    out["distinctiveness"] = target - others.mean(axis=1)   # intended minus mean of the other four
    out["margin"] = target - others.max(axis=1)             # intended minus the strongest competitor
    return out


def add_keying(res, P):
    """Direction = entailment minus contradiction for the intended construct; its sign is the detected key."""
    direction = P["entailment"] - P["contradiction"]
    res = res.copy()
    res["direction"] = [direction.loc[i, c] for i, c in enumerate(items["construct"])]
    res["keying_detected"] = np.where(res["direction"] > 0, 1, -1)
    return res


def evaluate(P, score):
    return add_keying(content_validity_indices(relevance(P, score)), P)


# ---------------------------------------------------------------- 1. one pair by hand
DEMO = [("I am the life of the party.", "This person is extraverted."),
        ("I keep in the background.", "This person is extraverted."),
        ("I have a rich vocabulary.", "This person is extraverted.")]

# ---------------------------------------------------------------- 2. the grid
grid, store = [], {}
for name in MODELS:
    tok, model = load(name)
    print(f"\n=== {name}")
    print("id2label:", model.config.id2label)
    demo = nli_probs(tok, model, [p for p, _ in DEMO], [h for _, h in DEMO])
    demo.insert(0, "premise", [p for p, _ in DEMO])
    print(demo.round(3).to_string(index=False))
    for fmt, hyps in HYPOTHESES.items():
        P = score_matrix(tok, model, hyps)
        store[(name, fmt)] = P
        row = {"model": name, "hypothesis": fmt}
        for s in SCORES:
            r = evaluate(P, s)
            row[s] = r["correct"].mean()
            row[s + "_pos"] = r.loc[r["keying"] == 1, "correct"].mean()
            row[s + "_neg"] = r.loc[r["keying"] == -1, "correct"].mean()
        r["key_ok"] = r["keying_detected"] == r["keying"]
        row["keying_agreement"] = r["key_ok"].mean()
        row["keying_failures"] = "; ".join(f"{i} {t}" for i, t in zip(r.loc[~r["key_ok"], "item_id"], r.loc[~r["key_ok"], "item"]))
        grid.append(row)
    del tok, model
    gc.collect()   # free the model before loading the next one
grid = pd.DataFrame(grid)

print("\n=== Hypotheses")
for fmt, hyps in HYPOTHESES.items():
    for h in hyps:
        print(f"{fmt:11s} {h}")

print("\n=== Accuracy of three relevance scores and keying agreement, 4 models x 3 hypothesis formats (chance = .20)")
print(grid[["model", "hypothesis"] + SCORES + ["keying_agreement"]].round(2).to_string(index=False))

print("\n=== Mean accuracy of each relevance score over the 12 model-by-hypothesis combinations")
mean_acc = pd.DataFrame({"all_items": [grid[s].mean() for s in SCORES],
                         "positively_keyed": [grid[s + "_pos"].mean() for s in SCORES],
                         "negatively_keyed": [grid[s + "_neg"].mean() for s in SCORES]}, index=SCORES)
print(mean_acc.round(2))

print("\n=== Items whose keying is NOT detected, by configuration")
for _, g in grid.iterrows():
    print(f"{g['model'].split('/')[1]:45s} {g['hypothesis']:11s} {g['keying_failures'] or '(none)'}")

# ---------------------------------------------------------------- 3. choose a configuration by a stated rule
# Rule: highest accuracy; ties -> higher keying agreement; ties -> relevance score with the higher
# mean accuracy over all 12 model-by-hypothesis combinations.
long = grid.melt(id_vars=["model", "hypothesis", "keying_agreement"], value_vars=SCORES, var_name="score", value_name="accuracy")
long["score_mean_accuracy"] = long["score"].map(mean_acc["all_items"])
long = long.sort_values(["accuracy", "keying_agreement", "score_mean_accuracy"], ascending=False).reset_index(drop=True)
print("\n=== Top five configurations by the selection rule")
print(long.head(5).round(3).to_string(index=False))
BEST_MODEL, BEST_FMT, BEST_SCORE = long.loc[0, ["model", "hypothesis", "score"]]
print(f"\nChosen: model = {BEST_MODEL}, hypothesis = {BEST_FMT}, relevance score = {BEST_SCORE}")

P = store[(BEST_MODEL, BEST_FMT)]
res = evaluate(P, BEST_SCORE)

print("\n=== Chosen configuration: first rows of the entailment and contradiction matrices")
print(pd.concat([items["item"], P["entailment"].round(2)], axis=1).head().to_string(index=False))
print(pd.concat([items["item"], P["contradiction"].round(2)], axis=1).head().to_string(index=False))

print("\n=== Chosen configuration: accuracy of the three relevance scores, by keying")
for s in SCORES:
    r = evaluate(P, s)
    print(f"{s:13s} all = {r['correct'].mean():.2f}   positively keyed = {r.loc[r['keying'] == 1, 'correct'].mean():.2f}   "
          f"negatively keyed = {r.loc[r['keying'] == -1, 'correct'].mean():.2f}")

print("\n=== Chosen configuration: content validity indices")
print(f"accuracy = {res['correct'].mean():.2f} (chance = .20)")
print(res.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))
print(res.groupby("keying")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))
print("\nItems NOT assigned to their intended construct:")
print(res.loc[~res["correct"], ["item", "construct", "keying", "assigned", "margin"]].round(2).to_string(index=False))
print("\nFive weakest items by margin:")
print(res.nsmallest(5, "margin")[["item", "construct", "assigned", "margin"]].round(2).to_string(index=False))

# ---------------------------------------------------------------- 4. keying detection
res["key_ok"] = res["keying_detected"] == res["keying"]
print("\n=== Chosen configuration: keying detection")
print(f"keying agreement = {res['key_ok'].mean():.2f}")
print(res.groupby("construct")["key_ok"].mean().round(2))
print(res.groupby("keying")[["key_ok", "direction"]].mean().round(2))
print("Items where the detected key differs from the scale key:")
print(res.loc[~res["key_ok"], ["item", "construct", "keying", "direction"]].round(2).to_string(index=False) if (~res["key_ok"]).any() else "(none)")

print("\nThree items against their intended construct:")
show = [0, 15, 8]  # life of the party (E+), keep in the background (E-), relaxed most of the time (N-)
ex = pd.DataFrame({"item": items.loc[show, "item"], "construct": items.loc[show, "construct"], "keying": items.loc[show, "keying"]})
for k in CLASSES:
    ex[k] = [P[k].loc[i, items.loc[i, "construct"]] for i in show]
print(ex.round(3).to_string(index=False))

# ---------------------------------------------------------------- 5. wording sensitivity and premise-hypothesis swap
tok, model = load(BEST_MODEL)
wording, assigned, corr = [], {}, {}
for fmt in HYPOTHESES:
    r = evaluate(store[(BEST_MODEL, fmt)], BEST_SCORE)
    assigned[fmt], corr[fmt] = r["assigned"], r["correspondence"]
    wording.append({"hypothesis": fmt, "accuracy": r["correct"].mean(), "keying_agreement": (r["keying_detected"] == r["keying"]).mean(),
                    "mean_neutral_intended": np.mean([store[(BEST_MODEL, fmt)]["neutral"].loc[i, c] for i, c in enumerate(items["construct"])])})
P_swap = score_matrix(tok, model, HYPOTHESES[BEST_FMT], swap=True)
r = evaluate(P_swap, BEST_SCORE)
wording.append({"hypothesis": BEST_FMT + " (swapped)", "accuracy": r["correct"].mean(), "keying_agreement": (r["keying_detected"] == r["keying"]).mean(),
                "mean_neutral_intended": np.mean([P_swap["neutral"].loc[i, c] for i, c in enumerate(items["construct"])])})
print(f"\n=== Hypothesis wording and premise-hypothesis swap ({BEST_MODEL}, relevance = {BEST_SCORE})")
print(pd.DataFrame(wording).round(2).to_string(index=False))
assigned = pd.DataFrame(assigned)
print(f"items assigned to the same construct under all three wordings: {(assigned.nunique(axis=1) == 1).sum()} of {len(assigned)}")
print("Spearman correlation of correspondence across wordings:")
print(pd.DataFrame(corr).corr(method="spearman").round(2))

# ---------------------------------------------------------------- 6. evidence for the limitations
E, N, C = P["entailment"], P["neutral"], P["contradiction"]
off = np.array([[k != c for k in constructs] for c in items["construct"]])   # True for the four non-intended constructs
print("\n=== Limitations: chosen configuration")
print(f"mean entailment with the four non-intended constructs    = {E.values[off].mean():.2f}")
print(f"mean contradiction with the four non-intended constructs = {C.values[off].mean():.2f}")
print(f"item-construct pairs (of 200 non-intended) with contradiction > .50 = {(C.values[off] > .5).sum()}")
wrong = res.loc[~res["correct"]]
via_con = sum(C.loc[i, a] > E.loc[i, a] for i, a in zip(wrong.index, wrong["assigned"]))
print(f"misassigned items = {len(wrong)}; of these, assigned through contradiction with another construct = {via_con}")
corr_pos = res.loc[res["keying"] == 1, "correspondence"]
print(f"correspondence of the {len(corr_pos)} positively keyed items: min = {corr_pos.min():.2f}, median = {corr_pos.median():.2f}, max = {corr_pos.max():.2f}")
allp = np.concatenate([E.values.ravel(), N.values.ravel(), C.values.ravel()])
print(f"share of all {len(allp)} probabilities below .05 or above .95 = {((allp < .05) | (allp > .95)).mean():.2f}")
print("Lowest correspondence among positively keyed items:")
print(res.loc[res["keying"] == 1].nsmallest(5, "correspondence")[["item", "construct", "correspondence", "direction"]].round(2).to_string(index=False))

# Negation probe: hand-negated versions of items, scored against the intended construct.
PROBE = [("I am the life of the party.", "Extraversion"), ("I am not the life of the party.", "Extraversion"),
         ("I sympathize with others' feelings.", "Agreeableness"), ("I do not sympathize with others' feelings.", "Agreeableness"),
         ("I am always prepared.", "Conscientiousness"), ("I am not always prepared.", "Conscientiousness"), ("I am never prepared.", "Conscientiousness"),
         ("I get stressed out easily.", "Neuroticism"), ("I do not get stressed out easily.", "Neuroticism"),
         ("I am relaxed most of the time.", "Neuroticism"), ("I am not relaxed most of the time.", "Neuroticism"),
         ("I am not interested in abstract ideas.", "Openness"), ("I am not uninterested in abstract ideas.", "Openness")]
hyp_of = dict(zip(constructs, HYPOTHESES[BEST_FMT]))
for nm in [BEST_MODEL, MODELS[0]]:
    if nm != BEST_MODEL:
        del tok, model
        gc.collect()
        tok, model = load(nm)
    pr = nli_probs(tok, model, [p for p, _ in PROBE], [hyp_of[c] for _, c in PROBE])
    pr.insert(0, "construct", [c for _, c in PROBE]); pr.insert(0, "premise", [p for p, _ in PROBE])
    pr["direction"] = pr["entailment"] - pr["contradiction"]
    print(f"\nNegation probe, {nm} ({BEST_FMT} hypotheses):")
    print(pr.round(2).to_string(index=False))

# ---------------------------------------------------------------- 7. save
cols = ["item_id", "item", "construct", "keying", "assigned", "correct", "correspondence", "distinctiveness", "margin", "direction", "keying_detected"]
res[cols].assign(method="natural_language_inference", model=BEST_MODEL).to_csv("results/04_natural_language_inference.csv", index=False)
print("\nSaved results/04_natural_language_inference.csv")
