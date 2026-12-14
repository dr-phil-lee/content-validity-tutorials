"""Tutorial 1 - Content validity with zero-shot classification (Hugging Face zero-shot-classification pipeline).

Run from the tutorials/ folder:  python scripts/01_zero_shot_classification.py
CPU only. Every number reported in codelabs/01-zero-shot-classification.md is printed by this script.
"""
import numpy as np, pandas as pd, transformers
from transformers import pipeline

pd.set_option("display.width", 200)
print("transformers", transformers.__version__)

items = pd.read_csv("data/ipip50_big_five.csv")
defs = pd.read_csv("data/big_five_definitions.csv")
constructs = defs["construct"].tolist()
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()

MODELS = {"bart-large": "facebook/bart-large-mnli",
          "deberta-base": "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
          "deberta-large": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"}

# Three ways to write the candidate labels. Definitions lose their capital letter and final
# full stop so that they can be placed inside a hypothesis sentence.
definition_labels = (defs["definition"].str[0].str.lower() + defs["definition"].str[1:].str.rstrip(".")).tolist()
LABELS = {"name": constructs,
          "short": defs["short_label"].tolist(),
          "definition": definition_labels}

TEMPLATES = {"default": "This example is {}.",
             "about": "This statement is about {}.",
             "person": "This statement describes a person who is {}."}


def classify(clf, labels, template, multi_label=False):
    """Return a 50 x 5 table of scores, one row per item, one column per construct."""
    out = clf(item_text, candidate_labels=labels, hypothesis_template=template,
              multi_label=multi_label, batch_size=16)
    rows = [dict(zip(o["labels"], o["scores"])) for o in out]
    return pd.DataFrame(rows)[labels].set_axis(constructs, axis=1)


def content_validity_indices(scores):
    out = items[["item_id", "item", "construct", "keying"]].copy()
    target = np.array([scores.loc[i, c] for i, c in enumerate(items["construct"])])
    others = np.array([scores.loc[i, [k for k in constructs if k != c]].values for i, c in enumerate(items["construct"])])
    out["assigned"] = scores.idxmax(axis=1)
    out["correct"] = out["assigned"] == out["construct"]
    out["correspondence"] = target                          # score for the intended construct
    out["distinctiveness"] = target - others.mean(axis=1)   # intended minus mean of the other four
    out["margin"] = target - others.max(axis=1)             # intended minus the strongest competitor
    return out


# ---------------------------------------------------------------- 1. one item, one model
clf = pipeline("zero-shot-classification", model=MODELS["bart-large"], device=-1)
one = clf("I am the life of the party.", candidate_labels=constructs)
print("\n=== One item, facebook/bart-large-mnli, trait names, default template")
for label, score in zip(one["labels"], one["scores"]):
    print(f"{label:18s} {score:.3f}")

# ---------------------------------------------------------------- 2. the full grid
scores, grid = {}, []
for m, name in MODELS.items():
    if m != "bart-large":
        clf = pipeline("zero-shot-classification", model=name, device=-1)
    for l, labels in LABELS.items():
        for t, template in TEMPLATES.items():
            s = classify(clf, labels, template)
            res = content_validity_indices(s)
            scores[(m, l, t)] = s
            grid.append({"model": m, "labels": l, "template": t,
                         "accuracy": res["correct"].mean(),
                         "acc_pos": res.loc[res["keying"] == 1, "correct"].mean(),
                         "acc_neg": res.loc[res["keying"] == -1, "correct"].mean(),
                         "margin": res["margin"].mean()})
            print(f"done {m} | {l} | {t} | accuracy = {grid[-1]['accuracy']:.2f}", flush=True)
    if m == "bart-large":
        clf_bart = clf
grid = pd.DataFrame(grid)

base = content_validity_indices(scores[("bart-large", "name", "default")])
print("\n=== Baseline: facebook/bart-large-mnli, trait names, default template")
print(scores[("bart-large", "name", "default")].round(2).head())
print(f"accuracy = {base['correct'].mean():.2f} (chance = .20)")
print(base.groupby("construct")[["correct"]].mean().round(2))
print(base.groupby("keying")[["correct"]].mean().round(2))
print("assigned construct counts:")
print(base["assigned"].value_counts().to_string())

print("\n=== Accuracy by labels and template, one table per model")
for m in MODELS:
    print(f"\n{MODELS[m]}")
    print(grid[grid["model"] == m].pivot(index="labels", columns="template", values="accuracy")
          .loc[list(LABELS), list(TEMPLATES)].round(2))

print("\n=== All 27 configurations, sorted by accuracy, then mean margin")
ranked = grid.sort_values(["accuracy", "margin"], ascending=False).reset_index(drop=True)
print(ranked.round(2).to_string())

print("\n=== Summary over the nine configurations of each model")
print(grid.groupby("model")["accuracy"].agg(["min", "mean", "max"]).loc[list(MODELS)].round(2))
print("\n=== Mean accuracy by label set and by template (over models)")
print(grid.groupby("labels")["accuracy"].mean().loc[list(LABELS)].round(2))
print(grid.groupby("template")["accuracy"].mean().loc[list(TEMPLATES)].round(2))
print("\n=== Mean accuracy by keying over all 27 configurations")
print(grid[["acc_pos", "acc_neg"]].mean().round(2))

# ---------------------------------------------------------------- 3. best configuration
# Rule: highest forced-choice accuracy; ties broken by the larger mean margin.
best = ranked.iloc[0]
bm, bl, bt = best["model"], best["labels"], best["template"]
print(f"\n=== Best configuration: {MODELS[bm]} | labels = {bl} | template = {TEMPLATES[bt]}")
res = content_validity_indices(scores[(bm, bl, bt)])
print(f"accuracy = {res['correct'].mean():.2f} (chance = .20)")
print(res.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))
print(res.groupby("keying")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))

print("\nItems NOT assigned to their intended construct (best configuration):")
print(res.loc[~res["correct"], ["item", "construct", "keying", "assigned", "correspondence", "margin"]].round(2).to_string(index=False))
print("\nTen weakest items by margin:")
print(res.nsmallest(10, "margin")[["item", "construct", "keying", "assigned", "correspondence", "margin"]].round(2).to_string(index=False))
print("\nNegatively keyed items, sorted by margin:")
print(res[res["keying"] == -1].sort_values("margin")[["item", "construct", "assigned", "correspondence", "margin"]].round(2).to_string(index=False))

# ---------------------------------------------------------------- 4. forced choice vs multi_label
clf = pipeline("zero-shot-classification", model=MODELS[bm], device=-1)
multi = classify(clf, LABELS[bl], TEMPLATES[bt], multi_label=True)
forced = scores[(bm, bl, bt)]
print("\n=== Forced choice versus multi_label=True (best configuration)")
for i in [0, 15]:
    print(f"\n{item_text[i]}  (intended: {items.loc[i, 'construct']}, keying {items.loc[i, 'keying']})")
    print(pd.DataFrame({"forced_choice": forced.loc[i], "multi_label": multi.loc[i]}).round(2))
print(f"\nrow sums, forced choice: min {forced.sum(axis=1).min():.2f}, max {forced.sum(axis=1).max():.2f}")
print(f"row sums, multi_label:   min {multi.sum(axis=1).min():.2f}, max {multi.sum(axis=1).max():.2f}")

res_multi = content_validity_indices(multi)
print(f"\nmulti_label accuracy (largest score wins) = {res_multi['correct'].mean():.2f}")
summary = pd.DataFrame({
    "keying": items["keying"],
    "intended_score": res_multi["correspondence"],
    "intended_above_.5": res_multi["correspondence"] > .5,
    "n_constructs_above_.5": (multi > .5).sum(axis=1),
    "no_construct_above_.5": (multi > .5).sum(axis=1) == 0,
})
print(summary.groupby("keying").mean().round(2).to_string())
print("\nNumber of constructs scoring above .5 per item (multi_label):")
print(summary["n_constructs_above_.5"].value_counts().sort_index().to_string())
print("\nmulti_label intended-construct score by construct and keying:")
print(res_multi.groupby(["construct", "keying"])["correspondence"].mean().round(2).unstack())

# ---------------------------------------------------------------- 5. follow-up: label both poles
# This step was added AFTER seeing that negatively keyed items fail. It is not part of the
# 27-configuration grid and is not used to choose the configuration saved below.
LOW_POLE = {
    "Extraversion": "the tendency to be quiet, reserved, and withdrawn, and to avoid the company and attention of other people",
    "Agreeableness": "the tendency to be cold, uncooperative, and inconsiderate toward other people, and to show little concern for their feelings and well-being",
    "Conscientiousness": "the tendency to be disorganized, irresponsible, careless, and undisciplined, and to put off tasks or carry them out sloppily",
    "Neuroticism": "the tendency to be calm, relaxed, and emotionally stable, and to rarely feel anxious, sad, stressed, or upset",
    "Openness": "the tendency to be unimaginative, conventional, and uninterested in ideas, abstract thinking, and learning new things",
}
high, low = LABELS["definition"], [LOW_POLE[c] for c in constructs]


def classify_two_poles(clf, template):
    """Forced choice among ten labels (two poles x five constructs); add the two poles of each construct."""
    out = clf(item_text, candidate_labels=high + low, hypothesis_template=template, batch_size=16)
    s = pd.DataFrame([dict(zip(o["labels"], o["scores"])) for o in out])
    return pd.DataFrame(s[high].values + s[low].values, columns=constructs), \
           pd.Series(np.where(s[high].values.sum(axis=1) >= .5, 1, -1))


print("\n=== Follow-up (post hoc): candidate labels for both poles of each construct, default template")
for m, name in MODELS.items():
    clf = pipeline("zero-shot-classification", model=name, device=-1)
    s2, pole = classify_two_poles(clf, TEMPLATES["default"])
    r2 = content_validity_indices(s2)
    print(f"\n{name}")
    print(f"accuracy = {r2['correct'].mean():.2f}; by keying: "
          f"positive {r2.loc[r2['keying'] == 1, 'correct'].mean():.2f}, negative {r2.loc[r2['keying'] == -1, 'correct'].mean():.2f}; "
          f"mean margin = {r2['margin'].mean():.2f}")
    # Does the more probable pole match the keying? The low pole of Neuroticism is emotional stability.
    print(f"pole matches keying for {(pole == items['keying']).mean():.2f} of items")
    print("Items NOT assigned to their intended construct:")
    print(r2.loc[~r2["correct"], ["item", "construct", "keying", "assigned", "correspondence", "margin"]].round(2).to_string(index=False))

res.assign(method="zero_shot_classification", model=MODELS[bm]).to_csv("results/01_zero_shot_classification.csv", index=False)
print("\nsaved results/01_zero_shot_classification.csv")
