"""Tutorial 2 - Content validity with a fine-tuned BERT-type classifier.

Part 1 shows that public "personality" classifiers (trained to predict a writer's traits)
do not work as item classifiers. Part 2 uses a classifier fine-tuned on IPIP items.
Set CV_ITEM_CLASSIFIER to a local folder to use a local copy of the model.
"""
import os
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

items = pd.read_csv("data/ipip50_big_five.csv")
defs = pd.read_csv("data/big_five_definitions.csv")
constructs = defs["construct"].tolist()
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()


def classify(model_name, texts, labels=None):
    """Return an items x constructs table of model outputs (probabilities)."""
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    if labels is None:
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    with torch.no_grad():
        enc = tok(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt")
        logits = model(**enc).logits
    return pd.DataFrame(torch.softmax(logits, dim=-1).numpy(), columns=labels)[constructs]


def content_validity_indices(score):
    out = items[["item_id", "item", "construct", "keying"]].copy()
    target = np.array([score.loc[i, c] for i, c in enumerate(items["construct"])])
    others = np.array([score.loc[i, [k for k in constructs if k != c]].values for i, c in enumerate(items["construct"])])
    out["assigned"] = score.idxmax(axis=1)
    out["correct"] = out["assigned"] == out["construct"]
    out["correspondence"] = target                          # probability of the intended construct
    out["distinctiveness"] = target - others.mean(axis=1)   # intended minus mean of the other four
    out["margin"] = target - others.max(axis=1)             # intended minus the strongest competitor
    return out


# ---- Part 1: public "personality" classifiers ---------------------------------------------
OCEAN = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]
PUBLIC = {"Minej/bert-base-personality": ["Extraversion", "Neuroticism", "Agreeableness", "Conscientiousness", "Openness"],
          "ppp57420/ocean-personality-distilbert": OCEAN}
print("=== Public 'personality' classifiers used as item classifiers")
for name, labels in PUBLIC.items():
    p = classify(name, item_text, labels)
    r = content_validity_indices(p)
    print(f"{name}: accuracy = {r['correct'].mean():.2f} (chance = .20); assigned = {r['assigned'].value_counts().to_dict()}")

# ---- Part 2: purpose-built item classifier -----------------------------------------------------
MODEL = os.environ.get("CV_ITEM_CLASSIFIER", "Pl2f/ipip-big-five-item-classifier")
prob = classify(MODEL, items["item"])   # bare stems: the format the classifier was trained on
res = content_validity_indices(prob)
print(f"\n=== Item classifier: {MODEL}")
print(f"accuracy = {res['correct'].mean():.2f} (chance = .20)")
print(res.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))
print(res.groupby("keying")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))
print("\nItems NOT assigned to their intended construct:")
print(res.loc[~res["correct"], ["item", "construct", "assigned", "margin"]].round(2).to_string(index=False))
print("\nFive weakest items by margin:")
print(res.nsmallest(5, "margin")[["item", "construct", "assigned", "margin"]].round(2).to_string(index=False))
print("\nShare of the 250 probabilities below .05 or above .95:",
      round(float(((prob.values < .05) | (prob.values > .95)).mean()), 2))

# Input format: the same items with "I" added, a format the classifier never saw in training
res_i = content_validity_indices(classify(MODEL, item_text))
print(f"accuracy with 'I' added = {res_i['correct'].mean():.2f}")
print(res_i.loc[~res_i["correct"], ["item", "construct", "assigned"]].to_string(index=False))

# The direction problem
pairs = ["Am the life of the party.", "Keep in the background.", "Am always prepared.", "Shirk my duties."]
print(classify(MODEL, pairs).round(2).assign(item=pairs).to_string(index=False))

# An item from outside the Big Five still receives a confident label
outside = ["Am satisfied with my pay.", "Trust my supervisor.", "Intend to quit my job within a year."]
print(classify(MODEL, outside).round(2).assign(item=outside).to_string(index=False))

res.assign(method="fine_tuned_bert", model="Pl2f/ipip-big-five-item-classifier").to_csv("results/02_fine_tuned_bert.csv", index=False)
