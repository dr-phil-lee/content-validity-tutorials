author: The authors
summary: Assess the content validity of Big Five personality items by treating each item-definition pair as a natural language inference problem.
id: cv-04-natural-language-inference
categories: content-validity, nlp, natural-language-inference
environments: Web
status: Draft
feedback link: https://github.com/

# Content Validity with Natural Language Inference

## Overview
Duration: 0:04:00

Content validity asks whether each item reflects the construct it is meant to measure, and only that construct. In this codelab you test that question with a natural language inference (NLI) model.

An NLI model reads two sentences. The first is the **premise**, a statement taken as given. The second is the **hypothesis**, a statement to be checked against the premise. The model returns three probabilities that sum to 1:

- **entailment**: if the premise is true, the hypothesis is true as well;
- **contradiction**: if the premise is true, the hypothesis is false;
- **neutral**: the premise does not settle the hypothesis either way.

Such models are trained on large collections of sentence pairs that people have labelled this way, such as MultiNLI with about 433,000 pairs (Williams et al., 2018).

This codelab maps the three classes onto a content validity judgment.

| NLI element | Content validation counterpart |
|---|---|
| Premise | The item, as a first-person statement: "I am the life of the party." |
| Hypothesis | A statement built from the construct definition: "This person tends to be sociable, talkative, ..." |
| Entailment | The item corresponds to the definition, as in a judge's high rating |
| Contradiction | The item describes the opposite pole of the construct (a negatively keyed item) |
| Neutral | The item is unrelated to the construct |

Negative
: The literature review behind this tutorial found no published study that formalizes content validity judgments as NLI in this way. The mapping is a proposal of the accompanying paper, and it needs testing. The results below are a first illustration on one set of 50 items, not evidence that the mapping holds in general.

Tutorial 1 uses the same kind of model as a ready-made zero-shot classifier (Yin et al., 2019). There the model is hidden inside a pipeline that returns a score for each candidate label. Here you call the model yourself, so you can see the three probabilities and decide what to do with them.

### What you will learn

- How to score a premise-hypothesis pair and read the three probabilities.
- How to build an item-by-construct matrix and turn it into a relevance score and a direction score.
- How well the direction score recovers the keying of each item, which embeddings cannot do.
- How much the results depend on the wording of the hypothesis and on the model.

### What you need

- A Google account to run the notebook in Colab, or Python 3.10+ on your own computer.
- No GPU and no API key. The main example downloads two models (about 1.6 GB together) and runs on a laptop CPU in a few minutes. The optional model comparison downloads two more models (about 2 GB) and takes a few more minutes.

## Set up
Duration: 0:02:00

Install the packages the codelab uses.

```bash
pip install -U transformers torch pandas
```

Then import them.

```python
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
```

## Load the items and the definitions
Duration: 0:03:00

The example uses the 50-item IPIP Big-Five Factor Markers (Goldberg, 1992), which are in the public domain. Each of the five traits has ten items, and each item has a known intended construct and keying direction (`1` = positively keyed, `-1` = negatively keyed).

```python
BASE = "https://raw.githubusercontent.com/dr-phil-lee/content-validity-tutorials/main/data/"
items = pd.read_csv(BASE + "ipip50_big_five.csv")
defs = pd.read_csv(BASE + "big_five_definitions.csv")

constructs = defs["construct"].tolist()
items.head()
```

```console
   item_id                             item          construct  keying
0        1        Am the life of the party.       Extraversion       1
1        2  Feel little concern for others.      Agreeableness      -1
2        3              Am always prepared.  Conscientiousness       1
3        4         Get stressed out easily.        Neuroticism       1
4        5          Have a rich vocabulary.           Openness       1
```

The emotional-stability items of the original markers are labelled Neuroticism here, with the keying reversed, so that "Get stressed out easily" is a positively keyed Neuroticism item. Of the 50 items, 32 are positively keyed and 18 negatively keyed.

IPIP items have no grammatical subject. Add "I" so that each item reads as a full sentence. These sentences are the premises.

```python
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()
item_text[:3]
```

```console
['I am the life of the party.', 'I feel little concern for others.', 'I am always prepared.']
```

## Score one pair by hand
Duration: 0:06:00

Load an NLI model. This kind of model is called a **cross-encoder**: it reads the premise and the hypothesis together in one pass, where an embedding model reads each sentence alone. `cross-encoder/nli-deberta-v3-base` is a fairly small model trained on two general NLI datasets (SNLI and MultiNLI).

```python
name = "cross-encoder/nli-deberta-v3-base"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).eval()
model.config.id2label
```

```console
{0: 'contradiction', 1: 'entailment', 2: 'neutral'}
```

`id2label` tells you which output position belongs to which class. Now score one pair. The tokenizer takes the premise first and the hypothesis second. The model returns three raw scores (logits), and `softmax` turns them into probabilities.

```python
premise = "I am the life of the party."
hypothesis = "This person is extraverted."

enc = tok(premise, hypothesis, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1)[0]

for i, p in enumerate(probs):
    print(f"{model.config.id2label[i]:14s}{p:.3f}")
```

```console
contradiction 0.000
entailment    0.986
neutral       0.014
```

The model is almost certain that someone who is the life of the party is extraverted.

Now load a second, larger model. `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` was trained on five NLI datasets with 885,242 pairs, according to its model card (see also Laurer et al., 2024). The rest of the codelab uses this model. The step "Compare models and choose a configuration" shows how it was chosen.

```python
NAME = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME).eval()
model.config.id2label
```

```console
{0: 'entailment', 1: 'neutral', 2: 'contradiction'}
```

Negative
: The label order differs between the two models. Always read it from `model.config.id2label`. If you assume an order, you may read contradiction as entailment without any error message.

The function below scores many pairs at once and returns the columns in a fixed order, whatever the model's own order is.

```python
CLASSES = ["entailment", "neutral", "contradiction"]

def nli_probs(tok, model, premises, hypotheses, batch_size=32):
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    out = []
    for i in range(0, len(premises), batch_size):
        enc = tok(premises[i:i + batch_size], hypotheses[i:i + batch_size],
                  return_tensors="pt", padding=True)
        with torch.no_grad():
            out.append(torch.softmax(model(**enc).logits, dim=-1).numpy())
    return pd.DataFrame(np.vstack(out), columns=labels)[CLASSES]

premises = ["I am the life of the party.", "I keep in the background.", "I have a rich vocabulary."]
p = nli_probs(tok, model, premises, ["This person is extraverted."] * 3)
p.insert(0, "premise", premises)
p.round(3)
```

```console
                       premise  entailment  neutral  contradiction
0  I am the life of the party.       0.971    0.028          0.001
1    I keep in the background.       0.000    0.001          0.999
2    I have a rich vocabulary.       0.004    0.995          0.001
```

The three items land in the three classes the mapping predicts. The positively keyed Extraversion item is entailed, the negatively keyed Extraversion item is contradicted, and the Openness item is neutral.

## Build the item-by-construct matrix
Duration: 0:05:00

A short label such as "extraverted" leaves the model to guess what the construct covers. A content validity judgment is made against a definition, so build each hypothesis from the definition. The definitions start with "The tendency to"; replace that with "This person tends to".

```python
hyp_definition = defs["definition"].str.replace("The tendency", "This person tends", n=1).tolist()
for h in hyp_definition:
    print(h)
```

```console
This person tends to be sociable, talkative, assertive, and energetic, and to seek out and enjoy the company and attention of other people.
This person tends to be compassionate, cooperative, and considerate toward other people, and to show concern for their feelings and well-being.
This person tends to be organized, responsible, careful, and self-disciplined, and to plan ahead and carry out tasks thoroughly and on time.
This person tends to experience negative emotions such as anxiety, worry, sadness, and irritability, and to be easily stressed, upset, or moody.
This person tends to be imaginative, intellectually curious, and creative, and to enjoy ideas, abstract thinking, and learning new things.
```

Negative
: The definitions were written for this tutorial. Results depend on how a definition is worded, so in your own research use the definition from the source that introduced the construct.

Now pair every item with every hypothesis. That gives 50 x 5 = 250 pairs and three 50 x 5 tables, one per class.

```python
def score_matrix(tok, model, hyps, swap=False):
    prem = [it for it in item_text for _ in hyps]
    hyp = [h for _ in item_text for h in hyps]
    p = nli_probs(tok, model, hyp, prem) if swap else nli_probs(tok, model, prem, hyp)
    return {k: pd.DataFrame(p[k].values.reshape(len(item_text), len(hyps)), columns=constructs)
            for k in CLASSES}

P = score_matrix(tok, model, hyp_definition)
E, N, C = P["entailment"], P["neutral"], P["contradiction"]
E.round(2).head()
```

```console
   Extraversion  Agreeableness  Conscientiousness  Neuroticism  Openness
0          0.71           0.03               0.01         0.00      0.14
1          0.00           0.00               0.00         0.01      0.01
2          0.01           0.01               0.32         0.01      0.01
3          0.00           0.00               0.00         0.97      0.00
4          0.01           0.01               0.00         0.00      0.01
```

Each row is an item and each column a construct. Row 0, "I am the life of the party", has its largest entailment value under Extraversion. Row 1, "I feel little concern for others", is entailed by nothing, because it is negatively keyed. Look at the contradiction table for the same rows.

```python
C.round(2).head()
```

```console
   Extraversion  Agreeableness  Conscientiousness  Neuroticism  Openness
0          0.00            0.0               0.04         0.83      0.00
1          0.99            1.0               1.00         0.77      0.01
2          0.01            0.0               0.00         0.01      0.00
3          0.93            0.0               0.80         0.00      0.03
4          0.00            0.0               0.00         0.00      0.00
```

Row 1 contradicts the Agreeableness definition with a probability of 1.0, as the mapping predicts. It also contradicts the Extraversion and Conscientiousness definitions, and row 0 contradicts the Neuroticism definition (.83). The model treats several trait descriptions as incompatible with each other. Keep this in mind; it limits the next step.

## Compute content validity indices
Duration: 0:07:00

To assign an item to a construct you need one relevance value per cell. Entailment alone will not do, because a negatively keyed item is about its construct and is never entailed by it. Three candidates:

- `entailment`: the entailment probability alone;
- `ent_plus_con`: entailment plus contradiction, which equals 1 minus neutral;
- `max_ent_con`: the larger of entailment and contradiction.

The last two treat entailment and contradiction as two ways of being about the construct. The indices are the same three as in tutorial 3, computed on the relevance table.

| Index | Computation | Human-judge analogue |
|---|---|---|
| Correspondence | Relevance to the intended definition | Definitional correspondence (Hinkin & Tracey, 1999; *htc* in Colquitt et al., 2019) |
| Distinctiveness | Intended relevance minus the mean of the other four | Definitional distinctiveness (*htd* in Colquitt et al., 2019) |
| Margin | Intended relevance minus the largest other relevance | The item-sort question: would a judge assign the item elsewhere? (Anderson & Gerbing, 1991) |

```python
def content_validity_indices(sim):
    out = items[["item_id", "item", "construct", "keying"]].copy()
    target = np.array([sim.loc[i, c] for i, c in enumerate(items["construct"])])
    others = np.array([sim.loc[i, [k for k in constructs if k != c]].values
                       for i, c in enumerate(items["construct"])])
    out["assigned"] = sim.idxmax(axis=1)
    out["correct"] = out["assigned"] == out["construct"]
    out["correspondence"] = target
    out["distinctiveness"] = target - others.mean(axis=1)
    out["margin"] = target - others.max(axis=1)
    return out

def relevance(P, score):
    E, C = P["entailment"], P["contradiction"]
    return {"entailment": E, "ent_plus_con": E + C, "max_ent_con": np.maximum(E, C)}[score]

SCORES = ["entailment", "ent_plus_con", "max_ent_con"]
for s in SCORES:
    r = content_validity_indices(relevance(P, s))
    print(f"{s:13s} all = {r['correct'].mean():.2f}   "
          f"positively keyed = {r.loc[r['keying'] == 1, 'correct'].mean():.2f}   "
          f"negatively keyed = {r.loc[r['keying'] == -1, 'correct'].mean():.2f}")
```

```console
entailment    all = 0.54   positively keyed = 0.84   negatively keyed = 0.00
ent_plus_con  all = 0.72   positively keyed = 0.59   negatively keyed = 0.94
max_ent_con   all = 0.72   positively keyed = 0.59   negatively keyed = 0.94
```

Entailment alone assigns none of the 18 negatively keyed items to their construct. Adding contradiction fixes that and costs accuracy on the positively keyed items, which drops from .84 to .59. The step "Compare models and choose a configuration" explains why `max_ent_con` is used from here on.

```python
res = content_validity_indices(relevance(P, "max_ent_con"))
print(f"accuracy = {res['correct'].mean():.2f} (chance = .20)")
res.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2)
```

```console
accuracy = 0.72 (chance = .20)
                   correct  correspondence  distinctiveness  margin
construct
Agreeableness          0.8            0.81             0.59    0.32
Conscientiousness      0.9            0.67             0.55    0.42
Extraversion           0.7            0.64             0.56    0.36
Neuroticism            0.5            0.85             0.50    0.00
Openness               0.7            0.39             0.35    0.27
```

The model assigns 36 of the 50 items to their intended trait. That is well above chance and well below the embedding models of tutorial 3 (.86 and .98). It is in the range of the one earlier study that used off-the-shelf zero-shot models to assign IPIP items to constructs, which reported 57% to 70% per model in a five-option task (Hernandez & Nie, 2023). Look at the items the model places elsewhere.

```python
res.loc[~res["correct"], ["item", "construct", "keying", "assigned", "margin"]].round(2)
```

```console
                                         item          construct  keying           assigned  margin
0                   Am the life of the party.       Extraversion       1        Neuroticism   -0.12
6                    Am interested in people.      Agreeableness       1       Extraversion   -0.03
10            Feel comfortable around people.       Extraversion       1        Neuroticism   -0.77
13                        Worry about things.        Neuroticism       1       Extraversion   -0.41
23                       Am easily disturbed.        Neuroticism       1  Conscientiousness   -0.05
31        Am not really interested in others.      Agreeableness      -1       Extraversion   -0.00
32                                Like order.  Conscientiousness       1           Openness   -0.03
34             Am quick to understand things.           Openness       1      Agreeableness   -0.00
38                 Have frequent mood swings.        Neuroticism       1  Conscientiousness   -0.03
39                       Use difficult words.           Openness       1  Conscientiousness   -0.01
40  Don't mind being the center of attention.       Extraversion       1      Agreeableness   -0.15
43                      Get irritated easily.        Neuroticism       1      Agreeableness   -0.11
44           Spend time reflecting on things.           Openness       1       Extraversion   -0.97
48                           Often feel blue.        Neuroticism       1       Extraversion   -0.36
```

Thirteen of the 14 are positively keyed. "Am the life of the party" is assigned to Neuroticism: it is entailed by the Extraversion definition (.71), and it contradicts the Neuroticism definition even more strongly (.83). "Often feel blue" and "Worry about things" go to Extraversion because the model reads them as contradicting a sociable, energetic person. In 12 of the 14 cases the wrong construct wins through contradiction. A contradiction score therefore does not only mean "this item is the opposite pole of this construct". It can also mean "this item describes someone who is unlikely to fit this other description".

Negative
: The probabilities have no absolute meaning as ratings. A correspondence of .39 for Openness is not a weak rating on a judge's scale. Use the indices to rank items within one model and one set of hypotheses, not to pass or fail them.

## Detect the keying of each item
Duration: 0:05:00

Tutorial 3 showed that embeddings place "I am the life of the party" and "I keep in the background" close together and cannot tell which pole an item describes. NLI has a class for that. Define a **direction score** as entailment minus contradiction for the item's intended construct. It runs from -1 to 1. A positive value says the item is keyed toward the construct, a negative value says it is keyed away from it.

```python
def add_keying(res, P):
    direction = P["entailment"] - P["contradiction"]
    res = res.copy()
    res["direction"] = [direction.loc[i, c] for i, c in enumerate(items["construct"])]
    res["keying_detected"] = np.where(res["direction"] > 0, 1, -1)
    return res

res = add_keying(res, P)
res["key_ok"] = res["keying_detected"] == res["keying"]
print(f"keying agreement = {res['key_ok'].mean():.2f}")
print(res.groupby("construct")["key_ok"].mean().to_dict())
res.groupby("keying")[["key_ok", "direction"]].mean().round(2)
```

```console
keying agreement = 1.00
{'Agreeableness': 1.0, 'Conscientiousness': 1.0, 'Extraversion': 1.0, 'Neuroticism': 1.0, 'Openness': 1.0}
        key_ok  direction
keying
-1         1.0      -0.99
 1         1.0       0.49
```

The sign of the direction score matches the scale key for all 50 items, in every construct, so there are no failing items to list for this configuration. Other configurations do fail on some items; the step "Compare models and choose a configuration" lists them.

Look at three items against their own construct.

```python
show = [0, 15, 8]
ex = items.loc[show, ["item", "construct", "keying"]].copy()
for k in CLASSES:
    ex[k] = [P[k].loc[i, items.loc[i, "construct"]] for i in show]
ex.round(3)
```

```console
                            item     construct  keying  entailment  neutral  contradiction
0      Am the life of the party.  Extraversion       1       0.708    0.291          0.001
15       Keep in the background.  Extraversion      -1       0.001    0.018          0.981
8   Am relaxed most of the time.   Neuroticism      -1       0.000    0.002          0.997
```

The negatively keyed items are contradicted with near certainty (mean direction -.99). The positively keyed items are entailed with less confidence (mean direction .49), and the remainder goes to neutral.

Positive
: This is where NLI adds something to the embedding approach. Embeddings assigned more items to the right construct. NLI, given the construct, recovered the keying of every item.

## Test the wording of the hypothesis
Duration: 0:06:00

The hypothesis is a sentence you write, so check how much the results depend on it. Compare three formats: a short trait label, the full definition, and a plain paraphrase.

```python
PARAPHRASE = {"Extraversion": "This person is outgoing and likes being with other people.",
              "Agreeableness": "This person is kind and cares about other people.",
              "Conscientiousness": "This person is orderly, careful, and hard-working.",
              "Neuroticism": "This person is often anxious, upset, or moody.",
              "Openness": "This person is imaginative and likes ideas and learning."}
HYPOTHESES = {"label": ("This person is " + defs["short_label"] + ".").tolist(),
              "definition": hyp_definition,
              "paraphrase": [PARAPHRASE[c] for c in constructs]}
HYPOTHESES["label"]
```

```console
['This person is extraverted.', 'This person is agreeable.', 'This person is conscientious.', 'This person is neurotic.', 'This person is open to experience.']
```

The paraphrases were written for this tutorial before any model was run and were not edited afterwards.

```python
def evaluate(P, score="max_ent_con"):
    return add_keying(content_validity_indices(relevance(P, score)), P)

def summarize(P):
    r = evaluate(P)
    return {"accuracy": r["correct"].mean(),
            "keying_agreement": (r["keying_detected"] == r["keying"]).mean(),
            "mean_neutral_intended": np.mean([P["neutral"].loc[i, c] for i, c in enumerate(items["construct"])])}

by_wording = {fmt: score_matrix(tok, model, hyps) for fmt, hyps in HYPOTHESES.items()}
pd.DataFrame({fmt: summarize(Pw) for fmt, Pw in by_wording.items()}).T.round(2)
```

```console
            accuracy  keying_agreement  mean_neutral_intended
label           0.46              0.98                   0.59
definition      0.72              1.00                   0.33
paraphrase      0.66              1.00                   0.50
```

Accuracy moves from .46 to .72 with the wording alone. With the short label, the model calls the average item neutral toward its own construct (.59). Keying detection is much more stable: 49 or 50 of 50 items under every wording. The one failure with the label format is "Have difficulty understanding abstract ideas", a negatively keyed Openness item that receives a positive direction score against "This person is open to experience."

The wording also changes which construct an item is assigned to.

```python
assigned = pd.DataFrame({fmt: evaluate(Pw)["assigned"] for fmt, Pw in by_wording.items()})
print((assigned.nunique(axis=1) == 1).sum(), "of", len(assigned), "items get the same construct under all three wordings")
```

```console
19 of 50 items get the same construct under all three wordings
```

### Swap premise and hypothesis

Entailment has a direction. An item is a specific instance of a broad definition, so the item should be the premise. Swap the two once to see what happens.

```python
pd.Series(summarize(score_matrix(tok, model, hyp_definition, swap=True))).round(2)
```

```console
accuracy                 0.56
keying_agreement         1.00
mean_neutral_intended    0.74
dtype: float64
```

With the definition as premise and the item as hypothesis, accuracy falls from .72 to .56 and the mean neutral probability for the intended construct rises from .33 to .74. Knowing that a person tends to be sociable does not establish that this person is the life of the party, so the model answers "neutral". Contradictions survive the swap, and keying agreement stays at 1.00.

## Compare models and choose a configuration
Duration: 0:07:00

So far you have used one model. This step runs four openly available NLI models with the three hypothesis formats and the three relevance scores. It is optional: it downloads two more models and takes a few minutes on a CPU. You can read the output below instead.

```python
MODELS = ["cross-encoder/nli-deberta-v3-base",
          "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
          "facebook/bart-large-mnli",
          "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"]

rows = []
for m_name in MODELS:
    t = AutoTokenizer.from_pretrained(m_name)
    m = AutoModelForSequenceClassification.from_pretrained(m_name).eval()
    for fmt, hyps in HYPOTHESES.items():
        Pm = score_matrix(t, m, hyps)
        row = {"model": m_name.split("/")[1], "hypothesis": fmt}
        for s in SCORES:
            row[s] = evaluate(Pm, s)["correct"].mean()
        r = evaluate(Pm)
        row["keying_agreement"] = (r["keying_detected"] == r["keying"]).mean()
        row["keying_failures"] = r.loc[r["keying_detected"] != r["keying"], "item"].tolist()
        rows.append(row)
    del t, m
grid = pd.DataFrame(rows)
print(grid.drop(columns="keying_failures").round(2).to_string(index=False))
```

```console
                                      model hypothesis  entailment  ent_plus_con  max_ent_con  keying_agreement
                        nli-deberta-v3-base      label        0.22          0.24         0.24              0.86
                        nli-deberta-v3-base definition        0.46          0.50         0.52              1.00
                        nli-deberta-v3-base paraphrase        0.50          0.34         0.34              1.00
            DeBERTa-v3-base-mnli-fever-anli      label        0.24          0.24         0.26              0.88
            DeBERTa-v3-base-mnli-fever-anli definition        0.46          0.56         0.58              0.92
            DeBERTa-v3-base-mnli-fever-anli paraphrase        0.64          0.64         0.64              0.98
                            bart-large-mnli      label        0.32          0.24         0.22              0.78
                            bart-large-mnli definition        0.50          0.38         0.40              1.00
                            bart-large-mnli paraphrase        0.56          0.34         0.36              0.98
DeBERTa-v3-large-mnli-fever-anli-ling-wanli      label        0.32          0.46         0.46              0.98
DeBERTa-v3-large-mnli-fever-anli-ling-wanli definition        0.54          0.72         0.72              1.00
DeBERTa-v3-large-mnli-fever-anli-ling-wanli paraphrase        0.58          0.64         0.66              1.00
```

Read the table by column.

- **Construct assignment is weak.** Accuracy runs from .22 to .72. With the short label, the first three models score between .22 and .32, at or near the chance level of .20.
- **No relevance score is best everywhere.** Averaged over the twelve rows, the three scores reach .44, .44, and .45. They fail on different items: entailment alone is right for 66% of the positively keyed and 6% of the negatively keyed items, and `max_ent_con` for 28% and 75%.
- **Keying detection is strong when the hypothesis describes the construct.** With the definition or the paraphrase, agreement is between .92 and 1.00 for every model. With the short label it is between .78 and .98.

The configuration used in this codelab was chosen by a rule fixed in the script: take the highest accuracy; break ties by keying agreement; break remaining ties by the relevance score with the higher mean accuracy over the twelve rows. The large DeBERTa model with definition hypotheses reaches .72 with both `ent_plus_con` and `max_ent_con`, both have a keying agreement of 1.00, and `max_ent_con` has the higher mean (.450 against .442).

Negative
: The configuration was chosen on the same 50 items it is evaluated on. Picking the best of 36 configurations and then reporting its accuracy flatters the result. Expect lower numbers on new items. The margin between `max_ent_con` and `ent_plus_con` is far too small to support a general preference.

These are the items whose keying was not detected, by configuration.

```python
for _, g in grid.iterrows():
    print(f"{g['model'][:31]:32s}{g['hypothesis']:11s}{'; '.join(g['keying_failures']) or '(none)'}")
```

```console
nli-deberta-v3-base             label      Don't talk a lot.; Keep in the background.; Have excellent ideas.; Don't like to draw attention to myself.; Use difficult words.; Spend time reflecting on things.; Am quiet around strangers.
nli-deberta-v3-base             definition (none)
nli-deberta-v3-base             paraphrase (none)
DeBERTa-v3-base-mnli-fever-anli label      Feel little concern for others.; Leave my belongings around.; Have difficulty understanding abstract ideas.; Keep in the background.; Am not interested in abstract ideas.; Spend time reflecting on things.
DeBERTa-v3-base-mnli-fever-anli definition Leave my belongings around.; Have difficulty understanding abstract ideas.; Keep in the background.; Don't like to draw attention to myself.
DeBERTa-v3-base-mnli-fever-anli paraphrase Have difficulty understanding abstract ideas.
bart-large-mnli                 label      Leave my belongings around.; Feel comfortable around people.; Am not interested in abstract ideas.; Get upset easily.; Talk to a lot of different people at parties.; Change my mood a lot.; Have frequent mood swings.; Use difficult words.; Feel others' emotions.; Get irritated easily.; Often feel blue.
bart-large-mnli                 definition (none)
bart-large-mnli                 paraphrase Like order.
DeBERTa-v3-large-mnli-fever-anl label      Have difficulty understanding abstract ideas.
DeBERTa-v3-large-mnli-fever-anl definition (none)
DeBERTa-v3-large-mnli-fever-anl paraphrase (none)
```

The failures are a mix. Some are negatively keyed items that describe the low pole through behavior and contain no negation word ("Keep in the background", "Leave my belongings around"). Others are positively keyed items for which entailment and contradiction are both close to zero, so the sign of the difference is noise.

## Know the limitations
Duration: 0:06:00

Each limitation below comes with evidence from the runs above.

**The result depends on the wording of the hypothesis.** With one model, accuracy ranged from .46 to .72 across three wordings of the same constructs, and only 19 of 50 items kept the same assigned construct. Earlier work on entailment-based classification also reports large variation across datasets and setups (Ma et al., 2021).

**The probabilities are not calibrated ratings.** Most of them sit at the extremes, and items that the scale authors all keyed to a construct receive very different values.

```python
allp = np.concatenate([E.values.ravel(), N.values.ravel(), C.values.ravel()])
print(f"share of the {len(allp)} probabilities below .05 or above .95 = {((allp < .05) | (allp > .95)).mean():.2f}")
pos = res.loc[res["keying"] == 1, "correspondence"]
print(f"correspondence of the {len(pos)} positively keyed items: min = {pos.min():.2f}, median = {pos.median():.2f}, max = {pos.max():.2f}")
```

```console
share of the 750 probabilities below .05 or above .95 = 0.82
correspondence of the 32 positively keyed items: min = 0.01, median = 0.49, max = 0.97
```

"Have a rich vocabulary" is an established Openness marker and has a correspondence of .01. The model does not accept that a rich vocabulary establishes that a person is imaginative and curious. That is defensible as logic and unhelpful as a content validity rating. A human judge rates how well an item represents a construct; an NLI model checks whether the item strictly implies the hypothesis.

**Contradiction is not specific to the intended construct.** The models were trained on general-purpose NLI datasets (the model cards list SNLI, MultiNLI, FEVER-NLI, ANLI, LingNLI, and WANLI), not on psychological items. They treat descriptions of different traits as partly incompatible.

```python
off = np.array([[k != c for k in constructs] for c in items["construct"]])
print(f"mean entailment with the four non-intended constructs    = {E.values[off].mean():.2f}")
print(f"mean contradiction with the four non-intended constructs = {C.values[off].mean():.2f}")
print(f"non-intended pairs (of 200) with contradiction above .50 = {(C.values[off] > .5).sum()}")
```

```console
mean entailment with the four non-intended constructs    = 0.03
mean contradiction with the four non-intended constructs = 0.14
non-intended pairs (of 200) with contradiction above .50 = 26
```

An item rarely entails a construct it does not belong to. It contradicts one in 26 of 200 cases. This is why relevance scores that include contradiction misassign positively keyed items, and it means that the direction score is only interpretable for a construct you already have reason to link to the item.

**Negation is handled bluntly.** Negate a few items by hand and score them against their own construct.

```python
probe = [("I am the life of the party.", "Extraversion"), ("I am not the life of the party.", "Extraversion"),
         ("I am always prepared.", "Conscientiousness"), ("I am not always prepared.", "Conscientiousness"),
         ("I am never prepared.", "Conscientiousness"),
         ("I am relaxed most of the time.", "Neuroticism"), ("I am not relaxed most of the time.", "Neuroticism"),
         ("I am not interested in abstract ideas.", "Openness"), ("I am not uninterested in abstract ideas.", "Openness")]
hyp_of = dict(zip(constructs, hyp_definition))
pr = nli_probs(tok, model, [p for p, _ in probe], [hyp_of[c] for _, c in probe])
pr.insert(0, "premise", [p for p, _ in probe])
print(pr.round(2).to_string(index=False))
```

```console
                                 premise  entailment  neutral  contradiction
             I am the life of the party.        0.71     0.29           0.00
         I am not the life of the party.        0.00     0.01           0.99
                   I am always prepared.        0.32     0.68           0.00
               I am not always prepared.        0.00     0.01           0.99
                    I am never prepared.        0.00     0.00           1.00
          I am relaxed most of the time.        0.00     0.00           1.00
      I am not relaxed most of the time.        0.84     0.16           0.00
  I am not interested in abstract ideas.        0.00     0.03           0.97
I am not uninterested in abstract ideas.        0.01     0.99           0.00
```

Simple negation flips the result in the expected direction, including for a negatively keyed item ("not relaxed" is entailed by the Neuroticism definition). Two cases show the limits. "I am not always prepared" is a mild statement and is scored like "I am never prepared" (contradiction .99 and 1.00). The double negation "not uninterested" does not return to entailment; it goes to neutral. With the smaller `cross-encoder/nli-deberta-v3-base` model, "I am relaxed most of the time" is neutral toward the Neuroticism definition (.99) and so is "I am not relaxed most of the time" (.99). NLI benchmarks contain few negations that matter for the label, and models trained on them are known to handle negation poorly (Hossain et al., 2020). Check negated and reverse-worded items by hand.

**The benchmark is the scale key, not expert judgment.** Accuracy and keying agreement here are measured against the published scoring key of well-known items. No comparison with subject matter expert ratings was made.

## Apply it to your own scale
Duration: 0:05:00

To use the method on your own items, replace the two data frames and write one hypothesis per construct.

```python
items = pd.DataFrame({
    "item_id": [1, 2],
    "item": ["Your first item.", "Your second item."],
    "construct": ["Construct A", "Construct B"],
    "keying": [1, -1],
})
defs = pd.DataFrame({
    "construct": ["Construct A", "Construct B"],
    "definition": ["Definition of construct A.", "Definition of construct B."],
})
constructs = defs["construct"].tolist()
item_text = items["item"].tolist()              # full first-person sentences
hyps = ["This person ... (statement built from definition A).",
        "This person ... (statement built from definition B)."]

P = score_matrix(tok, model, hyps)
res = evaluate(P)
```

Keep these points in mind when you report results.

- **Write items and hypotheses as full sentences about the same person.** The item is the premise ("I ...") and the definition becomes the hypothesis ("This person ...").
- **Report the exact hypotheses, the model, and the relevance score.** All three change the result.
- **Try at least two wordings and two models.** Trust a flag that appears under each of them more than one that appears once.
- **Use the direction score as a keying check.** A sign that disagrees with your scoring key is a reason to reread the item. Values near zero carry no information about direction.
- **Do not use NLI alone to assign items to constructs.** On these items an embedding model did that better. Use the two together: embeddings for which construct, NLI for which pole.
- **Treat the output as a screen.** Flagged items go to human experts; unflagged items are not thereby validated.

## Summary
Duration: 0:02:00

You treated each item as a premise and each construct definition as a hypothesis, scored all 250 pairs with an NLI model, and turned the entailment and contradiction probabilities into a relevance score and a direction score. In the best of the tested configurations, the model assigned 72% of the 50 Big Five items to their intended trait, which is below the embedding models of tutorial 3, and it recovered the keying direction of all 50 items, which embeddings cannot do. Across four models and three hypothesis wordings, accuracy ranged from .22 to .72 and keying agreement from .78 to 1.00. Whether the NLI framing of content validity holds beyond these items, and how it relates to expert ratings, is an open question.

### References

- Anderson, J. C., & Gerbing, D. W. (1991). Predicting the performance of measures in a confirmatory factor analysis with a pretest assessment of their substantive validities. *Journal of Applied Psychology, 76*(5), 732–740. https://doi.org/10.1037/0021-9010.76.5.732
- Colquitt, J. A., Sabey, T. B., Rodell, J. B., & Hill, E. T. (2019). Content validation guidelines: Evaluation criteria for definitional correspondence and definitional distinctiveness. *Journal of Applied Psychology, 104*(10), 1243–1265. https://doi.org/10.1037/apl0000406
- Goldberg, L. R. (1992). The development of markers for the Big-Five factor structure. *Psychological Assessment, 4*(1), 26–42.
- Hernandez, I., & Nie, W. (2023). The AI-IP: Minimizing the guesswork of personality scale item development through artificial intelligence. *Personnel Psychology, 76*(4), 1011–1035. https://doi.org/10.1111/peps.12543
- Hinkin, T. R., & Tracey, J. B. (1999). An analysis of variance approach to content validation. *Organizational Research Methods, 2*(2), 175–186. https://doi.org/10.1177/109442819922004
- Hossain, M. M., Kovatchev, V., Dutta, P., Kao, T., Wei, E., & Blanco, E. (2020). An analysis of natural language inference benchmarks through the lens of negation. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing* (pp. 9106–9118). Association for Computational Linguistics. https://aclanthology.org/2020.emnlp-main.732/
- Laurer, M., van Atteveldt, W., Casas, A., & Welbers, K. (2024). Less annotating, more classifying: Addressing the data scarcity issue of supervised machine learning with deep transfer learning and BERT-NLI. *Political Analysis, 32*(1), 84–100. https://doi.org/10.1017/pan.2023.20
- Ma, T., Yao, J.-G., Lin, C.-Y., & Zhao, T. (2021). Issues with entailment-based zero-shot text classification. In *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 2: Short Papers)* (pp. 786–796). Association for Computational Linguistics. https://doi.org/10.18653/v1/2021.acl-short.99
- Williams, A., Nangia, N., & Bowman, S. R. (2018). A broad-coverage challenge corpus for sentence understanding through inference. In *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long Papers)* (pp. 1112–1122). Association for Computational Linguistics. https://aclanthology.org/N18-1101/
- Yin, W., Hay, J., & Roth, D. (2019). Benchmarking zero-shot text classification: Datasets, evaluation and entailment approach. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing* (pp. 3914–3923). Association for Computational Linguistics. https://aclanthology.org/D19-1404/
