author: The authors
summary: Assess the content validity of Big Five personality items with off-the-shelf zero-shot classifiers, the computational counterpart of the item-sort task.
id: cv-01-zero-shot-classification
categories: content-validity, nlp, zero-shot
environments: Web
status: Draft
feedback link: https://github.com/

# Content Validity with Zero-Shot Classification

## Overview
Duration: 0:03:00

Content validity asks whether each item reflects the construct it is meant to measure, and only that construct. One traditional way to check this is the item-sort task (Anderson & Gerbing, 1991): judges read each item and assign it to the one construct they think it measures. In this codelab a language model does a first pass of that sorting.

A zero-shot classifier assigns a text to one of a set of candidate labels that you supply when you run it. "Zero-shot" means the model has seen no training examples for your labels. You give it an item and five construct labels, and it returns a score for each label.

The Hugging Face `zero-shot-classification` pipeline does this with natural language inference (NLI) under the hood (Yin et al., 2019). An NLI model reads two sentences, a premise and a hypothesis, and judges whether the premise entails the hypothesis, that is, whether the hypothesis must be true if the premise is true. The pipeline uses the item as the premise and builds one hypothesis per label, such as "This example is Extraversion." The label whose hypothesis is most strongly entailed wins. Tutorial 4 opens this mechanism up. Here you use it as a ready-made classifier.

You will use three models:

- `facebook/bart-large-mnli`, a widely used zero-shot classifier trained on the MultiNLI corpus.
- `MoritzLaurer/deberta-v3-base-zeroshot-v2.0`, a smaller model trained specifically for zero-shot classification (Laurer et al., 2023).
- `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, a larger model trained on five NLI datasets.

### What you will learn

- How to sort items into constructs with a zero-shot classifier.
- How much the results depend on the model, the wording of the labels, and the hypothesis template.
- How to turn the scores into the item-level indices used in tutorial 3: correspondence, distinctiveness, and margin.
- Why a zero-shot classifier misplaces most negatively keyed items, and one way to reduce the problem.

### What you need

- A Google account to run the notebook in Colab, or Python 3.10+ on your own computer.
- No GPU and no API key. The three models are a download of about 2.9 GB in total. The full comparison takes several minutes on a laptop CPU.

Negative
: The results in this codelab are less favourable than those of the embedding codelabs. The first configuration you run performs at chance. We report every result as it came out, because the pattern of failures is the main lesson.

## Set up
Duration: 0:02:00

Install the packages the codelab uses.

```bash
pip install -U transformers torch pandas
```

Then import them. The `display.width` option only keeps wide tables on one line.

```python
import numpy as np
import pandas as pd
from transformers import pipeline

pd.set_option("display.width", 200)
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

The emotional-stability items of the original markers are labelled Neuroticism here, with the keying reversed, so that "Get stressed out easily" is a positively keyed Neuroticism item. Of the 50 items, 32 are positively keyed and 18 are negatively keyed.

The definitions file holds a short adjective label and a one-sentence definition for each trait.

```python
defs[["construct", "short_label"]]
```

```console
           construct         short_label
0       Extraversion         extraverted
1      Agreeableness           agreeable
2  Conscientiousness       conscientious
3        Neuroticism            neurotic
4           Openness  open to experience
```

```python
for c, d in zip(defs["construct"], defs["definition"]):
    print(f"{c}: {d}")
```

```console
Extraversion: The tendency to be sociable, talkative, assertive, and energetic, and to seek out and enjoy the company and attention of other people.
Agreeableness: The tendency to be compassionate, cooperative, and considerate toward other people, and to show concern for their feelings and well-being.
Conscientiousness: The tendency to be organized, responsible, careful, and self-disciplined, and to plan ahead and carry out tasks thoroughly and on time.
Neuroticism: The tendency to experience negative emotions such as anxiety, worry, sadness, and irritability, and to be easily stressed, upset, or moody.
Openness: The tendency to be imaginative, intellectually curious, and creative, and to enjoy ideas, abstract thinking, and learning new things.
```

Negative
: The definitions were written for this tutorial. Results depend on how a definition is worded, so in your own research use the definition from the source that introduced the construct.

IPIP items have no grammatical subject. Add "I" so that each item reads as a full sentence.

```python
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()
item_text[:3]
```

```console
['I am the life of the party.', 'I feel little concern for others.', 'I am always prepared.']
```

## Classify one item
Duration: 0:04:00

Load the first model and classify a single item. The candidate labels are the five trait names.

```python
clf = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

out = clf("I am the life of the party.", candidate_labels=constructs)
for label, score in zip(out["labels"], out["scores"]):
    print(f"{label:18s} {score:.3f}")
```

```console
Agreeableness      0.411
Extraversion       0.318
Openness           0.167
Neuroticism        0.064
Conscientiousness  0.040
```

Behind this call the pipeline built five sentence pairs. The premise was always the item. The hypotheses were "This example is Extraversion.", "This example is Agreeableness.", and so on. The sentence "This example is {}." is the pipeline's default `hypothesis_template`, and `{}` is where each label goes. The model produced an entailment score for each pair, and the pipeline rescaled the five scores so that they sum to 1.

The result is wrong. A textbook Extraversion item goes to Agreeableness, with Extraversion second. The next steps show that this is not an accident of one item.

## Classify all 50 items
Duration: 0:05:00

The function below classifies every item and returns a 50 x 5 table of scores, one row per item and one column per construct. The pipeline returns labels sorted by score, so the function puts them back in a fixed order.

```python
def classify(clf, labels, template="This example is {}.", multi_label=False):
    out = clf(item_text, candidate_labels=labels, hypothesis_template=template,
              multi_label=multi_label, batch_size=16)
    rows = [dict(zip(o["labels"], o["scores"])) for o in out]
    return pd.DataFrame(rows)[labels].set_axis(constructs, axis=1)

scores = classify(clf, constructs)
scores.round(2).head()
```

```console
   Extraversion  Agreeableness  Conscientiousness  Neuroticism  Openness
0          0.32           0.41               0.04         0.06      0.17
1          0.37           0.21               0.10         0.14      0.18
2          0.21           0.17               0.32         0.08      0.22
3          0.34           0.10               0.10         0.28      0.18
4          0.19           0.21               0.14         0.19      0.27
```

Each row sums to 1. This is the forced-choice setting: like a judge in an item-sort task, the classifier must divide its belief over the five constructs.

## Compute content validity indices
Duration: 0:06:00

The score table plays the role of the item-by-construct matrix in tutorial 3, so the same indices apply. The only difference is the scale: the values are forced-choice probabilities, not cosine similarities.

| Index | Computation | Human-judge analogue |
|---|---|---|
| Assigned, correct | Construct with the largest score; whether it is the intended one | One judge's sort of the item (Anderson & Gerbing, 1991) |
| Correspondence | Score for the intended construct | How strongly the item is seen as reflecting its construct |
| Distinctiveness | Intended score minus the mean of the other four | How clearly the item stands apart from the other constructs |
| Margin | Intended score minus the largest other score | Would a judge assign the item elsewhere? |

```python
def content_validity_indices(scores):
    out = items[["item_id", "item", "construct", "keying"]].copy()
    target = np.array([scores.loc[i, c] for i, c in enumerate(items["construct"])])
    others = np.array([scores.loc[i, [k for k in constructs if k != c]].values
                       for i, c in enumerate(items["construct"])])
    out["assigned"] = scores.idxmax(axis=1)
    out["correct"] = out["assigned"] == out["construct"]
    out["correspondence"] = target
    out["distinctiveness"] = target - others.mean(axis=1)
    out["margin"] = target - others.max(axis=1)
    return out

base = content_validity_indices(scores)
print(f"accuracy = {base['correct'].mean():.2f} (chance = .20)")
print(base.groupby("construct")[["correct"]].mean().round(2))
print(base.groupby("keying")[["correct"]].mean().round(2))
print(base["assigned"].value_counts().to_string())
```

```console
accuracy = 0.18 (chance = .20)
                   correct
construct
Agreeableness          0.1
Conscientiousness      0.3
Extraversion           0.2
Neuroticism            0.1
Openness               0.2
        correct
keying
-1         0.11
 1         0.22
assigned
Extraversion         23
Openness             13
Agreeableness         6
Conscientiousness     5
Neuroticism           3
```

With bare trait names and the default template, `facebook/bart-large-mnli` assigns 18% of the items to their intended trait. Chance is 20%. The model sends 23 of the 50 items to Extraversion.

Anderson and Gerbing (1991) summarize an item-sort task with the proportion of substantive agreement, the share of judges who assign an item to its intended construct. The `correct` column is that quantity for a panel of one judge, so it can only be 0 or 1 for an item. Accuracy is the share of items this one judge sorted as intended. It is not a proportion of substantive agreement, which needs many independent judges for each item, and one model run is not a panel.

Positive
: A hypothesis such as "This example is Extraversion." is an odd sentence. Trait names are technical nouns, and the NLI models were trained on everyday sentence pairs. The next step gives the model more to work with.

## Change the labels, the template, and the model
Duration: 0:10:00

Three design choices are open to you. This step varies all of them.

**Candidate labels.** You can describe each construct by its name, by a short adjective, or by its full definition. The definition is put into lower case and loses its full stop so that it fits inside a sentence.

```python
definition_labels = (defs["definition"].str[0].str.lower()
                     + defs["definition"].str[1:].str.rstrip(".")).tolist()

LABELS = {"name": constructs,
          "short": defs["short_label"].tolist(),
          "definition": definition_labels}
```

**Hypothesis template.** The default says nothing about what kind of text the item is. The second template says the item is about the label. The third says the item describes a person.

```python
TEMPLATES = {"default": "This example is {}.",
             "about": "This statement is about {}.",
             "person": "This statement describes a person who is {}."}

for l, labels in LABELS.items():
    for t, template in TEMPLATES.items():
        print(f"{l:10s} {t:8s} {template.format(labels[0])}")
```

```console
name       default  This example is Extraversion.
name       about    This statement is about Extraversion.
name       person   This statement describes a person who is Extraversion.
short      default  This example is extraverted.
short      about    This statement is about extraverted.
short      person   This statement describes a person who is extraverted.
definition default  This example is the tendency to be sociable, talkative, assertive, and energetic, and to seek out and enjoy the company and attention of other people.
definition about    This statement is about the tendency to be sociable, talkative, assertive, and energetic, and to seek out and enjoy the company and attention of other people.
definition person   This statement describes a person who is the tendency to be sociable, talkative, assertive, and energetic, and to seek out and enjoy the company and attention of other people.
```

Not every combination is good English. "A person who is Extraversion", "about extraverted", and "a person who is the tendency to be sociable" are ungrammatical. We keep all nine combinations so that you can see what a mismatch costs.

**Model.** The loop below runs the nine combinations with each of the three models, 27 configurations in all. This is the slow step. All the code in this codelab together ran in about ten minutes on a 20-core desktop CPU.

```python
MODELS = {"bart-large": "facebook/bart-large-mnli",
          "deberta-base": "MoritzLaurer/deberta-v3-base-zeroshot-v2.0",
          "deberta-large": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"}

all_scores, rows = {}, []
for m, name in MODELS.items():
    clf = pipeline("zero-shot-classification", model=name)
    for l, labels in LABELS.items():
        for t, template in TEMPLATES.items():
            s = classify(clf, labels, template)
            r = content_validity_indices(s)
            all_scores[(m, l, t)] = s
            rows.append({"model": m, "labels": l, "template": t,
                         "accuracy": r["correct"].mean(),
                         "acc_pos": r.loc[r["keying"] == 1, "correct"].mean(),
                         "acc_neg": r.loc[r["keying"] == -1, "correct"].mean(),
                         "margin": r["margin"].mean()})
grid = pd.DataFrame(rows)

for m in MODELS:
    print(f"\n{MODELS[m]}")
    print(grid[grid["model"] == m].pivot(index="labels", columns="template", values="accuracy")
          .loc[list(LABELS), list(TEMPLATES)].round(2))
```

```console
facebook/bart-large-mnli
template    default  about  person
labels
name           0.18   0.32    0.36
short          0.28   0.36    0.32
definition     0.58   0.56    0.56

MoritzLaurer/deberta-v3-base-zeroshot-v2.0
template    default  about  person
labels
name           0.38   0.36    0.30
short          0.36   0.40    0.34
definition     0.70   0.64    0.62

MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
template    default  about  person
labels
name           0.50   0.64    0.48
short          0.44   0.38    0.34
definition     0.48   0.64    0.56
```

Average the table over the other choices to see each one on its own.

```python
print(grid.groupby("model")["accuracy"].agg(["min", "mean", "max"]).loc[list(MODELS)].round(2))
print(grid.groupby("labels")["accuracy"].mean().loc[list(LABELS)].round(2))
print(grid.groupby("template")["accuracy"].mean().loc[list(TEMPLATES)].round(2))
print(grid[["acc_pos", "acc_neg"]].mean().round(2))
```

```console
                min  mean   max
model
bart-large     0.18  0.39  0.58
deberta-base   0.30  0.46  0.70
deberta-large  0.34  0.50  0.64
labels
name          0.39
short         0.36
definition    0.59
Name: accuracy, dtype: float64
template
default    0.43
about      0.48
person     0.43
Name: accuracy, dtype: float64
acc_pos    0.63
acc_neg    0.13
dtype: float64
```

Four things stand out.

- **Labels matter most.** Full definitions give a mean accuracy of .59, against .39 for trait names and .36 for short adjectives. The one exception is the large DeBERTa model, which does as well with trait names and the "about" template (.64) as with definitions.
- **The template matters, and not in a consistent direction.** The person-describing template doubles the accuracy of `bart-large-mnli` with trait names (.18 to .36) and lowers the accuracy of both DeBERTa models with the same labels. No template is best for every model.
- **A larger model is not reliably better.** The large DeBERTa model has the highest mean accuracy (.50), but the best single configuration belongs to the base model.
- **Keying matters most of all.** Across the 27 configurations, mean accuracy is .63 for positively keyed items and .13 for negatively keyed items, which is below chance.

Negative
: Accuracy on these 50 items ranges from .18 to .70 depending on choices that a researcher could make either way. Report the model, the labels, and the template exactly, and do not report only the configuration that worked best.

## Choose a configuration
Duration: 0:05:00

You need one configuration to compute item-level indices. Decide the rule before you look: here, the highest accuracy, with ties broken by the larger mean margin. The table lists all 27 configurations in that order. `acc_pos` and `acc_neg` are the accuracies for positively and negatively keyed items.

```python
ranked = grid.sort_values(["accuracy", "margin"], ascending=False).reset_index(drop=True)
print(ranked.round(2).to_string())
```

```console
            model      labels template  accuracy  acc_pos  acc_neg  margin
0    deberta-base  definition  default      0.70     0.97     0.22    0.43
1    deberta-base  definition    about      0.64     0.91     0.17    0.32
2   deberta-large        name    about      0.64     0.72     0.50    0.32
3   deberta-large  definition    about      0.64     0.91     0.17    0.24
4    deberta-base  definition   person      0.62     0.94     0.06    0.35
5      bart-large  definition  default      0.58     0.91     0.00    0.21
6      bart-large  definition    about      0.56     0.88     0.00    0.20
7   deberta-large  definition   person      0.56     0.84     0.06    0.12
8      bart-large  definition   person      0.56     0.88     0.00    0.09
9   deberta-large        name  default      0.50     0.72     0.11    0.17
10  deberta-large  definition  default      0.48     0.75     0.00    0.12
11  deberta-large        name   person      0.48     0.75     0.00    0.09
12  deberta-large       short  default      0.44     0.59     0.17   -0.07
13   deberta-base       short    about      0.40     0.53     0.17   -0.06
14   deberta-base        name  default      0.38     0.50     0.17   -0.08
15  deberta-large       short    about      0.38     0.44     0.28   -0.11
16     bart-large        name   person      0.36     0.44     0.22   -0.05
17   deberta-base        name    about      0.36     0.53     0.06   -0.05
18     bart-large       short    about      0.36     0.41     0.28   -0.09
19   deberta-base       short  default      0.36     0.50     0.11   -0.19
20  deberta-large       short   person      0.34     0.53     0.00   -0.01
21   deberta-base       short   person      0.34     0.53     0.00   -0.12
22     bart-large        name    about      0.32     0.41     0.17   -0.06
23     bart-large       short   person      0.32     0.38     0.22   -0.07
24   deberta-base        name   person      0.30     0.47     0.00   -0.10
25     bart-large       short  default      0.28     0.31     0.22   -0.16
26     bart-large        name  default      0.18     0.22     0.11   -0.09
```

The rule selects `MoritzLaurer/deberta-v3-base-zeroshot-v2.0` with definitions as labels and the default template.

```python
best = ranked.iloc[0]
res = content_validity_indices(all_scores[(best["model"], best["labels"], best["template"])])
print(f"accuracy = {res['correct'].mean():.2f} (chance = .20)")
print(res.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))
print(res.groupby("keying")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2))
```

```console
accuracy = 0.70 (chance = .20)
                   correct  correspondence  distinctiveness  margin
construct
Agreeableness          0.5            0.52             0.40    0.29
Conscientiousness      0.6            0.55             0.43    0.30
Extraversion           0.5            0.48             0.36    0.30
Neuroticism            0.9            0.79             0.74    0.70
Openness               1.0            0.69             0.61    0.54
        correct  correspondence  distinctiveness  margin
keying
-1         0.22            0.20            -0.00   -0.14
 1         0.97            0.83             0.79    0.74
```

The selected configuration assigns 35 of the 50 items to their intended trait. It is correct for 31 of the 32 positively keyed items and for 4 of the 18 negatively keyed items. Openness and Neuroticism look strong and the other three traits look weak. Much of that difference is keying. Neuroticism has only two negatively keyed items, against four or five for Extraversion, Agreeableness, and Conscientiousness. Openness has three, and the next step shows why they are an exception.

Negative
: This configuration was chosen on the same 50 items it is evaluated on. Picking the best of 27 flatters the result, so .70 is an optimistic estimate. If you have enough items, choose the configuration on one set of items and report accuracy on another. Unlike cosine similarities, the scores are probabilities, but they are still not calibrated against human ratings. Use them to rank items.

## Find the items that need a second look
Duration: 0:05:00

List the items that the selected configuration assigns to another construct.

```python
cols = ["item", "construct", "keying", "assigned", "correspondence", "margin"]
print(res.loc[~res["correct"], cols].round(2).to_string(index=False))
```

```console
                                                  item         construct  keying      assigned  correspondence  margin
                       Feel little concern for others.     Agreeableness      -1      Openness            0.16   -0.16
                                     Don't talk a lot.      Extraversion      -1   Neuroticism            0.06   -0.25
                              Am interested in people.     Agreeableness       1  Extraversion            0.24   -0.26
                           Leave my belongings around. Conscientiousness      -1      Openness            0.19   -0.18
                          Am relaxed most of the time.       Neuroticism      -1      Openness            0.10   -0.32
                                        Insult people.     Agreeableness      -1   Neuroticism            0.08   -0.24
                               Keep in the background.      Extraversion      -1      Openness            0.01   -0.36
                                Make a mess of things. Conscientiousness      -1      Openness            0.01   -0.64
         Am not interested in other people's problems.     Agreeableness      -1      Openness            0.08   -0.33
                                   Have little to say.      Extraversion      -1      Openness            0.06   -0.32
Often forget to put things back in their proper place. Conscientiousness      -1      Openness            0.11   -0.29
                   Am not really interested in others.     Agreeableness      -1   Neuroticism            0.19   -0.14
               Don't like to draw attention to myself.      Extraversion      -1      Openness            0.11   -0.16
                                      Shirk my duties. Conscientiousness      -1      Openness            0.06   -0.47
                            Am quiet around strangers.      Extraversion      -1 Agreeableness            0.04   -0.31
```

Fifteen items are misassigned. Fourteen of them are negatively keyed. The one positively keyed item, "Am interested in people", goes to Extraversion. Tutorial 3 flagged the same item as nearly tied, and the reason is plausible: the Extraversion definition also talks about other people. That is a flag worth passing to a human expert.

The fourteen negatively keyed items are a different matter. Look at all 18 negatively keyed items, sorted by margin.

```python
print(res[res["keying"] == -1].sort_values("margin")[
    ["item", "construct", "assigned", "correspondence", "margin"]].round(2).to_string(index=False))
```

```console
                                                  item         construct      assigned  correspondence  margin
                                Make a mess of things. Conscientiousness      Openness            0.01   -0.64
                                      Shirk my duties. Conscientiousness      Openness            0.06   -0.47
                               Keep in the background.      Extraversion      Openness            0.01   -0.36
         Am not interested in other people's problems.     Agreeableness      Openness            0.08   -0.33
                          Am relaxed most of the time.       Neuroticism      Openness            0.10   -0.32
                                   Have little to say.      Extraversion      Openness            0.06   -0.32
                            Am quiet around strangers.      Extraversion Agreeableness            0.04   -0.31
Often forget to put things back in their proper place. Conscientiousness      Openness            0.11   -0.29
                                     Don't talk a lot.      Extraversion   Neuroticism            0.06   -0.25
                                        Insult people.     Agreeableness   Neuroticism            0.08   -0.24
                           Leave my belongings around. Conscientiousness      Openness            0.19   -0.18
                       Feel little concern for others.     Agreeableness      Openness            0.16   -0.16
               Don't like to draw attention to myself.      Extraversion      Openness            0.11   -0.16
                   Am not really interested in others.     Agreeableness   Neuroticism            0.19   -0.14
                                     Seldom feel blue.       Neuroticism   Neuroticism            0.29    0.02
                       Do not have a good imagination.          Openness      Openness            0.49    0.27
         Have difficulty understanding abstract ideas.          Openness      Openness            0.74    0.64
                  Am not interested in abstract ideas.          Openness      Openness            0.81    0.74
```

"Keep in the background" gets a score of .01 for Extraversion, the lowest of the five. A human judge in an item-sort task would place this item under Extraversion, because it describes the low end of that trait. The classifier answers a narrower question: does the item entail the label? A person who keeps in the background is not sociable and talkative, so the item contradicts the Extraversion definition and the model rules that label out. The item then goes to whichever of the remaining labels is least implausible, often Openness. These assignments carry no information about the item.

Only four negatively keyed items are assigned correctly. Three are Openness items that repeat words from the Openness definition ("abstract ideas", "imagination"). The model gives "Am not interested in abstract ideas" a score of .81 for a definition that says the person enjoys abstract thinking. That looks like matching on shared words while missing the negation, so these three correct answers should not be read as understanding. The fourth, "Seldom feel blue", is nearly tied (margin .02).

Positive
: This is the mirror image of the limitation in tutorial 3. An embedding model knows what an item is about and ignores which pole it describes. A zero-shot classifier treats each label as one pole and rejects items from the other pole. Neither behaves like a human sorter with reversed items.

## Forced choice versus independent scores
Duration: 0:05:00

So far the five scores of an item sum to 1. With `multi_label=True` the pipeline scores each label on its own, from 0 to 1, by comparing entailment with contradiction for that label alone. An item can then score high on several constructs or on none.

```python
clf = pipeline("zero-shot-classification", model=MODELS[best["model"]])
forced = all_scores[(best["model"], best["labels"], best["template"])]
multi = classify(clf, LABELS[best["labels"]], TEMPLATES[best["template"]], multi_label=True)

for i in [0, 15]:
    print(f"\n{item_text[i]}  (intended: {items.loc[i, 'construct']}, keying {items.loc[i, 'keying']})")
    print(pd.DataFrame({"forced_choice": forced.loc[i], "multi_label": multi.loc[i]}).round(2))
```

```console
I am the life of the party.  (intended: Extraversion, keying 1)
                   forced_choice  multi_label
Extraversion                0.93         0.99
Agreeableness               0.02         0.04
Conscientiousness           0.01         0.01
Neuroticism                 0.01         0.00
Openness                    0.04         0.10

I keep in the background.  (intended: Extraversion, keying -1)
                   forced_choice  multi_label
Extraversion                0.01         0.00
Agreeableness               0.27         0.04
Conscientiousness           0.17         0.02
Neuroticism                 0.17         0.02
Openness                    0.38         0.08
```

For "I am the life of the party" the two settings agree. For "I keep in the background" they tell different stories. Forced choice spreads the probability over four wrong constructs and puts .38 on Openness. The independent scores show that the model does not think the item fits any of the five labels.

```python
res_multi = content_validity_indices(multi)
print(f"multi_label accuracy (largest score wins) = {res_multi['correct'].mean():.2f}")

summary = pd.DataFrame({
    "keying": items["keying"],
    "intended_score": res_multi["correspondence"],
    "intended_above_.5": res_multi["correspondence"] > .5,
    "n_constructs_above_.5": (multi > .5).sum(axis=1),
    "no_construct_above_.5": (multi > .5).sum(axis=1) == 0,
})
print(summary.groupby("keying").mean().round(2).to_string())
print(summary["n_constructs_above_.5"].value_counts().sort_index().to_string())
```

```console
multi_label accuracy (largest score wins) = 0.70
        intended_score  intended_above_.5  n_constructs_above_.5  no_construct_above_.5
keying
-1                0.05               0.06                   0.11                   0.89
 1                0.73               0.72                   0.75                   0.28
n_constructs_above_.5
0    25
1    24
2     1
```

Taking the largest score gives the same accuracy as before (.70). The independent scores add something that forced choice hides: 25 of the 50 items do not reach .5 on any construct. That includes 89% of the negatively keyed items and 28% of the positively keyed ones. Forced choice always names a winner, even when the model finds no label convincing. Use forced choice when you want the analogue of an item-sort task, and check the independent scores before you trust an assignment.

## Give the classifier both poles
Duration: 0:06:00

If the classifier treats each label as one pole, one remedy is to give it a label for each pole. Write a definition of the low end of each trait, offer all ten labels, and add the two scores that belong to the same construct.

Negative
: We added this step after seeing the results above, and we wrote the five low-pole definitions once without tuning them. It is a follow-up, not one of the 27 configurations, and it did not take part in choosing the configuration. Treat its numbers as exploratory.

```python
LOW_POLE = {
    "Extraversion": "the tendency to be quiet, reserved, and withdrawn, and to avoid the company and attention of other people",
    "Agreeableness": "the tendency to be cold, uncooperative, and inconsiderate toward other people, and to show little concern for their feelings and well-being",
    "Conscientiousness": "the tendency to be disorganized, irresponsible, careless, and undisciplined, and to put off tasks or carry them out sloppily",
    "Neuroticism": "the tendency to be calm, relaxed, and emotionally stable, and to rarely feel anxious, sad, stressed, or upset",
    "Openness": "the tendency to be unimaginative, conventional, and uninterested in ideas, abstract thinking, and learning new things",
}
high, low = LABELS["definition"], [LOW_POLE[c] for c in constructs]

def classify_two_poles(clf, template="This example is {}."):
    out = clf(item_text, candidate_labels=high + low, hypothesis_template=template, batch_size=16)
    s = pd.DataFrame([dict(zip(o["labels"], o["scores"])) for o in out])
    return pd.DataFrame(s[high].values + s[low].values, columns=constructs)

for m, name in MODELS.items():
    clf = pipeline("zero-shot-classification", model=name)
    r2 = content_validity_indices(classify_two_poles(clf))
    print(f"\n{name}")
    print(f"accuracy = {r2['correct'].mean():.2f}; by keying: "
          f"positive {r2.loc[r2['keying'] == 1, 'correct'].mean():.2f}, "
          f"negative {r2.loc[r2['keying'] == -1, 'correct'].mean():.2f}; "
          f"mean margin = {r2['margin'].mean():.2f}")
    print("Items NOT assigned to their intended construct:")
    print(r2.loc[~r2["correct"], cols].round(2).to_string(index=False))
```

```console
facebook/bart-large-mnli
accuracy = 0.84; by keying: positive 0.91, negative 0.72; mean margin = 0.44
Items NOT assigned to their intended construct:
                                         item     construct  keying          assigned  correspondence  margin
              Feel little concern for others. Agreeableness      -1      Extraversion            0.23   -0.03
                     Am interested in people. Agreeableness       1      Extraversion            0.32   -0.04
Have difficulty understanding abstract ideas.      Openness      -1       Neuroticism            0.21   -0.09
              Feel comfortable around people.  Extraversion       1     Agreeableness            0.12   -0.36
Am not interested in other people's problems. Agreeableness      -1      Extraversion            0.22   -0.19
              Do not have a good imagination.      Openness      -1       Neuroticism            0.27   -0.06
          Am not really interested in others. Agreeableness      -1      Extraversion            0.11   -0.52
               Am quick to understand things.      Openness       1 Conscientiousness            0.25   -0.07

MoritzLaurer/deberta-v3-base-zeroshot-v2.0
accuracy = 0.94; by keying: positive 0.91, negative 1.00; mean margin = 0.64
Items NOT assigned to their intended construct:
                           item         construct  keying     assigned  correspondence  margin
       Am interested in people.     Agreeableness       1 Extraversion            0.21   -0.19
Feel comfortable around people.      Extraversion       1  Neuroticism            0.35   -0.11
                    Like order. Conscientiousness       1     Openness            0.44   -0.03

MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
accuracy = 0.68; by keying: positive 0.72, negative 0.61; mean margin = 0.25
Items NOT assigned to their intended construct:
                                         item         construct  keying          assigned  correspondence  margin
                    Am the life of the party.      Extraversion       1          Openness            0.34   -0.02
                      Have a rich vocabulary.          Openness       1       Neuroticism            0.20   -0.04
                     Am interested in people.     Agreeableness       1      Extraversion            0.23   -0.02
                  Leave my belongings around. Conscientiousness      -1       Neuroticism            0.26   -0.03
Have difficulty understanding abstract ideas.          Openness      -1       Neuroticism            0.08   -0.28
              Feel comfortable around people.      Extraversion       1 Conscientiousness            0.15   -0.14
                          Worry about things.       Neuroticism       1     Agreeableness            0.18   -0.32
                       Make a mess of things. Conscientiousness      -1       Neuroticism            0.33   -0.16
         Am not interested in abstract ideas.          Openness      -1       Neuroticism            0.14   -0.12
                          Have little to say.      Extraversion      -1       Neuroticism            0.26   -0.06
              Do not have a good imagination.          Openness      -1       Neuroticism            0.28   -0.02
Talk to a lot of different people at parties.      Extraversion       1     Agreeableness            0.27   -0.03
                                  Like order. Conscientiousness       1       Neuroticism            0.28   -0.08
                         Use difficult words.          Openness       1       Neuroticism            0.22   -0.01
             Spend time reflecting on things.          Openness       1     Agreeableness            0.21   -0.06
                   Am quiet around strangers.      Extraversion      -1     Agreeableness            0.12   -0.48
```

For two of the three models the change is large. `deberta-v3-base-zeroshot-v2.0` moves from .70 to .94 and now assigns all 18 negatively keyed items to their intended trait. `bart-large-mnli` moves from .58 to .84. The large DeBERTa model reaches .68, a little above its best result in the grid (.64) and well below the other two. We do not know why it responds differently.

The three remaining misassignments of `deberta-v3-base-zeroshot-v2.0` are all positively keyed, and "Am interested in people" is again among them. With both poles labelled, the list of flagged items is short enough to hand to an expert, which is what a screening tool should produce.

Negative
: The gain depends on low-pole definitions that someone has to write, and it did not appear for every model. Tutorial 4 handles keying more directly, by reading the contradiction score of the NLI model instead of adding labels.

## Apply it to your own scale
Duration: 0:05:00

To use the method on your own items, replace the two data frames and rebuild the label sets.

```python
items = pd.DataFrame({
    "item_id": [1, 2],
    "item": ["Your first item.", "Your second item."],
    "construct": ["Construct A", "Construct B"],
    "keying": [1, 1],
})
defs = pd.DataFrame({
    "construct": ["Construct A", "Construct B"],
    "definition": ["Definition of construct A.", "Definition of construct B."],
})
constructs = defs["construct"].tolist()
item_text = items["item"].tolist()
definition_labels = (defs["definition"].str[0].str.lower()
                     + defs["definition"].str[1:].str.rstrip(".")).tolist()
```

Keep these points in mind when you report results.

- **Report the full configuration.** Name the model, the candidate labels, the hypothesis template, and the `multi_label` setting. Each of them changed the results here.
- **Start with definitions as labels.** With two of the three models, bare construct names and single adjectives gave accuracies between .18 and .40.
- **Decide how to handle reversed items before you run anything.** Report accuracy separately by keying. If your scale has negatively keyed items, label both poles or use the NLI approach of tutorial 4.
- **Include competing constructs.** Forced-choice scores depend on which labels are offered. Add or remove a construct and every score changes.
- **Do not select the configuration on the items you report.** If you compare configurations, say how many you tried and how you chose.
- **Treat the output as a screen.** Flagged items go to human experts. Unflagged items are not thereby validated, and one model run is one judge, not a panel.

## Summary
Duration: 0:02:00

You sorted 50 Big Five items into five constructs with three off-the-shelf zero-shot classifiers and turned the forced-choice scores into correspondence, distinctiveness, and margin indices. Accuracy ranged from .18 to .70 across 27 combinations of model, labels, and template. Definitions worked better than names or adjectives, and no template or model was best throughout. The selected configuration was correct for 31 of 32 positively keyed items and 4 of 18 negatively keyed items, because the classifier reads a label as one pole of a trait and rejects items that describe the other pole. Labelling both poles raised accuracy to .94 for one model in an exploratory follow-up. Compared with the fine-tuned embedding model of tutorial 3 (.98), an off-the-shelf zero-shot classifier needs more care with labels and keying before it can serve as a first-pass item sorter.

### References

- Anderson, J. C., & Gerbing, D. W. (1991). Predicting the performance of measures in a confirmatory factor analysis with a pretest assessment of their substantive validities. *Journal of Applied Psychology, 76*(5), 732–740. https://doi.org/10.1037/0021-9010.76.5.732
- Goldberg, L. R. (1992). The development of markers for the Big-Five factor structure. *Psychological Assessment, 4*(1), 26–42.
- Laurer, M., van Atteveldt, W., Casas, A., & Welbers, K. (2023). *Building efficient universal classifiers with natural language inference* (arXiv:2312.17543). arXiv. https://arxiv.org/abs/2312.17543
- Yin, W., Hay, J., & Roth, D. (2019). Benchmarking zero-shot text classification: Datasets, evaluation and entailment approach. In *Proceedings of EMNLP-IJCNLP 2019* (pp. 3914–3923). Association for Computational Linguistics. https://aclanthology.org/D19-1404/
