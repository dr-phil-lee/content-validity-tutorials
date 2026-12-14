author: The authors
summary: Assess the content validity of Big Five personality items with a BERT-type classifier fine-tuned on personality items.
id: cv-02-fine-tuned-bert
categories: content-validity, nlp, classification
environments: Web
status: Draft
feedback link: https://github.com/

# Content Validity with a Fine-Tuned BERT Classifier

## Overview
Duration: 0:03:00

Content validity asks whether each item reflects the construct it is meant to measure, and only that construct. In an item-sort task, judges read each item and assign it to one construct from a list (Anderson & Gerbing, 1991). A fine-tuned classifier does the same job: it reads an item and returns a probability for each construct.

"Fine-tuned" means that a pretrained encoder such as BERT or RoBERTa has been trained further on labelled examples, here items labelled with the construct they were written to measure (Fyffe, Lee, & Kaplan, 2024). The model learns the taxonomy from the labels, so it needs no construct definitions at prediction time.

You will use two kinds of model:

- Two public classifiers described as "personality" models, which were trained to predict a writer's Big Five scores from text.
- `Pl2f/ipip-big-five-item-classifier`, a `roberta-base` model that we fine-tuned for this codelab on 518 public-domain personality items labelled with their Big Five domain.

### What you will learn

- Why a model fine-tuned "on personality" is not automatically an item classifier.
- How to turn class probabilities into three item-level indices: correspondence, distinctiveness, and margin.
- How a classifier inherits the taxonomy of its training labels, and what that means for the items it flags.
- Why classifier probabilities are overconfident, and why a classifier cannot say "none of these".
- How the classifier was trained, so that you can train one for your own constructs.

### What you need

- A Google account to run the notebook in Colab, or Python 3.10+ on your own computer.
- No API key. Prediction runs on a laptop CPU in about a minute. The optional training step takes about ten minutes on a CPU and under a minute on a Colab GPU.

## Set up
Duration: 0:02:00

Install the packages the codelab uses.

```bash
pip install -U transformers torch pandas scikit-learn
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

The emotional-stability items of the original markers are labelled Neuroticism here, with the keying reversed, so that "Get stressed out easily" is a positively keyed Neuroticism item.

A classifier does not read construct definitions. This codelab uses the definitions file only for the list of construct names, so that the columns are in the same order as in the other codelabs.

## Write a classification function
Duration: 0:04:00

The function below loads a classifier, runs it on a list of texts, and returns a table with one row per text and one column per construct. The softmax turns the model's raw scores into probabilities that sum to 1 across the five constructs.

```python
def classify(model_name, texts, labels=None):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    if labels is None:
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    with torch.no_grad():
        enc = tok(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt")
        logits = model(**enc).logits
    return pd.DataFrame(torch.softmax(logits, dim=-1).numpy(), columns=labels)[constructs]
```

The `labels` argument is for models whose configuration does not name their outputs. For those you must take the order from the model card.

The same function computes the indices used in all five codelabs.

```python
def content_validity_indices(score):
    out = items[["item_id", "item", "construct", "keying"]].copy()
    target = np.array([score.loc[i, c] for i, c in enumerate(items["construct"])])
    others = np.array([score.loc[i, [k for k in constructs if k != c]].values
                       for i, c in enumerate(items["construct"])])
    out["assigned"] = score.idxmax(axis=1)
    out["correct"] = out["assigned"] == out["construct"]
    out["correspondence"] = target
    out["distinctiveness"] = target - others.mean(axis=1)
    out["margin"] = target - others.max(axis=1)
    return out
```

| Index | Computation | Human-judge analogue |
|---|---|---|
| Correspondence | Probability of the intended construct | Definitional correspondence (Hinkin & Tracey, 1999; *htc* in Colquitt et al., 2019) |
| Distinctiveness | Intended probability minus the mean of the other four | Definitional distinctiveness (*htd* in Colquitt et al., 2019) |
| Margin | Intended probability minus the largest other probability | The item-sort question: would a judge assign the item elsewhere? (Anderson & Gerbing, 1991) |

## Try public "personality" classifiers
Duration: 0:06:00

A search of the Hugging Face Hub for Big Five models returns many BERT-type classifiers with "personality" in the name. It is tempting to use one as it is. Try two of them.

```python
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()

OCEAN = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]
public = {
    "Minej/bert-base-personality":
        ["Extraversion", "Neuroticism", "Agreeableness", "Conscientiousness", "Openness"],
    "ppp57420/ocean-personality-distilbert": OCEAN,
}

for name, labels in public.items():
    r = content_validity_indices(classify(name, item_text, labels))
    print(f"{name}: accuracy = {r['correct'].mean():.2f}")
    print("   assigned:", r["assigned"].value_counts().to_dict())
```

```console
Minej/bert-base-personality: accuracy = 0.20
   assigned: {'Neuroticism': 50}
ppp57420/ocean-personality-distilbert: accuracy = 0.30
   assigned: {'Openness': 23, 'Neuroticism': 13, 'Agreeableness': 7, 'Extraversion': 4, 'Conscientiousness': 3}
```

With five constructs, chance is .20. The first model puts all 50 items in one category. The second spreads them out and is right for 15 of 50.

We tested nine public models this way, with and without the added "I". None did meaningfully better than chance.

| Model | Accuracy on the 50 items |
|---|---|
| `Minej/bert-base-personality` | .20 |
| `vladinc/bigfive-regression-model` | .20 |
| `ppp57420/ocean-personality-distilbert` | .30–.32 |
| `KevSun/Personality_LM` | .18–.28 |
| `Nasserelsaman/roberta-finetuned-personality` | .20 |
| `eo-belyakin/deberta-v3-large-ocean-clf` | .20 |
| `rong4ivy/personality_LM` | .20 |
| `MohsenFazaeli/Bert-Personality` | .20 |
| `Babak-Behkamkia/bert_personality2467` | .18–.22 |

These models are not broken. They were trained for a different task: reading an essay or a set of social media posts and estimating how extraverted, agreeable, and so on the *writer* is. Their five outputs are five trait scores for one person, and the largest score says which trait the writer is highest on. Asking which trait an *item describes* is a different question, and the models were never trained to answer it.

Negative
: Before you use a fine-tuned model, read what its training examples and labels were. "Fine-tuned on personality data" can mean author profiling, item classification, or item-pair similarity, and only the second is an item-sort task.

## Classify the items with an item classifier
Duration: 0:05:00

`Pl2f/ipip-big-five-item-classifier` was trained on the right task: each training example is one questionnaire item, and its label is the Big Five domain the item was written to measure. The training step later in this codelab shows how it was built.

The classifier was trained on IPIP stems without a grammatical subject, so give it the items as they are.

```python
MODEL = "Pl2f/ipip-big-five-item-classifier"
prob = classify(MODEL, items["item"])
prob.round(2).head()
```

```console
   Extraversion  Agreeableness  Conscientiousness  Neuroticism  Openness
0          0.99           0.00                0.0         0.01      0.00
1          0.00           0.99                0.0         0.00      0.00
2          0.00           0.00                1.0         0.00      0.00
3          0.00           0.00                0.0         0.99      0.00
4          0.00           0.00                0.0         0.00      0.99
```

Each row is an item and each column a construct. This table is the computational counterpart of an item-sort table, in which each cell holds the share of judges who assigned the item to that construct.

```python
res = content_validity_indices(prob)
print(f"accuracy = {res['correct'].mean():.2f} (chance = .20)")
res.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2)
```

```console
accuracy = 0.92 (chance = .20)
                   correct  correspondence  distinctiveness  margin
construct
Agreeableness          0.9            0.86             0.83    0.73
Conscientiousness      1.0            0.99             0.99    0.99
Extraversion           0.8            0.74             0.68    0.50
Neuroticism            1.0            0.99             0.99    0.99
Openness               0.9            0.89             0.86    0.79
```

The classifier assigns 46 of the 50 items to their intended trait. None of the 50 items was in its training data.

Negative
: The benchmark here is the scale key, that is, the trait each item was written for. Agreement with the key shows that the classifier recovers the intended trait. It does not show that the classifier reproduces the ratings of subject matter experts, which this codelab does not have.

## Find the items that need a second look
Duration: 0:06:00

Sort by margin and read the items at the bottom.

```python
res.nsmallest(5, "margin")[["item", "construct", "assigned", "margin"]].round(2)
```

```console
                                      item      construct           assigned  margin
 Don't mind being the center of attention.   Extraversion      Agreeableness   -0.97
                  Am interested in people.  Agreeableness           Openness   -0.96
   Don't like to draw attention to myself.   Extraversion      Agreeableness   -0.89
           Do not have a good imagination.       Openness  Conscientiousness   -0.88
                 Make people feel at ease.  Agreeableness      Agreeableness    0.36
```

Four items are placed elsewhere. Two of them are about attention, and the classifier calls both Agreeableness. The training data explain why.

```python
pool = pd.read_csv(BASE + "ipip_big_five_training_pool.csv")
pool[pool["item"].str.contains("attention")][["item", "construct", "facet"]]
```

```console
                                   item          construct             facet
 Dislike being the center of attention.      Agreeableness  Modesty/Humility
                      Demand attention.        Neuroticism   Impulse-Control
                   Don't pay attention.  Conscientiousness      Organization
           Let my attention wander off.  Conscientiousness       Rationality
             Like to attract attention.       Extraversion     Talkativeness
     Pay no attention to my appearance.  Conscientiousness       Dutifulness
```

In the training data, "Dislike being the center of attention" belongs to a modesty facet and is labelled Agreeableness. The classifier learned that avoiding attention signals modesty. The 50-item markers key the same content to Extraversion. Neither is wrong: the two instruments draw the line between the traits in different places.

This is the main thing to understand about a fine-tuned classifier. It reproduces the taxonomy of its training labels. When it disagrees with your key, the disagreement can mean that your item is ambiguous, or that your construct is defined differently from the constructs in the training data. A human expert has to tell these apart.

"Am interested in people" is flagged by most of the methods in this series of codelabs. Other methods place it in or near Extraversion; this classifier places it in Openness, most likely because "interested in" appears in several Openness training items.

## See why the probabilities are not ratings
Duration: 0:05:00

Look at how the 250 probabilities are distributed.

```python
extreme = ((prob.values < .05) | (prob.values > .95)).mean()
print(f"share below .05 or above .95: {extreme:.2f}")

top = prob.max(axis=1)
print(top.groupby(res["correct"]).mean().round(2))
```

```console
share below .05 or above .95: 0.95
correct
False    0.96
True     0.97
```

Almost every probability is close to 0 or 1, and the classifier is as confident about the four items it gets wrong (.96) as about the 46 it gets right (.97). A probability of .97 therefore does not mean "97% of judges would agree".

This overconfidence is typical of a classifier trained to its limit on a small data set. Two consequences follow.

- The correspondence and distinctiveness values are nearly binary. They carry little more information than the assignment itself, so do not interpret small differences among them.
- A cut-off on the probability (for example, "retain items above .90") does not separate good items from doubtful ones.

Negative
: Do not compare these values with the *htc* and *htd* benchmarks that Colquitt et al. (2019) give for human ratings. The classifier's probabilities and human ratings are on different scales.

## Check what the classifier cannot see
Duration: 0:06:00

### Keying direction

```python
res.groupby("keying")[["correct", "correspondence"]].mean().round(2)
```

```console
        correct  correspondence
keying
-1         0.89            0.86
 1         0.94            0.92
```

The classifier handles negatively keyed items nearly as well as positively keyed ones. It was trained on both kinds under the same label, so it learned that "Shirk my duties" is about Conscientiousness. For the same reason, it cannot tell you the direction.

```python
pairs = ["Am the life of the party.", "Keep in the background.",
         "Am always prepared.", "Shirk my duties."]
classify(MODEL, pairs).round(2).assign(item=pairs)
```

```console
 Extraversion  Agreeableness  Conscientiousness  Neuroticism  Openness                       item
         0.99            0.0               0.00         0.01      0.00  Am the life of the party.
         0.73            0.0               0.02         0.01      0.23    Keep in the background.
         0.00            0.0               1.00         0.00      0.00        Am always prepared.
         0.00            0.0               0.99         0.00      0.00           Shirk my duties.
```

Opposite poles of a trait receive the same label. If keying direction matters for your question, use the natural language inference codelab.

### Items from outside the taxonomy

A classifier must choose among the labels it was trained on. Give it three items that have nothing to do with the Big Five.

```python
outside = ["Am satisfied with my pay.", "Trust my supervisor.",
           "Intend to quit my job within a year."]
classify(MODEL, outside).round(2).assign(item=outside)
```

```console
 Extraversion  Agreeableness  Conscientiousness  Neuroticism  Openness                                  item
         0.00           0.01               0.14         0.85      0.00             Am satisfied with my pay.
         0.00           0.05               0.90         0.04      0.00                  Trust my supervisor.
         0.83           0.01               0.04         0.12      0.01  Intend to quit my job within a year.
```

Pay satisfaction is classified as Neuroticism with a probability of .85, and trust in a supervisor as Conscientiousness with .90. The classifier has no way to answer "none of these". An item that measures something outside your construct set is exactly the kind of item content validation should catch, and a closed-set classifier will not catch it.

### Input format

The classifier was trained on stems without a subject. Adding "I", as the other codelabs do, moves it away from its training format.

```python
res_i = content_validity_indices(classify(MODEL, item_text))
print(f"accuracy with 'I' added = {res_i['correct'].mean():.2f}")
```

```console
accuracy with 'I' added = 0.90
```

One more item ("Have little to say") changes category. A fine-tuned model is sensitive to departures from the format of its training data, so give it items in the form it was trained on.

## See how the classifier was trained
Duration: 0:10:00

This step is optional. It shows the training procedure, so that you can train a classifier for your own constructs.

The training pool holds 518 items from six instruments of the International Personality Item Pool, each labelled with its Big Five domain. Items that the instruments assign to different domains were dropped, and the 50 evaluation items were removed.

```python
pool["construct"].value_counts()
```

```console
construct
Agreeableness        116
Conscientiousness    114
Neuroticism           99
Extraversion          97
Openness              92
```

The function below fine-tunes `roberta-base` for ten epochs.

```python
from transformers import get_linear_schedule_with_warmup

LABELS = sorted(constructs)
L2I = {l: i for i, l in enumerate(LABELS)}
EPOCHS, BATCH, MAXLEN = 10, 16, 32

def fit(texts, labels, base="roberta-base", lr=3e-5, seed=2026):
    torch.manual_seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(texts) / BATCH))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    model.train()
    for epoch in range(EPOCHS):
        order = np.random.permutation(len(texts))
        for b in range(0, len(order), BATCH):
            j = order[b:b + BATCH]
            enc = tok([texts[k] for k in j], padding=True, truncation=True,
                      max_length=MAXLEN, return_tensors="pt")
            loss = model(**enc, labels=torch.tensor([labels[k] for k in j])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    return tok, model.eval()

X = pool["item"].tolist()
y = pool["construct"].map(L2I).tolist()
tok, model = fit(X, y)
model.save_pretrained("my-item-classifier"); tok.save_pretrained("my-item-classifier")
```

After training, `classify("my-item-classifier", items["item"])` gives you your own version of the table above. Results will differ slightly from ours across hardware and library versions.

### Estimate accuracy honestly

Choose the base model and the settings by cross-validation on the training items, and look at the evaluation items only once, at the end. We compared two base models with five folds.

| Base model | Fold accuracies | Mean |
|---|---|---|
| `distilroberta-base` | .65, .68, .72, .69, .63 | .68 |
| `roberta-base` | .72, .72, .74, .76, .62 | .71 |

```python
from sklearn.model_selection import StratifiedKFold

accs = []
for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
    tok, model = fit([X[i] for i in train], [y[i] for i in train])
    with torch.no_grad():
        enc = tok([X[i] for i in test], padding=True, truncation=True,
                  max_length=MAXLEN, return_tensors="pt")
        pred = model(**enc).logits.argmax(-1).numpy()
    accs.append(float((pred == np.array(y)[test]).mean()))
print(np.round(accs, 2), round(float(np.mean(accs)), 2))
```

Negative
: This loop trains the model five times. Run it on a GPU, or expect about 30 minutes on a laptop CPU.

Cross-validated accuracy is .71, and accuracy on the 50 markers is .92. The gap is informative. The markers are prototypical items chosen to be clear examples of each trait. The training pool contains many facet-level items that sit between traits, such as "Adapt easily to new situations". Expect accuracy on a new scale to be closer to the lower figure.

## Apply it to your own scale
Duration: 0:05:00

If your constructs are the Big Five, replace the items and keep the classifier.

```python
items = pd.DataFrame({
    "item_id": [1, 2],
    "item": ["Your first item.", "Your second item."],
    "construct": ["Extraversion", "Openness"],
    "keying": [1, 1],
})
res = content_validity_indices(classify(MODEL, items["item"]))
```

If your constructs are different, you need labelled training items for each of them and the training step above. That requirement is the main cost of this approach. Zero-shot classification, embeddings, natural language inference, and LLM judges work from a definition alone.

Keep these points in mind when you report results.

- **Describe the training data.** Report how many items were used per construct, where they came from, and how the labels were assigned. The classifier's taxonomy is the taxonomy of those labels.
- **Report cross-validated accuracy,** and keep the evaluation items out of every training and tuning decision.
- **Do not interpret the probabilities as ratings.** Report assignments and flag disagreements with the key.
- **Remember the closed label set.** The classifier cannot detect that an item belongs to a construct it was not trained on.
- **Treat the output as a screen.** Flagged items go to human experts; unflagged items are not thereby validated.

## Summary
Duration: 0:02:00

You saw that public classifiers trained to infer a writer's personality perform at chance when they are used to sort items, and that a classifier trained on labelled items assigns 92% of the 50 Big Five markers to their intended trait. You also saw its limits: it reproduces the taxonomy of its training labels, its probabilities are nearly binary and equally confident when wrong, it gives the same label to both poles of a trait, and it assigns outside items to one of its five categories.

### References

- Anderson, J. C., & Gerbing, D. W. (1991). Predicting the performance of measures in a confirmatory factor analysis with a pretest assessment of their substantive validities. *Journal of Applied Psychology, 76*(5), 732–740.
- Colquitt, J. A., Sabey, T. B., Rodell, J. B., & Hill, E. T. (2019). Content validation guidelines: Evaluation criteria for definitional correspondence and definitional distinctiveness. *Journal of Applied Psychology, 104*(10), 1243–1265.
- Fyffe, S., Lee, P., & Kaplan, S. (2024). "Transforming" personality scale development: Illustrating the potential of state-of-the-art natural language processing. *Organizational Research Methods, 27*(2), 265–300.
- Goldberg, L. R. (1992). The development of markers for the Big-Five factor structure. *Psychological Assessment, 4*(1), 26–42.
- Goldberg, L. R., Johnson, J. A., Eber, H. W., Hogan, R., Ashton, M. C., Cloninger, C. R., & Gough, H. G. (2006). The International Personality Item Pool and the future of public-domain personality measures. *Journal of Research in Personality, 40*(1), 84–96.
- Hinkin, T. R., & Tracey, J. B. (1999). An analysis of variance approach to content validation. *Organizational Research Methods, 2*(2), 175–186.
- Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692.
