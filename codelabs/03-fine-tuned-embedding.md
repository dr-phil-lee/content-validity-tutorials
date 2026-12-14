author: The authors
summary: Assess the content validity of Big Five personality items with a sentence-embedding model fine-tuned on personality items.
id: cv-03-fine-tuned-embedding
categories: content-validity, nlp, embeddings
environments: Web
status: Draft
feedback link: https://github.com/

# Content Validity with a Fine-Tuned Embedding Model

## Overview
Duration: 0:03:00

Content validity asks whether each item reflects the construct it is meant to measure, and only that construct. Traditionally, subject matter experts read every item next to every construct definition and rate the match. In this codelab you let a sentence-embedding model do a first pass of that reading.

An embedding model turns a sentence into a vector. Sentences with similar meaning get vectors that point in similar directions, so the cosine similarity between an item and a construct definition can stand in for a judge's rating of how well the item corresponds to the definition.

You will use two models:

- `sentence-transformers/all-mpnet-base-v2`, a general-purpose embedding model.
- `dwulff/mpnet-personality`, the same model after fine-tuning on the empirical correlations of about 200,000 pairs of personality items (Wulff & Mata, 2025).

### What you will learn

- How to embed items and construct definitions and compare them.
- How to turn a similarity matrix into three item-level indices: correspondence, distinctiveness, and margin.
- What fine-tuning on personality data adds over a general-purpose model.
- Why embeddings cannot tell a positively keyed item from a negatively keyed one.

### What you need

- A Google account to run the notebook in Colab, or Python 3.10+ on your own computer.
- No GPU and no API key. The example runs on a laptop CPU in about a minute.

## Set up
Duration: 0:02:00

Install the two packages the codelab uses.

```bash
pip install -U sentence-transformers pandas
```

Then import them.

```python
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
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

The definitions file holds one short definition per trait.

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

## Embed and compare
Duration: 0:05:00

The function below embeds the 50 items and the 5 definitions and returns a 50 x 5 table of cosine similarities. With `normalize_embeddings=True` every vector has length 1, so the dot product of two vectors is their cosine similarity.

```python
def similarity_table(model_name):
    model = SentenceTransformer(model_name)
    e_items = model.encode(item_text, normalize_embeddings=True)
    e_defs = model.encode(defs["definition"].tolist(), normalize_embeddings=True)
    return pd.DataFrame(e_items @ e_defs.T, columns=constructs), model

sim, model = similarity_table("dwulff/mpnet-personality")
sim.round(2).head()
```

Each row is an item and each column a construct definition. The first row, "I am the life of the party", should have its largest value in the Extraversion column.

## Compute content validity indices
Duration: 0:07:00

A similarity matrix is the computational counterpart of the item-by-definition rating matrix that human judges fill in. Three indices summarize it for each item.

| Index | Computation | Human-judge analogue |
|---|---|---|
| Correspondence | Similarity to the intended definition | Definitional correspondence (Hinkin & Tracey, 1999; *htc* in Colquitt et al., 2019) |
| Distinctiveness | Intended similarity minus the mean of the other four | Definitional distinctiveness (*htd* in Colquitt et al., 2019) |
| Margin | Intended similarity minus the largest other similarity | The item-sort question: would a judge assign the item elsewhere? (Anderson & Gerbing, 1991) |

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

res = content_validity_indices(sim)
print(f"accuracy = {res['correct'].mean():.2f} (chance = .20)")
res.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin"]].mean().round(2)
```

```console
accuracy = 0.98 (chance = .20)
                   correct  correspondence  distinctiveness  margin
construct
Agreeableness          0.9            0.26             0.19    0.13
Conscientiousness      1.0            0.27             0.21    0.17
Extraversion           1.0            0.38             0.34    0.30
Neuroticism            1.0            0.38             0.35    0.31
Openness               1.0            0.36             0.25    0.21
```

The fine-tuned model assigns 49 of the 50 items to their intended trait. Agreeableness and Conscientiousness items sit closer to competing definitions than Extraversion and Neuroticism items do.

Negative
: Cosine values have no absolute meaning. A correspondence of .26 is not "weak" in the sense of a human rating benchmark; it is only comparable with other values from the same model and the same definitions. Use the indices to rank items, not to pass or fail them.

## Find the items that need a second look
Duration: 0:05:00

The practical use of these indices is to tell you where to spend expert attention. Sort by margin and read the items at the bottom.

```python
res.nsmallest(5, "margin")[["item", "construct", "assigned", "margin"]].round(2)
```

```console
                      item          construct           assigned  margin
            Insult people.      Agreeableness       Extraversion   -0.01
  Am interested in people.      Agreeableness      Agreeableness    0.01
 Make people feel at ease.      Agreeableness      Agreeableness    0.02
    Make a mess of things.  Conscientiousness  Conscientiousness    0.02
          Shirk my duties.  Conscientiousness  Conscientiousness    0.06
```

"Insult people" is the one item the model places elsewhere, and "Am interested in people" is nearly tied. Both are plausible flags: the first describes low Agreeableness through a socially forward behavior, and the second mentions interest in people, which the Extraversion definition also describes. Whether either item is a problem is a judgment for a human expert. The model's job is to shorten the list the expert has to read.

## Compare with the general-purpose model
Duration: 0:05:00

Run the same analysis with the model before fine-tuning.

```python
sim_base, model_base = similarity_table("sentence-transformers/all-mpnet-base-v2")
res_base = content_validity_indices(sim_base)
print(f"accuracy = {res_base['correct'].mean():.2f}")
res_base.groupby("construct")[["correct", "distinctiveness", "margin"]].mean().round(2)
```

```console
accuracy = 0.86
                   correct  distinctiveness  margin
construct
Agreeableness          0.6             0.12    0.05
Conscientiousness      1.0             0.14    0.10
Extraversion           0.9             0.16    0.09
Neuroticism            1.0             0.20    0.13
Openness               0.8             0.15    0.11
```

| Model | Accuracy | Mean distinctiveness, negatively keyed items | Mean distinctiveness, positively keyed items |
|---|---|---|---|
| `all-mpnet-base-v2` | .86 | .12 | .17 |
| `dwulff/mpnet-personality` | .98 | .24 | .28 |

Fine-tuning raises accuracy from .86 to .98 and roughly doubles distinctiveness, so the intended construct stands out more clearly from its competitors.

Negative
: The IPIP markers are among the most widely used personality items and were very likely part of the fine-tuning data. The model card warns that performance is higher on common items because of memorization and lower on specialized content. Expect smaller gains on new items and on constructs outside personality.

## See the direction problem
Duration: 0:05:00

Both models score negatively keyed items almost as well as positively keyed ones. That is useful for assigning items to constructs, and it hides a limitation. Compare pairs of items from the same trait with opposite keying against a pair from two different traits.

```python
pairs = [("I am the life of the party.", "I keep in the background."),
         ("I am always prepared.", "I shirk my duties."),
         ("I get stressed out easily.", "I am relaxed most of the time."),
         ("I am the life of the party.", "I am always prepared.")]

for a, b in pairs:
    ea, eb = model.encode([a, b], normalize_embeddings=True)
    print(f"{float(ea @ eb):5.2f}  {a}  |  {b}")
```

```console
 0.56  I am the life of the party.  |  I keep in the background.
 0.27  I am always prepared.  |  I shirk my duties.
 0.56  I get stressed out easily.  |  I am relaxed most of the time.
 0.02  I am the life of the party.  |  I am always prepared.
```

"I am the life of the party" and "I keep in the background" describe opposite people, and the model rates them as highly similar (.56). This is by design: `dwulff/mpnet-personality` was trained on unsigned correlations, so it encodes what an item is about and ignores which pole it describes.

The consequence for content validation is that an embedding model can tell you that an item belongs to Extraversion and cannot tell you whether it is keyed correctly. If keying direction matters for your question, use the natural language inference codelab, where a contradiction score carries that information.

## Apply it to your own scale
Duration: 0:05:00

To use the method on your own items, replace the two data frames.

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
```

Keep these points in mind when you report results.

- **Name the model and its version.** Results differ across embedding models.
- **Include competing constructs.** Distinctiveness is only informative when the definition set contains the constructs your scale could be confused with.
- **Treat the output as a screen.** Flagged items go to human experts; unflagged items are not thereby validated.
- **Check the model's domain.** `dwulff/mpnet-personality` is fine-tuned on personality items. For other domains, start with a general-purpose model.

## Summary
Duration: 0:02:00

You embedded 50 Big Five items and five construct definitions, turned the similarity matrix into correspondence, distinctiveness, and margin indices, and used the margin to find the items that deserve expert review. The fine-tuned model assigned 98% of the items to their intended trait, against 86% for the general-purpose model, and neither model could distinguish opposite poles of the same trait.

### References

- Anderson, J. C., & Gerbing, D. W. (1991). Predicting the performance of measures in a confirmatory factor analysis with a pretest assessment of their substantive validities. *Journal of Applied Psychology, 76*(5), 732–740.
- Colquitt, J. A., Sabey, T. B., Rodell, J. B., & Hill, E. T. (2019). Content validation guidelines: Evaluation criteria for definitional correspondence and definitional distinctiveness. *Journal of Applied Psychology, 104*(10), 1243–1265.
- Goldberg, L. R. (1992). The development of markers for the Big-Five factor structure. *Psychological Assessment, 4*(1), 26–42.
- Hinkin, T. R., & Tracey, J. B. (1999). An analysis of variance approach to content validation. *Organizational Research Methods, 2*(2), 175–186.
- Wulff, D. U., & Mata, R. (2025). Semantic embeddings reveal and address taxonomic incommensurability in psychological measurement. *Nature Human Behaviour, 9*, 944–954. https://doi.org/10.1038/s41562-024-02089-y
