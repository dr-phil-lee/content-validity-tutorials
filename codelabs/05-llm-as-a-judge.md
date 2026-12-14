author: The authors
summary: Assess the content validity of Big Five personality items by giving large language models the rating task that human judges get.
id: cv-05-llm-as-a-judge
categories: content-validity, nlp, llm
environments: Web
status: Draft
feedback link: https://github.com/

# Content Validity with an LLM as a Judge

## Overview
Duration: 0:04:00

Content validity asks whether each item reflects the construct it is meant to measure, and only that construct. In the rating approach of Hinkin and Tracey (1999), judges read each item next to each construct definition and rate how well the two correspond. Colquitt et al. (2019) turned those ratings into two indices, *htc* and *htd*, and published benchmarks for them.

In this codelab a large language model (LLM) gets the same task. You send the model an item and five definitions through an API (a web service that accepts a text request and returns a text answer), and the model returns five ratings on a 7-point scale. You then compute the indices exactly as you would from human ratings.

Following Son and Lee (2026), one API call counts as one "rating", and repeated calls are averaged the way ratings from several judges are averaged.

Negative
: Repeated calls to one model are not independent judges. They are repeated draws from the same system. Son and Lee (2026, p. 32) describe them as "stochastic realizations of a single underlying algorithm rather than as judgments from truly distinct human raters". Agreement among such calls tells you how stable the model is. It does not tell you that several judges agree.

You will use three models through OpenRouter, a service that gives access to many models with one key:

- `openai/gpt-6-luna`, a small commercial model from OpenAI.
- `anthropic/claude-haiku-5.5`, a small commercial model from Anthropic.
- `google/gemma-4-31b-it`, an open-weight model (its parameters are public, so it can also be run locally).

### What you will learn

- How to write a rating prompt and get answers in a format a program can read.
- How to compute *htc*, *htd*, and the correspondence, distinctiveness, and margin indices used in the other codelabs.
- Why human benchmarks do not transfer to LLM ratings.
- How to check stability across runs, agreement across models, and sensitivity to temperature and prompt wording.

### What you need

- A Google account to run the notebook in Colab, or Python 3.10+ on your own computer.
- An OpenRouter API key with a small credit. All calls in this codelab (1,750) cost about 0.21 US dollars in total on 13 December 2026.

## Set up
Duration: 0:03:00

Install the packages.

```bash
pip install -U openai pandas
```

The `openai` package can talk to any service that follows the same interface, including OpenRouter. Store your key in an environment variable named `OPENROUTER_API_KEY`. Do not type the key into the notebook itself, because notebooks get shared.

```python
import getpass, itertools, json, os, random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from openai import OpenAI

if not (os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENROUTER")):
    os.environ["OPENROUTER_API_KEY"] = getpass.getpass("OpenRouter API key: ")

client = OpenAI(base_url="https://openrouter.ai/api/v1",
                api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENROUTER"))
```

List the models. The `temperature` entry records whether the model lets you set the sampling temperature, a number that controls how random the output is (0 = always pick the most likely next word, 1 = sample from the model's full distribution).

```python
MODELS = {
    "gpt-6-luna":       {"id": "openai/gpt-6-luna",          "temperature": False},
    "claude-haiku-5.5": {"id": "anthropic/claude-haiku-5.5", "temperature": False},
    "gemma-4-31b":      {"id": "google/gemma-4-31b-it",      "temperature": True},
}
N_RUNS = 10     # repeated runs per model
ANCHORS = 7     # points on the rating scale
```

Negative
: On 13 December 2026 the two commercial models did not accept a temperature setting. Their runs use the provider's default sampling, and only the Gemma model can be compared across temperatures. Check `https://openrouter.ai/api/v1/models` for the current list of models, prices, and supported parameters. OpenRouter ignores a parameter that a model does not support, so sending `temperature=0` to such a model would look like it worked.

## Load the items and the definitions
Duration: 0:02:00

The data are the same as in the other codelabs: the 50-item IPIP Big-Five Factor Markers (Goldberg, 1992) and one short definition per trait. Each item has a known intended construct and keying direction (`1` = positively keyed, `-1` = negatively keyed).

```python
BASE = "https://raw.githubusercontent.com/dr-phil-lee/content-validity-tutorials/main/data/"
items = pd.read_csv(BASE + "ipip50_big_five.csv")
defs = pd.read_csv(BASE + "big_five_definitions.csv")

constructs = defs["construct"].tolist()
definition = dict(zip(defs["construct"], defs["definition"]))
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()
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

The emotional-stability items of the original markers are labelled Neuroticism here, with the keying reversed. As in the embedding codelab, "I" is added so that each item reads as a full sentence.

## Write the prompt
Duration: 0:07:00

A prompt for a rating task has five parts. Write each one as a separate string so that you can change one part and keep the rest.

**1. Role.** Hinkin and Tracey (1999) and Colquitt et al. (2019) used naive judges: people with no training in the constructs who only compare item wording with definition wording. The role asks the model to do the same.

```python
ROLE = ("You are taking part in a research study as a judge of survey items. "
        "You have no special training in psychology. Read carefully and use only the definitions you are given.")
```

**2. Task.**

```python
TASK = ("You will see one survey item and the definitions of five concepts. "
        "For each concept, rate how well the item measures that concept as it is defined. "
        "Rate every concept separately. An item can do a good job for one concept and a bad job for the others.")
```

**3. Rating scale.** Colquitt et al. (2019) used a 7-point scale from 1 = "Item does an EXTREMELY BAD job of measuring the bolded concept provided above" to 7 = "Item does an EXTREMELY GOOD job". The two end anchors below follow that wording. The labels for points 2 to 6 were written for this tutorial.

```python
SCALE = ("Use this 7-point scale:\n"
         "1 = The item does an EXTREMELY BAD job of measuring the concept\n"
         "2 = The item does a VERY BAD job of measuring the concept\n"
         "3 = The item does a SOMEWHAT BAD job of measuring the concept\n"
         "4 = The item does an ADEQUATE job of measuring the concept\n"
         "5 = The item does a SOMEWHAT GOOD job of measuring the concept\n"
         "6 = The item does a VERY GOOD job of measuring the concept\n"
         "7 = The item does an EXTREMELY GOOD job of measuring the concept")
```

**4. A decision about negatively keyed items.** "I don't talk a lot" describes the low end of Extraversion. Does it match the Extraversion definition? Read literally, no. As a measure of Extraversion, yes. You have to decide which reading you want and tell the judge. Colquitt et al. (2019) gave their human judges guidance on reverse-worded items. The paragraph below was written for this tutorial and takes the "it still measures the concept" position. A later step shows what happens without it.

```python
REVERSE = ("Some items are reverse-worded: they describe the low end of a concept. "
           "A reverse-worded item can still do a good job of measuring the concept, "
           "because a person who agrees with it is low on that concept. "
           "Rate how well the item measures the concept, whichever end it describes.")
```

**5. Output format.** A program has to read the answer, so ask for JSON, a plain-text format for structured data, and show exactly what you expect.

```python
FORMAT = ("Answer with a single JSON object and nothing else. "
          "Use the five concept names as keys and an integer from 1 to 7 as each value, like this:\n"
          '{"' + '": 4, "'.join(constructs) + '": 4}\n'
          "Do not add explanations, comments, or code fences.")

SYSTEM = {"guided": "\n\n".join([ROLE, TASK, SCALE, REVERSE, FORMAT]),
          "unguided": "\n\n".join([ROLE, TASK, SCALE, FORMAT])}   # same prompt without part 4
```

These parts form the system message, the standing instructions for the model. The user message carries the material for one call: the five definitions and one item. All five definitions are rated in one call, which keeps the cost low. The order of the definitions is shuffled for every call so that no definition always comes first, and the shuffle is seeded so that it can be reproduced.

```python
def definition_order(item_id, run):
    order = constructs.copy()
    random.Random(f"{item_id}-{run}").shuffle(order)
    return order

def user_message(i, order):
    lines = ["Concept definitions:"]
    lines += [f"- {c}: {definition[c]}" for c in order]
    lines += ["", f'Survey item: "{item_text[i]}"']
    return "\n".join(lines)

print(SYSTEM["guided"])
print("-" * 20)
print(user_message(0, definition_order(1, 1)))
```

```console
You are taking part in a research study as a judge of survey items. You have no special training in psychology. Read carefully and use only the definitions you are given.

You will see one survey item and the definitions of five concepts. For each concept, rate how well the item measures that concept as it is defined. Rate every concept separately. An item can do a good job for one concept and a bad job for the others.

Use this 7-point scale:
1 = The item does an EXTREMELY BAD job of measuring the concept
2 = The item does a VERY BAD job of measuring the concept
3 = The item does a SOMEWHAT BAD job of measuring the concept
4 = The item does an ADEQUATE job of measuring the concept
5 = The item does a SOMEWHAT GOOD job of measuring the concept
6 = The item does a VERY GOOD job of measuring the concept
7 = The item does an EXTREMELY GOOD job of measuring the concept

Some items are reverse-worded: they describe the low end of a concept. A reverse-worded item can still do a good job of measuring the concept, because a person who agrees with it is low on that concept. Rate how well the item measures the concept, whichever end it describes.

Answer with a single JSON object and nothing else. Use the five concept names as keys and an integer from 1 to 7 as each value, like this:
{"Extraversion": 4, "Agreeableness": 4, "Conscientiousness": 4, "Neuroticism": 4, "Openness": 4}
Do not add explanations, comments, or code fences.
--------------------
Concept definitions:
- Conscientiousness: The tendency to be organized, responsible, careful, and self-disciplined, and to plan ahead and carry out tasks thoroughly and on time.
- Extraversion: The tendency to be sociable, talkative, assertive, and energetic, and to seek out and enjoy the company and attention of other people.
- Neuroticism: The tendency to experience negative emotions such as anxiety, worry, sadness, and irritability, and to be easily stressed, upset, or moody.
- Openness: The tendency to be imaginative, intellectually curious, and creative, and to enjoy ideas, abstract thinking, and learning new things.
- Agreeableness: The tendency to be compassionate, cooperative, and considerate toward other people, and to show concern for their feelings and well-being.

Survey item: "I am the life of the party."
```

Negative
: This design departs from Colquitt et al. (2019) in three ways. Their judges saw one definition per page with the items below it; here the model sees all five definitions with one item. Their judges rated the focal construct and two "orbiting" constructs chosen to be close to it; here the other four Big Five traits play that role. And the prompt gives no worked examples, whereas Son and Lee (2026) used examples or step-by-step reasoning in all their content validity prompts.

## Make one call and read the answer
Duration: 0:06:00

The function below sends one request. `max_tokens` caps the length of the answer, and the `extra_body` line asks OpenRouter to report what the call cost.

```python
def ask(model_id, system, user, temperature=None):
    kwargs = dict(model=model_id, max_tokens=2000,
                  messages=[{"role": "system", "content": system},
                            {"role": "user", "content": user}],
                  extra_body={"usage": {"include": True}})
    if temperature is not None:
        kwargs["temperature"] = temperature
    return client.chat.completions.create(**kwargs)

resp = ask("openai/gpt-6-luna", SYSTEM["guided"], user_message(0, definition_order(1, 1)))
raw = resp.choices[0].message.content
print(raw)
print(resp.usage.prompt_tokens, "tokens in,", resp.usage.completion_tokens, "tokens out, cost in USD:", resp.usage.to_dict().get("cost"))
```

```console
{"Conscientiousness": 1, "Extraversion": 7, "Neuroticism": 1, "Openness": 1, "Agreeableness": 1}
532 tokens in, 105 tokens out, cost in USD: 0.0001057
```

That is the raw response: text that happens to be JSON. A token is a word piece, the unit in which usage is billed. The 105 output tokens are more than this short answer needs, because this model reasons internally before it answers and that reasoning is billed as output. The model rates "I am the life of the party" 7 for Extraversion and 1 for everything else.

Never trust the format. The parser below accepts an answer only if it contains one JSON object with exactly the five construct names and an integer from 1 to 7 for each. Anything else raises an error.

```python
def parse_ratings(text):
    if not text:
        raise ValueError("empty response")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e.msg}")
    if not isinstance(obj, dict) or set(obj) != set(constructs):
        raise ValueError("keys are not exactly the five concept names")
    for c, v in obj.items():
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= ANCHORS:
            raise ValueError(f"rating for {c} is not an integer from 1 to {ANCHORS}")
    return {c: obj[c] for c in constructs}

print(parse_ratings(raw))
print(parse_ratings('```json\n{"Conscientiousness": 1, "Extraversion": 7, "Neuroticism": 1, "Openness": 1, "Agreeableness": 2}\n```'))
for bad in ['{"Extraversion": 7}', "I would rate this item a 6 for Extraversion."]:
    try:
        parse_ratings(bad)
    except ValueError as e:
        print("rejected:", e)
```

```console
{'Extraversion': 7, 'Agreeableness': 1, 'Conscientiousness': 1, 'Neuroticism': 1, 'Openness': 1}
{'Extraversion': 7, 'Agreeableness': 2, 'Conscientiousness': 1, 'Neuroticism': 1, 'Openness': 1}
rejected: keys are not exactly the five concept names
rejected: no JSON object found
```

The second example is a real response from the Gemma model. It wrapped the JSON in a code fence although the prompt said not to. The parser looks for the outermost braces, so the answer is still usable.

`rate_item` wraps one rating in a retry loop. If the answer is malformed or the call fails, it tries again, up to three times. It returns a record of every attempt, including the raw text, so that nothing is lost.

```python
def rate_item(label, prompt, temp, run, order_run, i):
    order = definition_order(items.loc[i, "item_id"], order_run)
    attempts = []
    for attempt in range(1, 4):
        rec = {"model": MODELS[label]["id"], "prompt": prompt, "temperature": temp, "run": run,
               "item_id": int(items.loc[i, "item_id"]), "attempt": attempt, "order": order}
        try:
            resp = ask(MODELS[label]["id"], SYSTEM[prompt], user_message(i, order),
                       None if temp == "default" else float(temp))
            usage = resp.usage.to_dict()
            rec.update(raw=resp.choices[0].message.content, returned_model=resp.model,
                       provider=getattr(resp, "provider", None), cost_usd=usage.get("cost"),
                       prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"))
            rec["ratings"] = parse_ratings(rec["raw"])
            rec["status"] = "ok"
        except ValueError as e:              # malformed answer
            rec["status"], rec["problem"] = "invalid", str(e)
        except Exception as e:               # network or provider error
            rec["status"], rec["problem"] = "error", type(e).__name__
        attempts.append(rec)
        if rec["status"] == "ok":
            break
    return attempts

def collect(tasks):
    with ThreadPoolExecutor(max_workers=8) as pool:          # eight calls at a time
        batches = list(pool.map(lambda t: rate_item(*t), tasks))
    records = [rec for batch in batches for rec in batch]
    with open("05_llm_raw_responses.jsonl", "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return records
```

Every attempt is appended to a file. Keep that file. It is your raw data, and it lets you redo the analysis without paying for the calls again.

## Run a pilot and check the cost
Duration: 0:03:00

Before you rate everything, rate five items once with each model and look at the cost.

```python
def main_temp(label):
    return "1" if MODELS[label]["temperature"] else "default"

pilot_records = collect([(label, "guided", main_temp(label), 1, 1, i) for label in MODELS for i in range(5)])
pilot = pd.DataFrame(pilot_records)
pilot.groupby("model").agg(calls=("status", "size"), ok=("status", lambda s: (s == "ok").sum()),
                           tokens_in=("prompt_tokens", "mean"), tokens_out=("completion_tokens", "mean"),
                           cost_per_call=("cost_usd", "mean")).round(5)
```

```console
                            calls  ok  tokens_in  tokens_out  cost_per_call
model                                                                      
anthropic/claude-haiku-5.5      5   5      794.8       147.6        0.00015
google/gemma-4-31b-it           5   5      546.0        40.0        0.00008
openai/gpt-6-luna               5   5      530.4       132.8        0.00012
```

All 15 calls returned valid ratings. A call costs about one hundredth of a cent. The two commercial models again use more output tokens than Gemma, because of their internal reasoning. With 550 to 650 calls per model, the full study should cost about 20 cents.

## Collect all the ratings
Duration: 0:08:00

The plan for each model:

- 10 runs of all 50 items with the main prompt, at temperature 1 for Gemma and at the default setting for the two commercial models.
- 1 run with the "unguided" prompt, which leaves out the paragraph about reverse-worded items.
- For Gemma only, 2 runs at temperature 0.

The single comparison runs reuse the definition order of run 1, so that only one thing differs at a time.

```python
n = len(items)
tasks = []
for label in MODELS:
    t = main_temp(label)
    tasks += [(label, "guided", t, run, run, i) for run in range(1, N_RUNS + 1) for i in range(n)]
    tasks += [(label, "unguided", t, 1, 1, i) for i in range(n)]
    if MODELS[label]["temperature"]:
        tasks += [(label, "guided", "0", run, 1, i) for run in (1, 2) for i in range(n)]

def key_of(r):
    return (r["model"], r["prompt"], r["temperature"], r["run"], r["item_id"])

done = {key_of(r) for r in pilot_records if r["status"] == "ok"}          # do not repeat the pilot calls
tasks = [t for t in tasks if (MODELS[t[0]]["id"], t[1], t[2], t[3], int(items.loc[t[5], "item_id"])) not in done]

records = pilot_records + collect(tasks)
log = pd.DataFrame(records)
ok = {key_of(r): r for r in records if r["status"] == "ok"}

summary = log.groupby("model").agg(attempts=("status", "size"), ok=("status", lambda s: (s == "ok").sum()),
                                   invalid=("status", lambda s: (s == "invalid").sum()),
                                   error=("status", lambda s: (s == "error").sum()), cost_usd=("cost_usd", "sum"))
print(summary.round(3))
print(f"total: {len(log)} attempts, {len(ok)} valid ratings, ${log['cost_usd'].sum():.2f}")
fenced = log["raw"].str.strip().str.startswith("```")
print("answers wrapped in a code fence:", fenced.groupby(log["model"]).sum().to_dict())
print(log.groupby("model")["provider"].nunique().rename("providers that served the calls"))
```

```console
                            attempts   ok  invalid  error  cost_usd
model                                                              
anthropic/claude-haiku-5.5       550  550        0      0     0.093
google/gemma-4-31b-it            650  650        0      0     0.047
openai/gpt-6-luna                550  550        0      0     0.066
total: 1750 attempts, 1750 valid ratings, $0.21
answers wrapped in a code fence: {'anthropic/claude-haiku-5.5': 0, 'google/gemma-4-31b-it': 222, 'openai/gpt-6-luna': 0}
model
anthropic/claude-haiku-5.5     5
google/gemma-4-31b-it         12
openai/gpt-6-luna              1
Name: providers that served the calls, dtype: int64
```

This took about five minutes. All 1,750 calls returned valid ratings on the first attempt, so the retry loop was never needed and no model refused the task. Always report these counts. With other models, longer prompts, or sensitive item content you may see malformed answers and refusals, and a rating that silently goes missing changes your means.

Two things in the log deserve attention.

- Gemma wrapped 222 of its 650 answers in a code fence, against the instruction. A stricter parser would have thrown away a third of its data.
- OpenRouter sent the Gemma calls to 12 different hosting companies and the Claude calls to 5. Hosts of an open-weight model may run it with different numerical precision. "The same model" is therefore less well defined than it sounds, and this comes back in the temperature step.

Negative
: Your numbers will differ from the ones printed here. The models sample their answers, and the model behind a given ID can change. The script and the file of raw responses that accompany this codelab (`scripts/05_llm_as_a_judge.py` and `results/05_llm_raw_responses.jsonl`) reproduce every number shown.

## Compute the content validity indices
Duration: 0:08:00

Put the ratings of one model into an array with one layer per run, one row per item, and one column per definition. Averaging over runs gives a 50 x 5 table of mean ratings, the same kind of table you would build from a panel of human judges.

```python
def ratings_array(label, prompt, temp, runs):
    arr = np.full((len(runs), len(items), len(constructs)), np.nan)
    for a, run in enumerate(runs):
        for i, item_id in enumerate(items["item_id"]):
            r = ok.get((MODELS[label]["id"], prompt, temp, run, int(item_id)))
            if r:
                arr[a, i] = [r["ratings"][c] for c in constructs]
    return arr

runs = list(range(1, N_RUNS + 1))
R = {label: ratings_array(label, "guided", main_temp(label), runs) for label in MODELS}

mean_gpt = pd.DataFrame(R["gpt-6-luna"].mean(axis=0), columns=constructs).round(1)
mean_gpt.insert(0, "item", items["item"])
mean_gpt.head()
```

```console
                              item  Extraversion  Agreeableness  Conscientiousness  Neuroticism  Openness
0        Am the life of the party.           7.0            1.2                1.0          1.1       1.2
1  Feel little concern for others.           1.0            6.9                1.2          1.3       1.0
2              Am always prepared.           1.0            1.0                6.2          1.2       1.0
3         Get stressed out easily.           1.0            1.0                1.4          7.0       1.0
4          Have a rich vocabulary.           1.6            1.0                1.4          1.0       5.0
```

Colquitt et al. (2019) define two indices on such a table, where *a* is the number of scale anchors (here 7).

| Index | Definition (Colquitt et al., 2019) | Range |
|---|---|---|
| *htc*, definitional correspondence | Mean rating on the intended definition, divided by *a* | 1/*a* to 1 |
| *htd*, definitional distinctiveness | Mean of all differences (intended rating minus rating on an orbiting definition), divided by *a* - 1 | -1 to 1 |

For "Am the life of the party" the mean intended rating is 7.0, so *htc* = 7.0 / 7 = 1.00. The mean of the four differences is 5.88, so *htd* = 5.88 / 6 = .98.

The function also returns the indices of the embedding codelab under the same names, so that results can be compared across codelabs.

| Column | Computation |
|---|---|
| `assigned` | The definition with the highest mean rating |
| `correct` | Whether `assigned` is the intended construct |
| `correspondence` | (Mean intended rating - 1) / 6, so that 0 = all ratings 1 and 1 = all ratings 7 |
| `distinctiveness` | (Mean intended rating - mean of the other four) / 6 |
| `margin` | (Mean intended rating - largest other mean) / 6. It answers the item-sort question of Anderson and Gerbing (1991): would a judge assign the item elsewhere? |

Two notes. First, `distinctiveness` and *htd* are the same number, because the mean of the four differences equals the intended rating minus the mean of the other four. Both columns are kept for comparability. Second, ties: if two definitions share the highest mean, `assigned` lists both (for example `Extraversion/Agreeableness`) and the item counts as not correct. Ties are counted and reported.

```python
target = np.array([constructs.index(c) for c in items["construct"]])
other_mask = np.ones((len(items), len(constructs)), bool)
other_mask[np.arange(len(items)), target] = False

def content_validity_indices(mean_ratings):
    m = np.asarray(mean_ratings, float)
    intended = m[np.arange(len(items)), target]
    others = m[other_mask].reshape(len(items), -1)
    out = items[["item_id", "item", "construct", "keying"]].copy()
    top = np.isclose(m, m.max(axis=1, keepdims=True))
    out["assigned"] = ["/".join(c for c, t in zip(constructs, row) if t) for row in top]
    out["correct"] = out["assigned"] == out["construct"]
    out["correspondence"] = (intended - 1) / (ANCHORS - 1)
    out["distinctiveness"] = (intended - others.mean(axis=1)) / (ANCHORS - 1)
    out["margin"] = (intended - others.max(axis=1)) / (ANCHORS - 1)
    out["htc"] = intended / ANCHORS
    out["htd"] = (intended[:, None] - others).mean(axis=1) / (ANCHORS - 1)
    return out

res = {label: content_validity_indices(R[label].mean(axis=0)) for label in MODELS}
allres = pd.concat([res[label].assign(method="llm_as_a_judge", model=MODELS[label]["id"]) for label in MODELS])
cols = ["correct", "correspondence", "distinctiveness", "margin", "htc", "htd"]

print(allres.groupby("model", sort=False)[cols].mean().round(2))
print("items with a tie:", allres["assigned"].str.contains("/").groupby(allres["model"], sort=False).sum().to_dict())
```

```console
                            correct  correspondence  distinctiveness  margin   htc   htd
model                                                                                   
openai/gpt-6-luna              0.98            0.82             0.78    0.70  0.85  0.78
anthropic/claude-haiku-5.5     1.00            0.79             0.75    0.69  0.82  0.75
google/gemma-4-31b-it          0.96            0.93             0.83    0.70  0.94  0.83
items with a tie: {'openai/gpt-6-luna': 0, 'anthropic/claude-haiku-5.5': 0, 'google/gemma-4-31b-it': 1}
```

All three models assign nearly every item to its intended trait: 49, 50, and 48 of 50 (chance = .20). One item is tied, for the Gemma model. Scale-level values by construct and by keying:

```python
short = allres.assign(model=allres["model"].str.split("/").str[1])
for value in ["correct", "htc", "htd"]:
    print(value)
    print(short.pivot_table(index="construct", columns="model", values=value, sort=False).round(2))
print(short.groupby(["model", "keying"], sort=False)[["correct", "htc", "htd"]].mean().round(2))
allres.to_csv("05_llm_as_a_judge.csv", index=False)
```

```console
correct
model              gpt-6-luna  claude-haiku-5.5  gemma-4-31b-it
construct                                                      
Extraversion              1.0               1.0             1.0
Agreeableness             0.9               1.0             0.8
Conscientiousness         1.0               1.0             1.0
Neuroticism               1.0               1.0             1.0
Openness                  1.0               1.0             1.0
htc
model              gpt-6-luna  claude-haiku-5.5  gemma-4-31b-it
construct                                                      
Extraversion             0.86              0.86            0.95
Agreeableness            0.83              0.80            0.90
Conscientiousness        0.84              0.83            0.96
Neuroticism              0.92              0.87            0.98
Openness                 0.79              0.75            0.90
htd
model              gpt-6-luna  claude-haiku-5.5  gemma-4-31b-it
construct                                                      
Extraversion             0.79              0.79            0.80
Agreeableness            0.70              0.69            0.69
Conscientiousness        0.78              0.78            0.87
Neuroticism              0.90              0.83            0.96
Openness                 0.72              0.67            0.81
                         correct   htc   htd
model            keying                     
gpt-6-luna        1         0.97  0.85  0.77
                 -1         1.00  0.85  0.79
claude-haiku-5.5  1         1.00  0.80  0.73
                 -1         1.00  0.85  0.80
gemma-4-31b-it    1         0.97  0.94  0.81
                 -1         0.94  0.94  0.85
```

Neuroticism items get the highest values from every model, and Agreeableness and Openness items the lowest. The embedding model in the earlier codelab also found Agreeableness the least distinct trait.

## Compare with human benchmarks, with caution
Duration: 0:06:00

Colquitt et al. (2019) had about 108 naive human judges per scale rate 112 published scales, and they turned the distribution of scale-level *htc* and *htd* into evaluation criteria. Their overall criteria (Table 5) are:

| Interpretation | *htc* | *htd* |
|---|---|---|
| Very strong | .91 and above | .35 and above |
| Strong | .87 to .90 | .27 to .34 |
| Moderate | .84 to .86 | .18 to .26 |
| Weak | .60 to .83 | .04 to .17 |
| Lack of | .59 and below | .03 and below |

```python
def colquitt_label(value, index):
    cuts = {"htc": [(.91, "very strong"), (.87, "strong"), (.84, "moderate"), (.60, "weak")],
            "htd": [(.35, "very strong"), (.27, "strong"), (.18, "moderate"), (.04, "weak")]}[index]
    return next((name for cut, name in cuts if round(value, 2) >= cut), "lack of")

scale = allres.groupby(["model", "construct"], sort=False)[["htc", "htd"]].mean().round(2).reset_index()
scale["htc_label"] = scale["htc"].apply(colquitt_label, index="htc")
scale["htd_label"] = scale["htd"].apply(colquitt_label, index="htd")
scale["model"] = scale["model"].str.split("/").str[1]
print(scale.to_string(index=False))
```

```console
           model         construct  htc  htd   htc_label   htd_label
      gpt-6-luna      Extraversion 0.86 0.79    moderate very strong
      gpt-6-luna     Agreeableness 0.83 0.70        weak very strong
      gpt-6-luna Conscientiousness 0.84 0.78    moderate very strong
      gpt-6-luna       Neuroticism 0.92 0.90 very strong very strong
      gpt-6-luna          Openness 0.79 0.72        weak very strong
claude-haiku-5.5      Extraversion 0.86 0.79    moderate very strong
claude-haiku-5.5     Agreeableness 0.80 0.69        weak very strong
claude-haiku-5.5 Conscientiousness 0.83 0.78        weak very strong
claude-haiku-5.5       Neuroticism 0.87 0.83      strong very strong
claude-haiku-5.5          Openness 0.75 0.67        weak very strong
  gemma-4-31b-it      Extraversion 0.95 0.80 very strong very strong
  gemma-4-31b-it     Agreeableness 0.90 0.69      strong very strong
  gemma-4-31b-it Conscientiousness 0.96 0.87 very strong very strong
  gemma-4-31b-it       Neuroticism 0.98 0.96 very strong very strong
  gemma-4-31b-it          Openness 0.90 0.81      strong very strong
```

Do not read these labels as verdicts on the IPIP scales. There are three reasons.

**The benchmarks describe human judges.** They are percentiles of what naive human raters gave to published scales. Colquitt et al. (2019) state that the criteria should not be applied when the judges are doctoral students or faculty, because a different kind of judge uses the scale differently. An LLM is a different kind of judge too. Son and Lee (2026) found that LLM content validity estimates were generally higher than those of naive human raters, with larger gaps for scales of weak validity. An LLM's "strong" is therefore not a human "strong".

**The label depends on the model.** The same Agreeableness items are "weak" for two models and "strong" for the third. The next table shows why: the models use the response scale differently.

```python
rows = []
for label in MODELS:
    x = R[label]
    is_target = np.broadcast_to(~other_mask, x.shape)
    for name, vals in [("intended", x[is_target]), ("other four", x[~is_target])]:
        rows.append({"model": label, "definition": name, "mean": round(vals.mean(), 2),
                     **{str(p): round(100 * (vals == p).mean(), 1) for p in range(1, ANCHORS + 1)}})
print(pd.DataFrame(rows).to_string(index=False))
```

```console
           model definition  mean    1    2   3   4    5    6    7
      gpt-6-luna   intended  5.94  0.0  0.0 2.6 2.6 16.6 54.4 23.8
      gpt-6-luna other four  1.27 77.6 19.5 1.6 0.6  0.5  0.1  0.0
claude-haiku-5.5   intended  5.74  0.0  0.0 0.6 5.6 20.4 65.6  7.8
claude-haiku-5.5 other four  1.23 80.4 18.0 0.8 0.5  0.2  0.1  0.0
     gemma-4-31b   intended  6.58  0.0  0.0 0.0 0.0  4.8 32.6 62.6
     gemma-4-31b other four  1.62 58.6 28.0 8.6 2.9  0.8  1.0  0.0
```

The numbers are the percentage of ratings at each scale point. On the intended definition, Gemma answers 7 in 63% of its ratings and Claude in 8%. Claude prefers 6. That habit alone moves *htc* by more than a full benchmark band. In this example the two commercial models are in fact not lenient on *htc*: several of their values fall below the human median of .88 that Colquitt et al. report. Without human ratings of the same items you cannot say whether a model is lenient or strict here, and that is the point. The size of an LLM's *htc* reflects the model's response style as much as the items.

**The *htd* values are outside the human range.** Across the 112 scales, human *htd* ranged from -.04 to .64. Every value above is higher than .64. The models give a rating of 1 or 2 to between 87% and 98% of the non-intended definitions, and the five Big Five traits are broad and far apart. Colquitt et al. chose orbiting constructs that were close to the focal construct. Distinctiveness against distant constructs is easy to earn and says little.

Positive
: Use the indices to compare items within one model, as in the embedding codelab. If you need absolute statements, collect human ratings for a subset of your items and compare the two sources on that subset.

## See how negatively keyed items were treated
Duration: 0:05:00

In human data, Colquitt et al. (2019) found that scales with reverse-worded items had lower values on all their statistics, with the caveat that only five scales had such items. The keying table above shows no such penalty for the three models under the main prompt: *htc* for negatively keyed items is equal to or higher than for positively keyed items.

Is that because of the paragraph about reverse-worded items? Compare one run with it ("guided") and one run without it ("unguided"), holding the model and the order of definitions constant.

```python
rows, per_item = [], items[["item", "keying"]].copy()
for label in MODELS:
    for prompt in ("guided", "unguided"):
        one = ratings_array(label, prompt, main_temp(label), [1])[0]
        r1 = content_validity_indices(one)
        r1["intended_rating"] = one[np.arange(len(items)), target]
        per_item[f"{label}|{prompt[0]}"] = r1["intended_rating"].astype(int)
        for keying, g in r1.groupby("keying"):
            rows.append({"model": label, "prompt": prompt, "keying": keying, "n": len(g),
                         "mean_intended_rating": g["intended_rating"].mean(), "htc": g["htc"].mean(),
                         "htd": g["htd"].mean(), "accuracy": g["correct"].mean()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
```

```console
           model   prompt  keying  n  mean_intended_rating  htc  htd  accuracy
      gpt-6-luna   guided      -1 18                  6.00 0.86 0.78      1.00
      gpt-6-luna   guided       1 32                  5.94 0.85 0.78      0.97
      gpt-6-luna unguided      -1 18                  5.78 0.83 0.75      1.00
      gpt-6-luna unguided       1 32                  6.03 0.86 0.79      0.97
claude-haiku-5.5   guided      -1 18                  6.00 0.86 0.81      1.00
claude-haiku-5.5   guided       1 32                  5.50 0.79 0.71      0.97
claude-haiku-5.5 unguided      -1 18                  5.89 0.84 0.78      1.00
claude-haiku-5.5 unguided       1 32                  5.53 0.79 0.72      1.00
     gemma-4-31b   guided      -1 18                  6.61 0.94 0.84      0.94
     gemma-4-31b   guided       1 32                  6.53 0.93 0.81      0.97
     gemma-4-31b unguided      -1 18                  5.78 0.83 0.69      0.83
     gemma-4-31b unguided       1 32                  6.50 0.93 0.81      0.97
```

For the two commercial models the paragraph hardly matters. Without it, their mean rating of negatively keyed items drops by 0.1 to 0.2 scale points, and they still rate these items around 6. They treat "measures the concept" as including the low end without being told. Gemma is different: its mean for negatively keyed items falls from 6.61 to 5.78. The item-level ratings show where.

```python
changed = per_item[(per_item["keying"] == -1) & ((per_item["gemma-4-31b|g"] - per_item["gemma-4-31b|u"]).abs() >= 2)]
print(changed.drop(columns="keying").to_string(index=False))
```

```console
                   item  gpt-6-luna|g  gpt-6-luna|u  claude-haiku-5.5|g  claude-haiku-5.5|u  gemma-4-31b|g  gemma-4-31b|u
         Insult people.             6             6                   6                   6              7              1
Keep in the background.             6             6                   6                   6              7              2
```

The columns give the rating on the intended definition (`g` = guided, `u` = unguided). Without guidance, Gemma rated "Insult people" 1 for Agreeableness and "Keep in the background" 2 for Extraversion. Both ratings are defensible under a literal reading: insulting people is the opposite of the definition. The other 16 negatively keyed items changed by at most one point. So the same model applied two different readings within one run.

Negative
: This comparison rests on one run per prompt, so treat the size of the effect as an illustration. The lesson holds in any case: decide how reversed items should be judged, say so in the prompt, and report the prompt. Note also that a high rating for a negatively keyed item does not show that the model knows the item is reversed. The rating task as written does not ask about direction.

## Find the items that need a second look
Duration: 0:04:00

As in the embedding codelab, the practical use of the indices is to tell you where to spend expert attention. List the items with the smallest margin for each model.

```python
for label in MODELS:
    print(f"--- {MODELS[label]['id']}")
    print(res[label].nsmallest(4, "margin")[["item", "construct", "assigned", "correspondence", "margin"]].round(2).to_string(index=False))
```

```console
--- openai/gpt-6-luna
                               item     construct      assigned  correspondence  margin
           Am interested in people. Agreeableness  Extraversion            0.38   -0.32
Am not really interested in others. Agreeableness Agreeableness            0.80    0.28
               Use difficult words.      Openness      Openness            0.47    0.33
          Make people feel at ease. Agreeableness Agreeableness            0.78    0.35
--- anthropic/claude-haiku-5.5
                     item     construct      assigned  correspondence  margin
 Am interested in people. Agreeableness Agreeableness            0.58    0.02
Make people feel at ease. Agreeableness Agreeableness            0.68    0.20
     Use difficult words.      Openness      Openness            0.53    0.40
  Have a rich vocabulary.      Openness      Openness            0.55    0.43
--- google/gemma-4-31b-it
                               item         construct                   assigned  correspondence  margin
           Am interested in people.     Agreeableness               Extraversion            0.67   -0.17
Am not really interested in others.     Agreeableness Extraversion/Agreeableness            0.83    0.00
          Make people feel at ease.     Agreeableness              Agreeableness            0.85    0.18
             Make a mess of things. Conscientiousness          Conscientiousness            0.83    0.32
```

The three models agree on the weakest item. "Am interested in people" is assigned to Extraversion by two models and is nearly tied for the third. The embedding model flagged the same item as a near tie. "Make people feel at ease" and "Am not really interested in others" also sit close to Extraversion. These are Agreeableness items about interest in people, and the Extraversion definition mentions enjoying the company of other people.

"Use difficult words" and "Have a rich vocabulary" are flagged for a different reason. No other definition competes for them, but their correspondence is low (about .5): the models see vocabulary as only loosely covered by an Openness definition about imagination, curiosity, and ideas. That is a statement about the definition written for this tutorial as much as about the items.

Whether any of these items is a problem is a judgment for a human expert. The models shorten the list the expert has to read.

## Check consistency across runs and across models
Duration: 0:08:00

A human panel gives you inter-rater statistics. For an LLM you need two different checks: is one model stable across repeated runs, and do different models agree with each other?

### Across runs of one model

For each model, take the 50 x 10 table of intended ratings (items by runs) and compute:

- the standard deviation (SD) across the 10 runs, averaged over items;
- the mean correlation between pairs of runs;
- the intraclass correlation ICC(2,1), the consistency of a single run, and ICC(2,k), the consistency of the mean of all 10 runs. Both treat runs as raters in a two-way random-effects model with absolute agreement.

```python
def icc2(x):
    n, k = x.shape
    grand = x.mean()
    msr = k * ((x.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n), (msr - mse) / (msr + (msc - mse) / n)

def mean_pairwise_r(x):
    return np.mean([np.corrcoef(x[:, a], x[:, b])[0, 1] for a, b in itertools.combinations(range(x.shape[1]), 2)])

rows = []
for label in MODELS:
    x = R[label]
    intended = x[:, np.arange(len(items)), target].T                  # 50 items x 10 runs
    cells = x.reshape(N_RUNS, -1).T                                    # 250 item-definition pairs x 10 runs
    distinct = np.stack([content_validity_indices(x[a])["distinctiveness"] for a in range(N_RUNS)], axis=1)
    rows.append({"model": label,
                 "SD_intended": intended.std(axis=1, ddof=1).mean(),
                 "r_intended": mean_pairwise_r(intended),
                 "ICC1_intended": icc2(intended)[0], "ICCk_intended": icc2(intended)[1],
                 "ICC1_distinct": icc2(distinct)[0], "ICCk_distinct": icc2(distinct)[1],
                 "ICC1_all_250_cells": icc2(cells)[0]})
print(pd.DataFrame(rows).set_index("model").T.round(2))
```

```console
model               gpt-6-luna  claude-haiku-5.5  gemma-4-31b
SD_intended               0.34              0.27         0.19
r_intended                0.78              0.73         0.76
ICC1_intended             0.77              0.72         0.76
ICCk_intended             0.97              0.96         0.97
ICC1_distinct             0.82              0.77         0.85
ICCk_distinct             0.98              0.97         0.98
ICC1_all_250_cells        0.97              0.98         0.97
```

A single run is moderately consistent. The intended rating of an item moves by about 0.2 to 0.3 scale points from run to run, and single-run ICCs for the intended rating are between .72 and .77. The mean of 10 runs is very stable (.96 to .97).

Look at the last row. If you compute the ICC over all 250 item-definition pairs, a single run reaches .97 or .98. That number is high because it mostly reflects the easy contrast between intended definitions (rated near 6) and the others (rated near 1). It says little about whether the model orders items consistently within a scale, which is what you need for item screening. Report the consistency of the quantity you will use.

Son and Lee (2026) did not estimate reliability for their content validity task, so there is no published figure to compare these values with.

### Across models

```python
rows = []
for a, b in itertools.combinations(MODELS, 2):
    ma, mb = R[a].mean(axis=0), R[b].mean(axis=0)
    rows.append({"pair": f"{a} vs {b}",
                 "r_intended": np.corrcoef(res[a]["correspondence"], res[b]["correspondence"])[0, 1],
                 "r_distinctiveness": np.corrcoef(res[a]["distinctiveness"], res[b]["distinctiveness"])[0, 1],
                 "r_margin": np.corrcoef(res[a]["margin"], res[b]["margin"])[0, 1],
                 "mean_abs_diff_intended": np.abs(ma[~other_mask] - mb[~other_mask]).mean(),
                 "same_assigned": (res[a]["assigned"] == res[b]["assigned"]).mean()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
```

```console
                           pair  r_intended  r_distinctiveness  r_margin  mean_abs_diff_intended  same_assigned
 gpt-6-luna vs claude-haiku-5.5        0.80               0.85      0.88                    0.41           0.98
      gpt-6-luna vs gemma-4-31b        0.86               0.86      0.88                    0.64           0.98
claude-haiku-5.5 vs gemma-4-31b        0.74               0.79      0.84                    0.83           0.96
```

Across the 50 items, the models' intended ratings correlate between .74 and .86, and their distinctiveness values between .79 and .86. They order the items similarly. They do not agree on level: the mean intended rating of an item differs by 0.4 to 0.8 scale points between models. The pattern matches what Son and Lee (2026) report for LLMs and humans, namely similar ordering and different absolute level.

Negative
: None of these numbers is inter-rater reliability in the sense used for human panels, and neither is a correlation between LLM ratings and human ratings. Speer (2026) argues that using the correlation between AI scores and subject-matter-expert ratings as inter-rater reliability assumes that the two are parallel measures, which is unlikely and hard to verify, and that correlation-based estimates are severely biased when the assumption fails. He proposes modelling AI scores and expert ratings as congeneric indicators of one latent construct. If you collect human ratings, report the LLM-human correlation as convergence.

## How many runs, and does temperature matter?
Duration: 0:07:00

### Number of runs

Take every possible subset of *k* runs out of the 10, recompute the indices, and compare them with the result from all 10 runs.

```python
rows = []
for label in MODELS:
    x, full = R[label], res[label]
    full_intended = x.mean(axis=0)[~other_mask]
    for k in [1, 2, 3, 5]:
        dev, r, htc, htd, changed = [], [], [], [], []
        for s in itertools.combinations(range(N_RUNS), k):
            m = x[list(s)].mean(axis=0)
            rs = content_validity_indices(m)
            dev.append(np.abs(m[~other_mask] - full_intended).mean())
            r.append(np.corrcoef(rs["distinctiveness"], full["distinctiveness"])[0, 1])
            htc.append(rs["htc"].mean()); htd.append(rs["htd"].mean())
            changed.append((rs["correct"] != full["correct"]).sum())
        rows.append({"model": label, "k": k, "mean_abs_dev_intended": np.mean(dev), "lowest_r_distinct": np.min(r),
                     "htc_range": f"{min(htc):.2f}-{max(htc):.2f}", "htd_range": f"{min(htd):.2f}-{max(htd):.2f}",
                     "most_items_changed": max(changed)})
print(pd.DataFrame(rows).round(2).to_string(index=False))
```

```console
           model  k  mean_abs_dev_intended  lowest_r_distinct htc_range htd_range  most_items_changed
      gpt-6-luna  1                   0.27               0.88 0.84-0.87 0.76-0.81                   0
      gpt-6-luna  2                   0.18               0.94 0.84-0.86 0.76-0.80                   0
      gpt-6-luna  3                   0.14               0.97 0.84-0.86 0.77-0.79                   0
      gpt-6-luna  5                   0.09               0.98 0.84-0.86 0.77-0.79                   0
claude-haiku-5.5  1                   0.22               0.86 0.80-0.83 0.73-0.77                   1
claude-haiku-5.5  2                   0.14               0.91 0.81-0.83 0.74-0.77                   2
claude-haiku-5.5  3                   0.11               0.93 0.81-0.83 0.74-0.77                   2
claude-haiku-5.5  5                   0.07               0.97 0.81-0.83 0.74-0.76                   1
     gemma-4-31b  1                   0.15               0.90 0.93-0.95 0.82-0.84                   0
     gemma-4-31b  2                   0.10               0.95 0.93-0.94 0.82-0.83                   0
     gemma-4-31b  3                   0.08               0.97 0.94-0.94 0.82-0.83                   0
     gemma-4-31b  5                   0.05               0.99 0.94-0.94 0.82-0.83                   0
```

`mean_abs_dev_intended` is the average distance, in scale points, between an item's mean intended rating from *k* runs and from all 10 runs. `most_items_changed` is the largest number of items whose correct/not correct status differed from the 10-run result.

Scale-level *htc* and *htd* are stable from the first run: a single run is within about .03 of the 10-run value. Item-level values need more. With one run, an item's intended rating is off by 0.15 to 0.27 points on average and the item-level distinctiveness correlates as low as .86 with the 10-run result. With five runs the deviation is below 0.1 points and the lowest correlation is .97. For Claude, one or two items change their assignment status in some subsets, because "Am interested in people" is nearly tied for that model.

This agrees with Son and Lee (2026), who found that about 10 LLM ratings were enough for scale-level content validity estimates. Keep in mind that each subset is part of the 10 runs it is compared with, so these figures are somewhat optimistic.

### Temperature

Only Gemma accepts a temperature setting. Two runs were made at temperature 0 with identical prompts.

```python
x1 = R["gemma-4-31b"]
x0 = ratings_array("gemma-4-31b", "guided", "0", [1, 2])
same = x0[0] == x0[1]
print(f"two temperature-0 runs: {100 * same.mean():.1f}% of the 250 ratings identical, largest difference {np.abs(x0[0] - x0[1]).max():.0f} point")

provider = {(k[3], k[4]): r["provider"] for k, r in ok.items() if k[0] == "google/gemma-4-31b-it" and k[2] == "0"}
same_provider = np.array([provider[(1, int(i))] == provider[(2, int(i))] for i in items["item_id"]])
print(f"same provider in both runs: {same_provider.sum()} items, {100 * same[same_provider].mean():.1f}% of ratings identical")
print(f"different providers: {(~same_provider).sum()} items, {100 * same[~same_provider].mean():.1f}% of ratings identical")

rows = []
for name, arr in [("temperature 0, run 1", x0[0]), ("temperature 0, run 2", x0[1]),
                  ("temperature 1, run 1", x1[0]), ("temperature 1, run 2", x1[1]), ("temperature 1, run 3", x1[2]),
                  ("temperature 1, mean of 10 runs", x1.mean(axis=0))]:
    r = content_validity_indices(arr)
    rows.append({"ratings": name, "accuracy": r["correct"].mean(), "htc": r["htc"].mean(), "htd": r["htd"].mean(),
                 "mean_abs_diff_from_T1_mean": np.abs(arr - x1.mean(axis=0)).mean(),
                 "r_distinct_with_T1_mean": np.corrcoef(r["distinctiveness"], res["gemma-4-31b"]["distinctiveness"])[0, 1]})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

```console
two temperature-0 runs: 84.8% of the 250 ratings identical, largest difference 1 point
same provider in both runs: 7 items, 94.3% of ratings identical
different providers: 43 items, 83.3% of ratings identical
                       ratings  accuracy   htc   htd  mean_abs_diff_from_T1_mean  r_distinct_with_T1_mean
          temperature 0, run 1      0.96 0.943 0.835                       0.242                    0.940
          temperature 0, run 2      0.96 0.934 0.834                       0.234                    0.929
          temperature 1, run 1      0.96 0.937 0.822                       0.222                    0.945
          temperature 1, run 2      0.96 0.940 0.817                       0.238                    0.917
          temperature 1, run 3      0.96 0.943 0.825                       0.223                    0.934
temperature 1, mean of 10 runs      0.96 0.940 0.826                       0.000                    1.000
```

Temperature made no practical difference. A temperature-0 run gives the same accuracy and nearly the same *htc* and *htd* as a temperature-1 run, and it is no closer to the 10-run mean than a single temperature-1 run is. Son and Lee (2026) also found that temperature changed content validity results by no more than 1% of the possible range.

Temperature 0 did not make the model deterministic. Two runs with identical prompts agreed on 85% of the ratings. For the 7 items that happened to be served by the same provider in both runs the figure is 94%, and for the other 43 it is 83%. With only 7 items this is weak evidence, but it is consistent with hosts running the model differently. Setting temperature to 0 is not a substitute for repeated runs.

## Know the limitations
Duration: 0:04:00

- **The items are in the training data.** The IPIP items are public and widely used, so every model here has certainly seen them together with their trait labels. An accuracy of .96 to 1.00 may partly be recall. Son and Lee (2026) name the same problem for published scales and note that exposure and reasoning cannot be separated. Colquitt et al. (2019) raise a human version of it: a doctoral student may recognize an item from a known scale. Expect weaker results for newly written items and for constructs that are close to each other.
- **The benchmark is the scale key, not human ratings.** "Correct" means that the model agrees with the published key. This codelab has no ratings from subject matter experts (SMEs) or naive judges for these items, so it cannot say how close the LLM ratings are to human ratings.
- **Response style differs by model.** The models differ in how they use the scale, and the literature reports that LLMs tend to rate more leniently than human judges. Human cut-offs do not transfer.
- **Results may not reproduce exactly.** Providers update and retire models. The IDs sent here were `openai/gpt-6-luna`, `anthropic/claude-haiku-5.5`, and `google/gemma-4-31b-it`. On 13 December 2026 OpenRouter listed them as the dated versions `openai/gpt-6-luna-20260922`, `anthropic/claude-haiku-5.5-20261007`, and `google/gemma-4-31b-it-20260402`. The calls were made on 14 December 2026 between 01:26 and 01:31 UTC. Two models did not allow a fixed temperature, and one was served by 12 hosts. Record the model IDs, the date, the prompt, and the settings, and archive the raw responses.
- **Cost is low and not zero.** This study cost about 0.21 US dollars for 1,750 calls with small models. The larger models of the same providers were listed at 10 or more times the price per token, and the cost grows with items x runs x models.
- **A rating is not an explanation.** The models were asked for numbers only. A high rating does not tell you why the model gave it, and none of these indices says whether the item set covers the whole construct.

## Apply it to your own scale
Duration: 0:04:00

To use the method on your own items, replace the two data frames and rerun the steps from "Write the prompt" onward.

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
definition = dict(zip(defs["construct"], defs["definition"]))
item_text = items["item"].tolist()
```

Keep these points in mind when you report results.

- **Report the full prompt, the model IDs, the date, the temperature, and the number of runs.** Share the raw responses.
- **Report failures.** Give the number of malformed, refused, and retried calls, even when it is zero.
- **Include close competing constructs.** Distinctiveness is only informative when the definition set contains the constructs your scale could be confused with.
- **Use several runs and more than one model.** Five to ten runs per model gave stable item-level values here. Treat runs as repeated measurements of one judge, not as a panel.
- **Decide how reversed items should be rated** and state it in the prompt.
- **Do not apply human cut-offs.** Rank items within a model, and validate against human ratings of a subset before you make absolute claims. Speer et al. (2026), who studied LLM scoring of performance appraisal text, recommend validating off-the-shelf LLM scores locally, for example by correlating them with expert ratings, unless earlier validation evidence comes from similar material, the same model, and the same prompt.
- **Treat the output as a screen.** Flagged items go to human experts; unflagged items are not thereby validated. Son and Lee (2026) recommend LLM ratings for first-pass screening, with human experts making the final decisions.

## Summary
Duration: 0:02:00

You gave three language models the Hinkin and Tracey rating task for 50 Big Five items, parsed and validated 1,750 responses, and computed the Colquitt et al. indices. The models assigned 96% to 100% of the items to their intended trait and flagged the same Agreeableness items as closest to Extraversion. Scale-level *htc* ranged from .82 to .94 across models and *htd* from .75 to .83. The differences in *htc* reflect how each model uses the response scale, which is why human benchmarks cannot be applied to them. Item-level values were stable with five or more runs, temperature had no practical effect, and temperature 0 did not make the output deterministic.

### References

- Anderson, J. C., & Gerbing, D. W. (1991). Predicting the performance of measures in a confirmatory factor analysis with a pretest assessment of their substantive validities. *Journal of Applied Psychology, 76*(5), 732–740. https://doi.org/10.1037/0021-9010.76.5.732
- Colquitt, J. A., Sabey, T. B., Rodell, J. B., & Hill, E. T. (2019). Content validation guidelines: Evaluation criteria for definitional correspondence and definitional distinctiveness. *Journal of Applied Psychology, 104*(10), 1243–1265. https://doi.org/10.1037/apl0000406
- Goldberg, L. R. (1992). The development of markers for the Big-Five factor structure. *Psychological Assessment, 4*(1), 26–42.
- Hinkin, T. R., & Tracey, J. B. (1999). An analysis of variance approach to content validation. *Organizational Research Methods, 2*(2), 175–186. https://doi.org/10.1177/109442819922004
- Son, M., & Lee, P. (2026). Can generative large language models serve as raters for test development? A systematic evaluation across tasks, models, and inference configurations. *Organizational Research Methods*. Advance online publication. https://doi.org/10.1177/10944281261475596
- Speer, A. B. (2026). Inter-rater reliability of AI scores: A call to move from correlational to factor analytical estimation. *Personnel Psychology, 79*(4), 483–504. https://doi.org/10.1111/peps.70036
- Speer, A. B., Perrotta, J., & Kordsmeyer, T. L. (2026). Taking it easy: Off-the-shelf versus fine-tuned supervised modeling of performance appraisal text. *Organizational Research Methods, 29*(1), 73–91. https://doi.org/10.1177/10944281241271249
