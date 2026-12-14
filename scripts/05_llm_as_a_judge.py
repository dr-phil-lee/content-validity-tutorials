"""Tutorial 5 - Content validity with an LLM as a judge (Hinkin-Tracey rating task, Colquitt et al. indices).

Run from the tutorials/ folder:
    python scripts/05_llm_as_a_judge.py --pilot    # 5 items x 1 run per model, prints the cost, then stops
    python scripts/05_llm_as_a_judge.py            # collect whatever is missing from the cache, then analyse
    python scripts/05_llm_as_a_judge.py --no-api   # analyse the cached responses only (no key needed)

Every API response is appended to results/05_llm_raw_responses.jsonl. Only the fields listed in
`log_record` are stored: no key and no request or response headers.
"""
import argparse, itertools, json, os, random, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np, pandas as pd

pd.set_option("display.width", 200)

# ---------------------------------------------------------------- data
items = pd.read_csv("data/ipip50_big_five.csv")
defs = pd.read_csv("data/big_five_definitions.csv")
constructs = defs["construct"].tolist()
definition = dict(zip(defs["construct"], defs["definition"]))
item_text = ("I " + items["item"].str[0].str.lower() + items["item"].str[1:]).tolist()

# ---------------------------------------------------------------- settings
# Model IDs and parameter support were read from https://openrouter.ai/api/v1/models on 2026-12-13.
# "temperature": False means the model does not accept a temperature setting, so its runs use the
# provider's default sampling and no temperature-0 run is possible.
MODELS = {
    "gpt-6-luna":       {"id": "openai/gpt-6-luna",          "temperature": False},
    "claude-haiku-5.5": {"id": "anthropic/claude-haiku-5.5", "temperature": False},
    "gemma-4-31b":      {"id": "google/gemma-4-31b-it",      "temperature": True},   # open weights
}
N_RUNS = 10          # repeated runs per model (temperature 1 where it can be set, provider default otherwise)
N_T0 = 2             # temperature-0 runs for models that allow it (two, to check whether they are identical)
ANCHORS = 7
MAX_TOKENS = 2000
MAX_ATTEMPTS = 3
CACHE = "results/05_llm_raw_responses.jsonl"
OUT = "results/05_llm_as_a_judge.csv"

# ---------------------------------------------------------------- prompt
ROLE = ("You are taking part in a research study as a judge of survey items. "
        "You have no special training in psychology. Read carefully and use only the definitions you are given.")

TASK = ("You will see one survey item and the definitions of five concepts. "
        "For each concept, rate how well the item measures that concept as it is defined. "
        "Rate every concept separately. An item can do a good job for one concept and a bad job for the others.")

SCALE = ("Use this 7-point scale:\n"
         "1 = The item does an EXTREMELY BAD job of measuring the concept\n"
         "2 = The item does a VERY BAD job of measuring the concept\n"
         "3 = The item does a SOMEWHAT BAD job of measuring the concept\n"
         "4 = The item does an ADEQUATE job of measuring the concept\n"
         "5 = The item does a SOMEWHAT GOOD job of measuring the concept\n"
         "6 = The item does a VERY GOOD job of measuring the concept\n"
         "7 = The item does an EXTREMELY GOOD job of measuring the concept")

REVERSE = ("Some items are reverse-worded: they describe the low end of a concept. "
           "A reverse-worded item can still do a good job of measuring the concept, "
           "because a person who agrees with it is low on that concept. "
           "Rate how well the item measures the concept, whichever end it describes.")

FORMAT = ("Answer with a single JSON object and nothing else. "
          "Use the five concept names as keys and an integer from 1 to 7 as each value, like this:\n"
          '{"' + '": 4, "'.join(constructs) + '": 4}\n'
          "Do not add explanations, comments, or code fences.")

SYSTEM = {"guided": "\n\n".join([ROLE, TASK, SCALE, REVERSE, FORMAT]),     # main prompt
          "unguided": "\n\n".join([ROLE, TASK, SCALE, FORMAT])}             # same prompt without the reverse-wording paragraph


def definition_order(item_id, run):
    """Order of the five definitions for one call: shuffled, and reproducible from item_id and run."""
    order = constructs.copy()
    random.Random(f"{item_id}-{run}").shuffle(order)
    return order


def user_message(i, order):
    lines = ["Concept definitions:"]
    lines += [f"- {c}: {definition[c]}" for c in order]
    lines += ["", f'Survey item: "{item_text[i]}"']
    return "\n".join(lines)


def parse_ratings(text):
    """Return {construct: rating} or raise ValueError. Accepts text around the JSON object, nothing else."""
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


# ---------------------------------------------------------------- run plan and cache
def plan_for(label):
    """All calls planned for one model: (prompt, temperature label, run, order_run)."""
    t_main = "1" if MODELS[label]["temperature"] else "default"
    plan = [("guided", t_main, r, r) for r in range(1, N_RUNS + 1)]
    plan += [("unguided", t_main, 1, 1)]                       # same definition order as guided run 1
    if MODELS[label]["temperature"]:
        plan += [("guided", "0", r, 1) for r in range(1, N_T0 + 1)]   # same order in both, to test determinism
    return plan


def load_cache():
    records = []
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
    return records


def key_of(r):
    return (r["model"], r["prompt"], r["temperature"], r["run"], r["item_id"])


_lock = threading.Lock()


def log_record(rec):
    with _lock, open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def get_client():
    try:
        from dotenv import load_dotenv, find_dotenv
        load_dotenv(find_dotenv(usecwd=True))       # looks for a .env file in this folder or a parent folder
    except ImportError:
        pass
    key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENROUTER")
    if not key:
        return None, None
    from openai import OpenAI
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, max_retries=2, timeout=120), key


def rate_item(client, key, label, prompt, temp, run, order_run, i):
    """One 'rating': one API call for one item, with up to MAX_ATTEMPTS attempts. Every attempt is logged."""
    item_id = int(items.loc[i, "item_id"])
    order = definition_order(item_id, order_run)
    kwargs = dict(model=MODELS[label]["id"], max_tokens=MAX_TOKENS,
                  messages=[{"role": "system", "content": SYSTEM[prompt]},
                            {"role": "user", "content": user_message(i, order)}],
                  extra_body={"usage": {"include": True}})          # asks OpenRouter to report the cost of the call
    if temp != "default":
        kwargs["temperature"] = float(temp)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        rec = {"model": MODELS[label]["id"], "prompt": prompt, "temperature": temp, "run": run,
               "item_id": item_id, "attempt": attempt, "order": order,
               "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        try:
            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0] if resp.choices else None
            text = choice.message.content if choice else None
            usage = resp.usage.to_dict() if resp.usage else {}
            rec.update(returned_model=resp.model, provider=getattr(resp, "provider", None),
                       finish_reason=choice.finish_reason if choice else None, raw=text,
                       prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                       reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       cost_usd=usage.get("cost"))
            try:
                rec["ratings"] = parse_ratings(text)
                rec["status"] = "ok"
            except ValueError as e:
                rec["status"], rec["problem"] = "invalid", str(e)
        except Exception as e:                                       # network, rate limit, provider error
            rec["status"] = "error"
            rec["problem"] = f"{type(e).__name__}: {str(e)[:300]}".replace(key, "[key removed]")
            time.sleep(2 * attempt)
        log_record(rec)
        if rec["status"] == "ok":
            return rec
    return rec


def collect(client, key, n_items=len(items), pilot=False):
    """Make every planned call that is not yet in the cache with status ok."""
    done = {key_of(r) for r in load_cache() if r["status"] == "ok"}
    todo = []
    for label in MODELS:
        plan = [plan_for(label)[0]] if pilot else plan_for(label)
        for prompt, temp, run, order_run in plan:
            for i in range(n_items):
                k = (MODELS[label]["id"], prompt, temp, run, int(items.loc[i, "item_id"]))
                if k not in done:
                    todo.append((label, prompt, temp, run, order_run, i))
    print(f"calls to make: {len(todo)}")
    if todo and client is None:
        print("No API key found (OPENROUTER_API_KEY or OPENROUTER). Analysing the cache as it is.")
        return
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda t: rate_item(client, key, *t), todo))


# ---------------------------------------------------------------- analysis helpers
def ratings_array(ok, label, prompt, temp, runs):
    """runs x items x constructs array of ratings; NaN where no valid response exists."""
    arr = np.full((len(runs), len(items), len(constructs)), np.nan)
    for a, run in enumerate(runs):
        for i, item_id in enumerate(items["item_id"]):
            r = ok.get((MODELS[label]["id"], prompt, temp, run, int(item_id)))
            if r:
                arr[a, i] = [r["ratings"][c] for c in constructs]
    return arr


target = np.array([constructs.index(c) for c in items["construct"]])
other_mask = np.ones((len(items), len(constructs)), bool)
other_mask[np.arange(len(items)), target] = False


def content_validity_indices(mean_ratings):
    """Item-level indices from a 50 x 5 table of mean ratings (rows = items, columns = definitions)."""
    m = np.asarray(mean_ratings, float)
    intended = m[np.arange(len(items)), target]
    others = m[other_mask].reshape(len(items), -1)
    out = items[["item_id", "item", "construct", "keying"]].copy()
    top = np.isclose(m, np.nanmax(m, axis=1, keepdims=True))            # definitions sharing the highest mean
    out["assigned"] = ["/".join(c for c, t in zip(constructs, row) if t) for row in top]   # a tie lists every tied definition
    out["correct"] = out["assigned"] == out["construct"]                 # so a tie is never counted as correct
    out["correspondence"] = (intended - 1) / (ANCHORS - 1)               # intended rating rescaled to 0-1
    out["distinctiveness"] = (intended - others.mean(axis=1)) / (ANCHORS - 1)   # intended minus mean of the other four
    out["margin"] = (intended - others.max(axis=1)) / (ANCHORS - 1)      # intended minus the strongest competitor
    out["htc"] = intended / ANCHORS                                      # Colquitt et al. (2019)
    out["htd"] = (intended[:, None] - others).mean(axis=1) / (ANCHORS - 1)
    return out


def colquitt_label(value, index):
    """Overall evaluation criteria from Table 5 of Colquitt et al. (2019), normed on naive human judges."""
    v = round(float(value), 2)
    cuts = {"htc": [(.91, "very strong"), (.87, "strong"), (.84, "moderate"), (.60, "weak")],
            "htd": [(.35, "very strong"), (.27, "strong"), (.18, "moderate"), (.04, "weak")]}[index]
    for cut, name in cuts:
        if v >= cut:
            return name
    return "lack of"


def icc2(x):
    """ICC(2,1) and ICC(2,k): two-way random effects, absolute agreement. x = targets x raters, no missing values."""
    n, k = x.shape
    grand = x.mean()
    msr = k * ((x.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    single = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    average = (msr - mse) / (msr + (msc - mse) / n)
    return single, average


def mean_pairwise_r(x):
    """Mean Pearson correlation between all pairs of columns of x (targets x runs)."""
    rs = [np.corrcoef(x[:, a], x[:, b])[0, 1] for a, b in itertools.combinations(range(x.shape[1]), 2)]
    return float(np.nanmean(rs))


def fmt(x, d=2):
    return f"{x:.{d}f}"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="5 items x 1 run per model, report cost, stop")
    ap.add_argument("--no-api", action="store_true", help="analyse cached responses only")
    args = ap.parse_args()

    client, key = (None, None) if args.no_api else get_client()

    # ---- 1. the prompt
    print("=" * 30, "SYSTEM MESSAGE (main prompt)")
    print(SYSTEM["guided"])
    print("=" * 30, "USER MESSAGE (item 1, run 1)")
    print(user_message(0, definition_order(1, 1)))

    # ---- 2. pilot
    if args.pilot:
        collect(client, key, n_items=5, pilot=True)
        recs = [r for r in load_cache() if r["prompt"] == "guided" and r["run"] == 1
                and r["temperature"] in ("1", "default") and r["item_id"] <= 5]
        pilot = pd.DataFrame(recs)
        print("\nPILOT: 5 items, 1 run per model")
        summ = pilot.groupby("model").agg(calls=("status", "size"), ok=("status", lambda s: (s == "ok").sum()),
                                          prompt_tokens=("prompt_tokens", "mean"), completion_tokens=("completion_tokens", "mean"),
                                          reasoning_tokens=("reasoning_tokens", "mean"), cost_per_call=("cost_usd", "mean"))
        n_planned = {MODELS[l]["id"]: len(plan_for(l)) * len(items) for l in MODELS}
        summ["planned_calls"] = summ.index.map(n_planned)
        summ["projected_cost_usd"] = summ["cost_per_call"] * summ["planned_calls"]
        print(summ.round(5).to_string())
        print(f"projected total cost: ${summ['projected_cost_usd'].sum():.2f}")
        for r in recs[:1]:
            print("\nraw response:", repr(r.get("raw")))
        return

    # ---- 3. collect
    if not args.no_api:
        collect(client, key)
    cache = load_cache()
    ok = {key_of(r): r for r in cache if r["status"] == "ok"}
    log = pd.DataFrame(cache)

    first = ok.get((MODELS["gpt-6-luna"]["id"], "guided", "default", 1, 1))
    print("=" * 30, "RAW RESPONSE (item 1, run 1, first model)")
    print(repr(first["raw"]) if first else "not in cache")
    print("parsed:", first["ratings"] if first else None)

    print("\n" + "=" * 30, "CALL LOG")
    print(f"date of calls (UTC): {log['time_utc'].min()} to {log['time_utc'].max()}")
    summ = log.groupby("model").agg(attempts=("status", "size"), ok=("status", lambda s: (s == "ok").sum()),
                                    invalid=("status", lambda s: (s == "invalid").sum()),
                                    error=("status", lambda s: (s == "error").sum()),
                                    prompt_tokens=("prompt_tokens", "sum"), completion_tokens=("completion_tokens", "sum"),
                                    reasoning_tokens=("reasoning_tokens", "sum"), cost_usd=("cost_usd", "sum"))
    planned = {MODELS[l]["id"]: len(plan_for(l)) * len(items) for l in MODELS}
    summ.insert(0, "planned", summ.index.map(planned))
    summ["missing"] = [planned[m] - sum(1 for k in ok if k[0] == m) for m in summ.index]
    print(summ.round(4).to_string())
    print(f"total attempts: {len(log)}   valid ratings: {len(ok)}   total cost: ${log['cost_usd'].sum():.2f}")
    print("model IDs returned by the API:", sorted(log["returned_model"].dropna().unique()))
    print("providers that served the calls:")
    print(log[log["status"] == "ok"].groupby(["model", "provider"]).size().to_string())
    good = log[log["status"] == "ok"]
    bare = good["raw"].str.strip().str.startswith("{") & good["raw"].str.strip().str.endswith("}")
    print(f"valid responses that were a bare JSON object: {bare.sum()} of {len(good)}")
    print(pd.DataFrame({"bare_json": bare.groupby(good["model"]).sum(), "wrapped_in_other_text": (~bare).groupby(good["model"]).sum()}).to_string())
    if (~bare).any():
        print("example of a wrapped response:", repr(good.loc[~bare, "raw"].iloc[0]))
    print("parser check on malformed input:")
    for text in ['{"Extraversion": 7}', '{"Extraversion": 8, "Agreeableness": 1, "Conscientiousness": 1, "Neuroticism": 1, "Openness": 1}',
                 "I would rate this item a 6 for Extraversion.", None]:
        try:
            parse_ratings(text)
        except ValueError as e:
            print(f"  {text!r:60.60} -> {e}")
    bad = log[log["status"] != "ok"]
    if len(bad):
        print("attempts that failed:")
        print(bad.groupby(["model", "status", "problem"]).size().to_string())
        for _, r in bad[bad["status"] == "invalid"].head(3).iterrows():
            print("  example of an invalid response:", repr(str(r["raw"])[:200]))

    # ---- 4. indices per model
    runs = list(range(1, N_RUNS + 1))
    R, res, rows = {}, {}, []
    for label in MODELS:
        t_main = "1" if MODELS[label]["temperature"] else "default"
        R[label] = ratings_array(ok, label, "guided", t_main, runs)
        res[label] = content_validity_indices(np.nanmean(R[label], axis=0))
        rows.append(res[label].assign(method="llm_as_a_judge", model=MODELS[label]["id"]))

    print("\n" + "=" * 30, f"ITEM-LEVEL EXAMPLE: mean ratings over {N_RUNS} runs, first model, first 5 items")
    label0 = list(MODELS)[0]
    ex = pd.DataFrame(np.nanmean(R[label0], axis=0), columns=constructs).round(1)
    ex.insert(0, "item", items["item"])
    print(ex.head().to_string(index=False))
    print(res[label0][["item", "construct", "assigned", "correct", "correspondence", "distinctiveness", "margin", "htc", "htd"]]
          .head().round(2).to_string(index=False))

    print("\n" + "=" * 30, "SCALE-LEVEL RESULTS PER MODEL (main prompt)")
    for label in MODELS:
        r = res[label]
        ties = r["assigned"].str.contains("/").sum()
        print(f"\n--- {MODELS[label]['id']}")
        print(f"accuracy = {r['correct'].mean():.2f} (chance = .20); items with a tie for the highest mean rating: {ties}")
        by = r.groupby("construct")[["correct", "correspondence", "distinctiveness", "margin", "htc", "htd"]].mean()
        by.loc["All 50 items"] = r[["correct", "correspondence", "distinctiveness", "margin", "htc", "htd"]].mean()
        print(by.round(2).to_string())
        print(r.groupby("keying")[["correct", "correspondence", "distinctiveness", "margin", "htc", "htd"]].mean().round(2).to_string())

    print("\n" + "=" * 30, "COLQUITT ET AL. (2019) OVERALL CRITERIA APPLIED TO SCALE-LEVEL htc AND htd")
    bench = []
    for label in MODELS:
        by = res[label].groupby("construct")[["htc", "htd"]].mean()
        for c in constructs:
            bench.append({"model": label, "construct": c, "htc": round(by.loc[c, "htc"], 2), "htc_label": colquitt_label(by.loc[c, "htc"], "htc"),
                          "htd": round(by.loc[c, "htd"], 2), "htd_label": colquitt_label(by.loc[c, "htd"], "htd")})
    print(pd.DataFrame(bench).to_string(index=False))

    print("\n" + "=" * 30, "HOW THE RATING SCALE WAS USED (percent of ratings at each scale point, main prompt)")
    use = []
    for label in MODELS:
        x = R[label]
        tm = np.broadcast_to(~other_mask, x.shape)
        for name, vals in [("intended", x[tm]), ("other four", x[~tm])]:
            vals = vals[~np.isnan(vals)]
            row = {"model": label, "definition": name, "mean": round(vals.mean(), 2)}
            row.update({str(p): round(100 * (vals == p).mean(), 1) for p in range(1, ANCHORS + 1)})
            use.append(row)
    print(pd.DataFrame(use).to_string(index=False))

    print("\n" + "=" * 30, "ITEMS TO REVIEW")
    for label in MODELS:
        r = res[label]
        print(f"\n--- {MODELS[label]['id']}: items not assigned to the intended construct")
        wrong = r.loc[~r["correct"], ["item", "construct", "keying", "assigned", "correspondence", "margin"]]
        print(wrong.round(2).to_string(index=False) if len(wrong) else "none")
        print("five smallest margins:")
        print(r.nsmallest(5, "margin")[["item", "construct", "keying", "assigned", "correspondence", "margin"]].round(2).to_string(index=False))

    # ---- 5. negatively keyed items: with and without the reverse-wording paragraph
    print("\n" + "=" * 30, "NEGATIVELY KEYED ITEMS: PROMPT WITH AND WITHOUT THE REVERSE-WORDING PARAGRAPH")
    print("(one run each, same model, same definition order; 'guided' is run 1 of the main prompt)")
    kb, item_cmp = [], items[["item", "construct", "keying"]].copy()
    for label in MODELS:
        t_main = "1" if MODELS[label]["temperature"] else "default"
        for prompt in ("guided", "unguided"):
            one = ratings_array(ok, label, prompt, t_main, [1])[0]
            r1 = content_validity_indices(one)
            r1["intended_rating"] = one[np.arange(len(items)), target]
            item_cmp[f"{label}|{prompt}"] = r1["intended_rating"]
            for keying, g in r1.groupby("keying"):
                kb.append({"model": label, "prompt": prompt, "keying": keying, "n": len(g),
                           "mean_intended_rating": g["intended_rating"].mean(), "htc": g["htc"].mean(), "htd": g["htd"].mean(),
                           "accuracy": g["correct"].mean(), "ties": g["assigned"].str.contains("/").sum()})
    print(pd.DataFrame(kb).round(2).to_string(index=False))
    neg = item_cmp[item_cmp["keying"] == -1].drop(columns="keying")
    neg.columns = [c.replace("guided", "g").replace("ung", "u") if "|" in c else c for c in neg.columns]
    print("\nrating on the intended definition, every negatively keyed item (g = guided, u = unguided):")
    print(neg.to_string(index=False))

    # ---- 6. reliability and sensitivity
    print("\n" + "=" * 30, f"RUN-TO-RUN CONSISTENCY WITHIN A MODEL ({N_RUNS} runs)")
    rel = []
    for label in MODELS:
        x = R[label]                                              # runs x items x constructs
        complete = ~np.isnan(x).any(axis=(0, 2))                 # items with all runs present
        cells = x[:, complete].reshape(x.shape[0], -1).T          # (items*definitions) x runs
        intended = x[:, np.arange(len(items)), target][:, complete].T   # items x runs
        dist = np.stack([content_validity_indices(x[a])["distinctiveness"].values for a in range(x.shape[0])], axis=1)[complete]
        i1, ik = icc2(cells)
        t1, tk = icc2(intended)
        d1, dk = icc2(dist)
        rel.append({"model": label, "items_complete": int(complete.sum()),
                    "mean_SD_all_cells": cells.std(axis=1, ddof=1).mean(), "mean_SD_intended": intended.std(axis=1, ddof=1).mean(),
                    "pct_cells_identical": 100 * (cells.max(1) == cells.min(1)).mean(),
                    "pct_intended_identical": 100 * (intended.max(1) == intended.min(1)).mean(),
                    "ICC1_all_cells": i1, "ICCk_all_cells": ik, "r_runs_all_cells": mean_pairwise_r(cells),
                    "ICC1_intended": t1, "ICCk_intended": tk, "r_runs_intended": mean_pairwise_r(intended),
                    "ICC1_distinct": d1, "ICCk_distinct": dk, "r_runs_distinct": mean_pairwise_r(dist)})
    print(pd.DataFrame(rel).set_index("model").T.round(2).to_string())

    print("\n" + "=" * 30, "AGREEMENT BETWEEN MODELS (Pearson r across the 50 items; all cells = 250 item-definition means)")
    agr = []
    for a, b in itertools.combinations(MODELS, 2):
        ma, mb = np.nanmean(R[a], axis=0), np.nanmean(R[b], axis=0)
        agr.append({"pair": f"{a} vs {b}",
                    "r_intended_rating": np.corrcoef(res[a]["correspondence"], res[b]["correspondence"])[0, 1],
                    "r_distinctiveness": np.corrcoef(res[a]["distinctiveness"], res[b]["distinctiveness"])[0, 1],
                    "r_margin": np.corrcoef(res[a]["margin"], res[b]["margin"])[0, 1],
                    "r_all_cells": np.corrcoef(ma.ravel(), mb.ravel())[0, 1],
                    "mean_abs_diff_intended": np.abs(ma[~other_mask] - mb[~other_mask]).mean(),
                    "same_assigned": (res[a]["assigned"] == res[b]["assigned"]).mean()})
    print(pd.DataFrame(agr).round(2).to_string(index=False))
    print("SD across items of the mean intended rating (1-7 scale):",
          {l: round(float(np.nanmean(R[l], axis=0)[~other_mask].std(ddof=1)), 2) for l in MODELS})

    print("\n" + "=" * 30, f"HOW MANY RUNS? Every subset of k runs compared with all {N_RUNS} runs")
    stab = []
    for label in MODELS:
        x = R[label]
        full = res[label]
        full_int = np.nanmean(x, axis=0)[~other_mask]
        for k in [1, 2, 3, 5, N_RUNS]:
            subs = list(itertools.combinations(range(N_RUNS), k))
            mad, rd, acc, htc, htd, flips = [], [], [], [], [], []
            for s in subs:
                rs = content_validity_indices(np.nanmean(x[list(s)], axis=0))
                mad.append(np.abs(np.nanmean(x[list(s)], axis=0)[~other_mask] - full_int).mean())
                rd.append(np.corrcoef(rs["distinctiveness"], full["distinctiveness"])[0, 1])
                acc.append(rs["correct"].mean()); htc.append(rs["htc"].mean()); htd.append(rs["htd"].mean())
                flips.append((rs["correct"] != full["correct"]).sum())
            stab.append({"model": label, "k": k, "subsets": len(subs), "mean_abs_dev_intended": np.mean(mad),
                         "r_distinct_mean": np.mean(rd), "r_distinct_min": np.min(rd),
                         "accuracy_min": np.min(acc), "accuracy_max": np.max(acc),
                         "htc_min": np.min(htc), "htc_max": np.max(htc), "htd_min": np.min(htd), "htd_max": np.max(htd),
                         "decisions_changed_mean": np.mean(flips), "decisions_changed_max": np.max(flips)})
    print(pd.DataFrame(stab).round(3).to_string(index=False))

    print("\n" + "=" * 30, "TEMPERATURE 0 VERSUS TEMPERATURE 1 (models that accept a temperature setting)")
    for label in MODELS:
        if not MODELS[label]["temperature"]:
            print(f"{MODELS[label]['id']}: temperature cannot be set; no comparison possible")
            continue
        x0 = ratings_array(ok, label, "guided", "0", list(range(1, N_T0 + 1)))
        x1 = R[label]
        same = (x0[0] == x0[1])
        print(f"--- {MODELS[label]['id']}")
        print(f"two temperature-0 runs, identical prompts: {100 * same.mean():.1f}% of the 250 ratings identical; "
              f"{100 * same.all(axis=1).mean():.0f}% of items identical on all five ratings; "
              f"largest difference = {np.nanmax(np.abs(x0[0] - x0[1])):.0f} scale points")
        prov = {(k[3], k[4]): r["provider"] for k, r in ok.items() if k[0] == MODELS[label]["id"] and k[2] == "0"}
        same_prov = np.array([prov.get((1, int(i))) == prov.get((2, int(i))) for i in items["item_id"]])
        for name, m in [("same provider in both runs", same_prov), ("different providers", ~same_prov)]:
            if m.any():
                print(f"  {name}: {m.sum()} items, {100 * same[m].mean():.1f}% of ratings identical")
        d1 = (x1[0] == x1[1])
        print(f"for comparison, temperature-1 runs 1 and 2 (different definition orders): {100 * d1.mean():.1f}% of the 250 ratings identical")
        tt = []
        for name, arr in [("temperature 0, run 1", x0[0]), ("temperature 0, run 2", x0[1])] + \
                         [(f"temperature 1, run {a + 1}", x1[a]) for a in range(3)] + \
                         [(f"temperature 1, mean of {N_RUNS} runs", np.nanmean(x1, axis=0))]:
            r = content_validity_indices(arr)
            tt.append({"ratings": name, "accuracy": r["correct"].mean(), "ties": r["assigned"].str.contains("/").sum(),
                       "htc": r["htc"].mean(), "htd": r["htd"].mean(),
                       "mean_abs_diff_from_T1_mean": np.abs(arr - np.nanmean(x1, axis=0)).mean(),
                       "r_distinct_with_T1_mean": np.corrcoef(r["distinctiveness"], res[label]["distinctiveness"])[0, 1]})
        print(pd.DataFrame(tt).round(3).to_string(index=False))

    # ---- 7. save
    out = pd.concat(rows, ignore_index=True)
    out = out[["item_id", "item", "construct", "keying", "assigned", "correct", "correspondence", "distinctiveness",
               "margin", "htc", "htd", "method", "model"]]
    out.to_csv(OUT, index=False)
    print(f"\nsaved {OUT}: {out.shape[0]} rows x {out.shape[1]} columns")


if __name__ == "__main__":
    main()
