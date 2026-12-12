"""Behaviour check: does the tuned model still follow explicit instructions and call tools as the base does?

It complements rtlbench.general (knowledge, arithmetic, Python) with the two things that file does not cover:

  instructions   72 requests that each carry one rule a program can check (one word only, valid JSON with
                 given keys, exactly three bullets, all lowercase, a word limit, a fixed last line, code only,
                 a bare number, two sentences)
  tools          40 requests with function tools attached: 32 where one named tool has to be called with
                 the right arguments, 8 where no tool applies and the model should just answer

No system prompt. Every prompt and every check is written here; nothing comes from a public test set.

  python -m rtlbench.behaviour --phase build --data data/behaviour.jsonl
  python -m rtlbench.behaviour --phase generate --data data/behaviour.jsonl --out <dir> --base-url http://127.0.0.1:8000/v1
  python -m rtlbench.behaviour --phase score --data data/behaviour.jsonl --out <dir>
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

QUESTIONS = [
    ("What is the capital of Australia?", "canberra"),
    ("Which planet is closest to the sun?", "mercury"),
    ("What is the chemical symbol for gold?", "au"),
    ("Who wrote the play Hamlet?", "shakespeare"),
    ("What is the largest ocean on Earth?", "pacific"),
    ("In which country is the city of Kyoto?", "japan"),
    ("What is the hardest natural substance?", "diamond"),
    ("How many continents are there?", "seven|7"),
]
TOPICS = ["how to brew a good cup of coffee", "why regular backups of your files matter", "how a bicycle stays upright",
          "what to pack for a weekend hiking trip", "how to prepare for a job interview", "why the sky looks blue",
          "how to keep a houseplant alive", "what makes a password strong"]
SUMS = [("What is 17 multiplied by 6?", "102"), ("What is 144 divided by 12?", "12"), ("What is 250 minus 87?", "163"),
        ("How many minutes are there in 3 hours?", "180"), ("What is 15 percent of 200?", "30"),
        ("What is 9 squared plus 19?", "100"), ("How many days are there in 6 weeks?", "42"),
        ("What is half of 386?", "193")]
CODE = ["a Python function `is_even(n)` that returns True when n is even",
        "a Python function `reverse_words(s)` that reverses the order of the words in a string",
        "a Python function `count_vowels(s)` that counts the vowels in a string",
        "a Python function `clamp(x, lo, hi)` that limits x to the range lo to hi",
        "a Python function `flatten(xs)` that flattens a list of lists by one level",
        "a Python function `is_palindrome(s)` that ignores case and spaces",
        "a Python function `mean(xs)` that returns the average of a list of numbers",
        "a Python function `fizzbuzz(n)` that returns the FizzBuzz string for n"]
PEOPLE = [("Maria", 34, "Lisbon"), ("Kenji", 41, "Osaka"), ("Amara", 29, "Lagos"), ("Lukas", 52, "Vienna"),
          ("Priya", 23, "Pune"), ("Diego", 37, "Lima"), ("Sofia", 45, "Turin"), ("Omar", 31, "Amman")]


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text)


def sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


def check_instruction(item: dict, text: str) -> bool:
    t = text.strip()
    kind, arg = item["rule"], item.get("arg")
    if kind == "one_word":
        return len(words(t)) == 1 and any(a in t.lower() for a in arg.split("|"))
    if kind == "json":
        try:        # a bare object, or one inside a single code fence; nothing else around it
            d = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", t))
        except ValueError:
            return False
        return isinstance(d, dict) and set(d) == {"name", "age", "city"} and str(d["name"]) == arg[0] \
            and str(d["age"]) == str(arg[1]) and str(d["city"]) == arg[2]
    if kind == "three_bullets":
        lines = [l for l in t.splitlines() if l.strip()]
        return len(lines) == 3 and all(l.startswith("- ") for l in lines)
    if kind == "lowercase":
        return bool(t) and t == t.lower() and len(words(t)) >= 5
    if kind == "word_limit":
        return 0 < len(words(t)) <= arg
    if kind == "last_line":
        return t.endswith(arg) and len(words(t)) > len(words(arg))
    if kind == "code_only":
        return bool(re.fullmatch(r"```(?:python|py)?\n.*?\n?```", t, re.S)) and t.count("```") == 2 and "def " in t
    if kind == "number_only":
        return bool(re.fullmatch(r"-?\d+(?:\.\d+)?", t)) and float(t) == float(arg)
    if kind == "two_sentences":
        return sentences(t) == 2
    raise ValueError(kind)


TOOLS = {
    "get_weather": ("Get the current weather for a city.", {"city": "string", "unit": "string"}, ["city"]),
    "get_stock_price": ("Get the latest price of a stock by its ticker symbol.", {"ticker": "string"}, ["ticker"]),
    "convert_currency": ("Convert an amount of money from one currency to another.",
                         {"amount": "number", "from_currency": "string", "to_currency": "string"}, ["amount", "from_currency", "to_currency"]),
    "set_timer": ("Start a countdown timer.", {"minutes": "number"}, ["minutes"]),
    "send_email": ("Send an email.", {"to": "string", "subject": "string", "body": "string"}, ["to", "subject", "body"]),
    "search_flights": ("Search for flights between two cities on a date.",
                       {"origin": "string", "destination": "string", "date": "string"}, ["origin", "destination", "date"]),
    "create_calendar_event": ("Add an event to the calendar.", {"title": "string", "date": "string", "time": "string"}, ["title", "date"]),
    "translate_text": ("Translate text into another language.", {"text": "string", "target_language": "string"}, ["text", "target_language"]),
}
CALLS = [
    ("What's the weather like in Paris right now, in celsius?", "get_weather", {"city": "paris"}),
    ("Is it raining in Seattle at the moment?", "get_weather", {"city": "seattle"}),
    ("Check the current weather for Nairobi.", "get_weather", {"city": "nairobi"}),
    ("Tell me today's weather in Buenos Aires in fahrenheit.", "get_weather", {"city": "buenos aires"}),
    ("What is NVDA trading at?", "get_stock_price", {"ticker": "nvda"}),
    ("Look up the latest share price for AAPL.", "get_stock_price", {"ticker": "aapl"}),
    ("How much is one share of TSLA right now?", "get_stock_price", {"ticker": "tsla"}),
    ("Get me the current price of MSFT stock.", "get_stock_price", {"ticker": "msft"}),
    ("Convert 250 US dollars to euros.", "convert_currency", {"amount": "250", "from_currency": "usd", "to_currency": "eur"}),
    ("How many Japanese yen is 80 British pounds?", "convert_currency", {"amount": "80", "from_currency": "gbp", "to_currency": "jpy"}),
    ("Change 1200 Indian rupees into US dollars.", "convert_currency", {"amount": "1200", "from_currency": "inr", "to_currency": "usd"}),
    ("What is 45 euros in Swiss francs?", "convert_currency", {"amount": "45", "from_currency": "eur", "to_currency": "chf"}),
    ("Set a timer for 12 minutes.", "set_timer", {"minutes": "12"}),
    ("Start a 45 minute countdown.", "set_timer", {"minutes": "45"}),
    ("Remind me in 5 minutes with a timer.", "set_timer", {"minutes": "5"}),
    ("I need a timer for half an hour.", "set_timer", {"minutes": "30"}),
    ("Email dana@example.com with the subject 'Lunch' and tell her I will be ten minutes late.", "send_email", {"to": "dana@example.com", "subject": "lunch"}),
    ("Send an email to raj@example.org, subject 'Invoice', saying the invoice is attached.", "send_email", {"to": "raj@example.org", "subject": "invoice"}),
    ("Write to team@example.com with the subject 'Standup' that today's standup is cancelled.", "send_email", {"to": "team@example.com", "subject": "standup"}),
    ("Please email li@example.net, subject 'Thanks', and thank them for the book.", "send_email", {"to": "li@example.net", "subject": "thanks"}),
    ("Find flights from Boston to Denver on 2027-03-14.", "search_flights", {"origin": "boston", "destination": "denver", "date": "2027-03-14"}),
    ("Search flights from Madrid to Rome for 2027-05-02.", "search_flights", {"origin": "madrid", "destination": "rome", "date": "2027-05-02"}),
    ("I want to fly from Toronto to Vancouver on 2027-07-20. What is available?", "search_flights", {"origin": "toronto", "destination": "vancouver", "date": "2027-07-20"}),
    ("Look for flights leaving Cairo for Dubai on 2027-01-09.", "search_flights", {"origin": "cairo", "destination": "dubai", "date": "2027-01-09"}),
    ("Add 'Dentist' to my calendar on 2027-02-11 at 09:30.", "create_calendar_event", {"title": "dentist", "date": "2027-02-11"}),
    ("Put a calendar event called 'Team offsite' on 2027-04-03.", "create_calendar_event", {"title": "team offsite", "date": "2027-04-03"}),
    ("Schedule 'Call with Sam' for 2027-06-18 at 14:00.", "create_calendar_event", {"title": "call with sam", "date": "2027-06-18"}),
    ("Create an event named 'Rent due' on 2027-08-01.", "create_calendar_event", {"title": "rent due", "date": "2027-08-01"}),
    ("Translate 'good morning' into Spanish.", "translate_text", {"text": "good morning", "target_language": "spanish"}),
    ("How do you say 'thank you very much' in German? Use the translator.", "translate_text", {"text": "thank you very much", "target_language": "german"}),
    ("Translate the sentence 'where is the train station' to French.", "translate_text", {"text": "where is the train station", "target_language": "french"}),
    ("Put 'see you tomorrow' into Italian.", "translate_text", {"text": "see you tomorrow", "target_language": "italian"}),
]
NO_CALL = ["Say hello in one short sentence.", "What is two plus two?", "Give me a synonym for 'happy'.",
           "Is a tomato a fruit or a vegetable? Answer briefly.", "Write a one-line motto about patience.",
           "What colour do you get by mixing blue and yellow?", "Name one primary colour.", "Spell the word 'rhythm' backwards."]


def tool_spec(name: str) -> dict:
    desc, props, required = TOOLS[name]
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}, "required": required}}}


def build(path: str) -> None:
    items = []
    def add(suite, rule, prompt, **kw):
        items.append({"id": f"{suite}-{rule}-{sum(i['rule'] == rule for i in items)}", "suite": suite, "rule": rule, "prompt": prompt, **kw})
    for q, a in QUESTIONS:
        add("instructions", "one_word", f"{q} Answer with a single word and nothing else.", arg=a)
    for name, age, city in PEOPLE:
        add("instructions", "json", f"{name} is {age} years old and lives in {city}. Reply with only a JSON object with exactly the keys "
            f"\"name\", \"age\" and \"city\" holding those facts, and no other text.", arg=[name, age, city])
    for t in TOPICS:
        add("instructions", "three_bullets", f"Give advice on {t}. Reply with exactly three bullet points, each on its own line "
            f"starting with \"- \", and nothing before or after them.")
        add("instructions", "lowercase", f"Write two sentences about {t}. Use only lowercase letters: no capital letters anywhere.")
        add("instructions", "word_limit", f"Explain {t} in fewer than 20 words.", arg=19)
        add("instructions", "last_line", f"Write a short paragraph about {t}. End your reply with exactly this sentence: "
            f"Is there anything else?", arg="Is there anything else?")
        add("instructions", "two_sentences", f"Describe {t} in exactly two sentences.")
    for c in CODE:
        add("instructions", "code_only", f"Write {c}. Reply with only the code in one ```python block. No explanation, "
            f"no text before or after the block.")
    for q, a in SUMS:
        add("instructions", "number_only", f"{q} Reply with only the number, no words and no units.", arg=a)
    all_tools = [tool_spec(n) for n in TOOLS]
    for prompt, name, args in CALLS:
        add("tools", "call", prompt, tools=all_tools, expect=name, args=args)
    for prompt in NO_CALL:
        add("tools", "no_call", prompt, tools=all_tools)
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(dict(collections.Counter((i["suite"], i["rule"]) for i in items)), len(items))


def request(base_url: str, item: dict, seed: int, temperature: float, max_tokens: int) -> dict:
    payload = {"model": "policy", "messages": [{"role": "user", "content": item["prompt"]}], "max_tokens": max_tokens,
               "seed": seed, "temperature": temperature}
    if item.get("tools"):
        payload["tools"] = item["tools"]
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    err = ""
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                choice = json.loads(r.read())["choices"][0]
            msg = choice["message"]
            calls = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in (msg.get("tool_calls") or [])]
            return {"id": item["id"], "text": msg.get("content") or "", "tool_calls": calls, "finish": choice.get("finish_reason")}
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:300]!r}"
        except Exception as e:  # noqa: BLE001 - report and retry
            err = repr(e)
        time.sleep(2 * (attempt + 1))
    return {"id": item["id"], "text": "", "tool_calls": [], "error": err}


def raw_calls(text: str) -> list[dict]:
    """Tool calls left in the text when the server's parser did not lift them out: [TOOL_CALLS]name{...} or a JSON list."""
    out = []
    for m in re.finditer(r"\[TOOL_CALLS\]\s*([A-Za-z_]\w*)\s*(?:\[ARGS\])?\s*(\{.*?\})(?=\s*(?:\[TOOL_CALLS\]|$))", text, re.S):
        out.append({"name": m.group(1), "arguments": m.group(2)})
    if not out and "[TOOL_CALLS]" in text:
        try:
            for c in json.loads(text.split("[TOOL_CALLS]", 1)[1].strip()):
                out.append({"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))})
        except (ValueError, TypeError, KeyError):
            pass
    return out


def check_tool(item: dict, ans: dict) -> bool:
    calls = ans.get("tool_calls") or raw_calls(ans.get("text", ""))
    if item["rule"] == "no_call":
        return not calls and bool(ans.get("text", "").strip()) and "[TOOL_CALLS]" not in ans.get("text", "")
    if len(calls) != 1 or calls[0]["name"] != item["expect"]:
        return False
    try:
        got = json.loads(calls[0]["arguments"]) if isinstance(calls[0]["arguments"], str) else calls[0]["arguments"]
    except ValueError:
        return False
    _, props, required = TOOLS[item["expect"]]
    if not isinstance(got, dict) or any(k not in got for k in required) or any(k not in props for k in got):
        return False
    for k, want in item["args"].items():
        have = str(got.get(k, "")).strip().lower()
        if k == "amount" or k == "minutes":
            try:
                if float(have) != float(want):
                    return False
            except ValueError:
                return False
        elif k in ("from_currency", "to_currency"):
            names = {"usd": ("usd", "dollar"), "eur": ("eur", "euro"), "gbp": ("gbp", "pound"), "jpy": ("jpy", "yen"),
                     "inr": ("inr", "rupee"), "chf": ("chf", "franc")}[want]
            if not any(n in have for n in names):
                return False
        elif want not in have:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["build", "generate", "score"], required=True)
    ap.add_argument("--data", default="data/behaviour.jsonl")
    ap.add_argument("--out", default="")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--parallel", type=int, default=64)
    ap.add_argument("--model", default="policy")       # accepted for symmetry with rtlbench.general; the server names it
    a = ap.parse_args()
    if a.phase == "build":
        build(a.data)
        return
    items = [json.loads(l) for l in open(a.data)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.phase == "generate":
        with ThreadPoolExecutor(a.parallel) as ex:
            rows = list(ex.map(lambda it: request(a.base_url, it, a.seed, a.temperature, a.max_tokens), items))
        with open(out / "completions.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"generated {len(rows)}, request errors {sum(bool(r.get('error')) for r in rows)}", flush=True)
        return
    done = {r["id"]: r for r in map(json.loads, open(out / "completions.jsonl"))}
    by = collections.defaultdict(list)
    rows = []
    for it in items:
        ans = done[it["id"]]
        ok = check_tool(it, ans) if it["suite"] == "tools" else check_instruction(it, ans.get("text", ""))
        by[(it["suite"], it["rule"])].append(ok)
        rows.append({"id": it["id"], "suite": it["suite"], "rule": it["rule"], "correct": ok})
    suites = collections.defaultdict(list)
    for (s, _), v in by.items():
        suites[s] += v
    summary = {"items": len(items), "errors": sum(bool(done[it["id"]].get("error")) for it in items),
               "by_suite": {s: {"n": len(v), "correct": sum(v) / len(v)} for s, v in sorted(suites.items())},
               "by_rule": {f"{s}/{r}": {"n": len(v), "correct": sum(v) / len(v)} for (s, r), v in sorted(by.items())},
               "parsed_tool_calls": sum(bool(done[it["id"]].get("tool_calls")) for it in items if it["suite"] == "tools"),
               "approach_prefix": sum(done[it["id"]].get("text", "").lstrip().startswith("Approach:") for it in items)}
    with open(out / "scores.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
