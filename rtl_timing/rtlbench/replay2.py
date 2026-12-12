"""Second replay set: the base model's own answers to the kinds of request the first set did not cover.

The first replay set (rtlbench.replay) tied the timing task's short `Approach:` answer to that task for
ordinary questions. The behaviour check (rtlbench.behaviour) showed two habits it did not reach: an
`Approach:` line on coding requests that ask for code only, and repeated tool calls. This set adds the base
model's own answers to coding requests, tool-calling requests and requests with an explicit rule. Every
prompt is written here; none is a prompt, a tool or a topic of the behaviour check.

  python -m rtlbench.replay2 --phase prompts --out data/replay2_prompts.jsonl
  # sample the base model: python -m rtlbench.behaviour --phase generate --data data/replay2_prompts.jsonl --out <dir> ...
  python -m rtlbench.replay2 --phase rows --prompts data/replay2_prompts.jsonl --answers <dir>/completions.jsonl \
      --base data/m4/sft_written.jsonl --out data/m5/sft_written.jsonl

An answer is kept only if it does what its request asked: one call to the right tool with its required
arguments, code alone where code alone was asked for, the stated rule obeyed.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re

from . import behaviour

FUNCS = [
    "returns the factorial of n", "checks whether a number is prime", "returns the greatest common divisor of two integers",
    "returns the nth Fibonacci number", "returns the sum of the digits of an integer", "capitalizes the first letter of each word in a string",
    "removes duplicates from a list while keeping the original order", "merges two sorted lists into one sorted list",
    "does a binary search on a sorted list and returns the index or -1", "counts how often each word appears in a string",
    "converts a temperature from Celsius to Fahrenheit", "checks whether a year is a leap year",
    "splits a list into chunks of a given size", "rotates a list to the right by k positions", "transposes a matrix given as a list of lists",
    "returns the second largest number in a list", "checks whether two strings are anagrams", "applies a Caesar cipher with a given shift",
    "run-length encodes a string", "checks whether the brackets in a string are balanced", "converts a hex colour string to an RGB tuple",
    "returns the median of a list of numbers", "returns the most common element of a list", "returns the dot product of two vectors",
    "converts a snake_case name to camelCase", "truncates a string to n characters and adds an ellipsis",
    "returns the least common multiple of two integers", "sorts a list with bubble sort", "removes all punctuation from a string",
    "returns the longest word in a sentence", "builds a dictionary from a list of keys and a list of values",
    "swaps the keys and values of a dictionary", "returns the sum of the even numbers in a list",
    "returns the elements two lists have in common", "checks whether a list is sorted in ascending order",
    "multiplies two matrices given as lists of lists", "checks whether two closed intervals overlap",
    "converts a Roman numeral to an integer", "converts an integer to a Roman numeral", "returns the Hamming distance between two equal-length strings",
    "computes a moving average with a given window", "groups a list of words by their length",
    "parses a URL query string into a dictionary", "counts the lines, words and characters in a text",
    "returns all prime numbers below n", "checks whether a string is a valid IPv4 address", "returns the cumulative sum of a list",
    "finds the index of the first repeated character in a string", "pads a number with leading zeros to a given width",
    "returns the n largest numbers in a list",
]
CODE_ONLY = ["Write a {lang} function that {f}. Reply with only the code in one ```{fence} block. No explanation and no text before or after it.",
             "Give me just the code, nothing else: a {lang} function that {f}. Use a single ```{fence} block.",
             "I need a {lang} function that {f}. Output only one ```{fence} code block and no other text."]
CODE_PLAIN = ["Write a {lang} function that {f}.", "Can you show me a {lang} function that {f}?"]

TOOLS = {
    "get_time": ("Get the current time in a time zone.", {"timezone": "string"}, ["timezone"]),
    "book_table": ("Book a restaurant table.", {"restaurant": "string", "date": "string", "time": "string", "party_size": "number"}, ["restaurant", "date", "party_size"]),
    "play_song": ("Play a song.", {"title": "string", "artist": "string"}, ["title"]),
    "get_directions": ("Get directions between two places.", {"origin": "string", "destination": "string", "mode": "string"}, ["origin", "destination"]),
    "add_todo": ("Add a task to the to-do list.", {"task": "string", "due_date": "string"}, ["task"]),
    "convert_units": ("Convert a value between units of measurement.", {"value": "number", "from_unit": "string", "to_unit": "string"}, ["value", "from_unit", "to_unit"]),
    "define_word": ("Look up the definition of a word.", {"word": "string"}, ["word"]),
    "create_note": ("Save a note.", {"title": "string", "body": "string"}, ["title", "body"]),
    "order_ride": ("Order a ride.", {"pickup": "string", "dropoff": "string"}, ["pickup", "dropoff"]),
    "check_order_status": ("Check the status of an order.", {"order_id": "string"}, ["order_id"]),
    "find_recipes": ("Find recipes that use an ingredient.", {"ingredient": "string"}, ["ingredient"]),
    "get_news": ("Get the latest news on a topic.", {"topic": "string"}, ["topic"]),
    "calculate_tip": ("Work out a tip.", {"bill_amount": "number", "percent": "number"}, ["bill_amount", "percent"]),
    "track_package": ("Track a parcel.", {"tracking_number": "string"}, ["tracking_number"]),
    "set_thermostat": ("Set the thermostat temperature in degrees Celsius.", {"temperature": "number"}, ["temperature"]),
    "lookup_contact": ("Look up a contact's phone number.", {"name": "string"}, ["name"]),
}
CALLS = {
    "get_time": (["What time is it in {x}?", "Tell me the current time in {x}.", "Check the time in {x} for me."],
                 ["Tokyo", "New York", "Berlin", "Sydney", "Mumbai", "Sao Paulo", "Cairo", "Chicago", "Singapore", "Lagos"]),
    "book_table": (["Book a table for {n} at {x} on 2027-0{m}-1{n}.", "Reserve {x} for {n} people on 2027-0{m}-2{n}."],
                   ["Luigi's", "The Green Door", "Sakura House", "Casa Pepe", "Blue Lantern"]),
    "play_song": (["Play '{x}'.", "Put on the song '{x}'.", "I'd like to hear '{x}'."],
                  ["Clair de Lune", "Yesterday", "Take Five", "Imagine", "Hallelujah", "So What", "Bohemian Rhapsody", "Africa", "Respect", "Wonderwall"]),
    "get_directions": (["How do I get from {x} to {y}?", "Give me directions from {x} to {y}.", "Route me from {x} to {y} by car."],
                       [("the airport", "the city centre"), ("Union Station", "the stadium"), ("my hotel", "the museum"), ("Oxford", "Cambridge"), ("Brooklyn", "Queens")]),
    "add_todo": (["Add '{x}' to my to-do list.", "Put '{x}' on my list of things to do.", "Remind me to {x} by adding it to my tasks."],
                 ["buy milk", "renew my passport", "call the plumber", "water the plants", "book a dentist appointment", "pay the electricity bill", "send the report"]),
    "convert_units": (["Convert {n} {x} to {y}.", "How many {y} are {n} {x}?"],
                      [("kilometres", "miles"), ("pounds", "kilograms"), ("litres", "gallons"), ("inches", "centimetres"), ("ounces", "grams")]),
    "define_word": (["What does '{x}' mean? Look it up.", "Define the word '{x}'.", "Look up '{x}' in the dictionary."],
                    ["ephemeral", "ubiquitous", "candid", "meticulous", "resilient", "ambiguous", "pragmatic", "serene", "tenacious", "lucid"]),
    "create_note": (["Save a note titled '{x}' that says: {y}.", "Make a note called '{x}' with the text: {y}."],
                    [("Groceries", "eggs, bread and coffee"), ("Ideas", "try the new trail on Sunday"), ("Wifi", "the password is on the router"),
                     ("Gift", "a scarf for Mum"), ("Meeting", "ask about the budget")]),
    "order_ride": (["Get me a ride from {x} to {y}.", "Order a car from {x} to {y}."],
                   [("12 Elm Street", "the train station"), ("the office", "the airport"), ("home", "the cinema"), ("the hotel", "the conference centre"), ("the gym", "the library")]),
    "check_order_status": (["Where is my order {x}?", "Check the status of order {x}.", "Has order {x} shipped yet?"],
                           ["A1042", "B7731", "ZX-5580", "ORD-9917", "K20455", "M-3308", "77120", "P4-6621"]),
    "find_recipes": (["Find me recipes with {x}.", "What can I cook with {x}? Search for recipes.", "Look up some {x} recipes."],
                     ["chickpeas", "salmon", "aubergine", "mushrooms", "lentils", "pumpkin", "tofu", "spinach"]),
    "get_news": (["What's the latest news on {x}?", "Get me today's headlines about {x}.", "Any news about {x}?"],
                 ["renewable energy", "the space programme", "electric cars", "the football league", "interest rates", "wildfires", "chip manufacturing"]),
    "calculate_tip": (["Work out a {n}0 percent tip on a bill of {m}{n} dollars.", "What is a 1{n} percent tip on {m}8 dollars?"], ["x"]),
    "track_package": (["Track parcel {x}.", "Where is package {x} right now?", "Can you track {x} for me?"],
                      ["1Z999AA10123456784", "JD014600003SE", "9400111899223197428490", "RR123456785GB", "LX987654321CN", "TBA0612983455"]),
    "set_thermostat": (["Set the thermostat to {n}{m} degrees.", "Make it {n}{m} degrees in here."], ["x"]),
    "lookup_contact": (["What's {x}'s phone number?", "Find {x} in my contacts.", "Look up the number for {x}."],
                       ["Aisha Khan", "Tom Becker", "Yuki Tanaka", "Carlos Mendes", "Nora Lindqvist", "Ben Okafor", "Elena Rossi"]),
}
CHAT = ["Tell me a short joke.", "What is the opposite of 'generous'?", "Give me one tip for sleeping better.", "What is the plural of 'mouse'?",
        "Say good morning in a friendly way.", "What comes after Tuesday?", "Suggest a name for a goldfish.", "What is 7 times 8?",
        "Finish the saying: a stitch in time...", "Which is heavier, a kilogram of feathers or a kilogram of iron?",
        "Recommend a colour for a calm bedroom.", "What is the past tense of 'run'?", "Write a two-line poem about rain.",
        "Is the Moon a planet?", "Give me a word that rhymes with 'light'.", "How many sides does a hexagon have?",
        "What do bees make?", "Name a fruit that is yellow.", "What is the first letter of the alphabet?", "Wish me luck in one sentence.",
        "What sound does a cat make?", "Is water wet? Answer briefly.", "Name one ocean.", "What is ten minus four?"]
RULE_QUESTIONS = [("What is the capital of Canada?", "ottawa"), ("Which metal is liquid at room temperature?", "mercury"),
                  ("What is the largest planet in our solar system?", "jupiter"), ("Who painted the Mona Lisa?", "leonardo|vinci"),
                  ("What is the longest river in Africa?", "nile"), ("In which country are the pyramids of Giza?", "egypt"),
                  ("What is the chemical symbol for sodium?", "na"), ("How many legs does a spider have?", "eight|8")]
RULE_TOPICS = ["how to learn a new language", "why sleep matters", "how to start running", "what makes a good neighbour",
               "how to save money on groceries", "why trees are useful in cities", "how to give a short speech", "what to do on a rainy day"]
RULE_SUMS = [("What is 23 multiplied by 4?", "92"), ("What is 360 divided by 8?", "45"), ("What is 500 minus 136?", "364"),
             ("How many seconds are there in 4 minutes?", "240"), ("What is 20 percent of 150?", "30"), ("What is 12 squared?", "144"),
             ("How many hours are there in 3 days?", "72"), ("What is a third of 96?", "32")]
RULE_PEOPLE = [("Hana", 27, "Prague"), ("Mateo", 39, "Quito"), ("Ingrid", 58, "Bergen"), ("Tariq", 33, "Doha"),
               ("Wei", 46, "Chengdu"), ("Zola", 24, "Durban"), ("Pavel", 61, "Brno"), ("Lucia", 35, "Seville")]


def tool_spec(name: str) -> dict:
    desc, props, required = TOOLS[name]
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}, "required": required}}}


def prompts(out: str) -> None:
    rng = random.Random(20261211)
    items = []
    def add(suite, rule, prompt, **kw):
        items.append({"id": f"r2-{suite}-{len(items)}", "suite": suite, "rule": rule, "prompt": prompt, **kw})
    for i, f in enumerate(FUNCS):
        add("code", "code_only", CODE_ONLY[i % 3].format(lang="Python", fence="python", f=f))
        add("code", "plain", CODE_PLAIN[i % 2].format(lang="Python", f=f))
        if i % 2 == 0:
            add("code", "code_only", CODE_ONLY[(i + 1) % 3].format(lang="JavaScript", fence="javascript", f=f))
        if i % 2 == 1:
            add("code", "plain", CODE_PLAIN[(i + 1) % 2].format(lang="JavaScript", f=f))
    specs = [tool_spec(n) for n in TOOLS]
    for name, (templates, things) in CALLS.items():
        for k in range(10):
            x = things[k % len(things)]
            y = ""
            if isinstance(x, tuple):
                x, y = x
            text = templates[k % len(templates)].format(x=x, y=y, n=2 + k % 7, m=1 + k % 8)
            add("tools", "call", text, tools=rng.sample(specs, len(specs)), expect=name)
    for c in CHAT:
        add("tools", "no_call", c, tools=rng.sample(specs, len(specs)))
    for q, a in RULE_QUESTIONS:
        add("rules", "one_word", f"{q} Answer with a single word and nothing else.", arg=a)
    for name, age, city in RULE_PEOPLE:
        add("rules", "json", f"{name} is {age} years old and lives in {city}. Reply with only a JSON object with exactly the keys "
            f"\"name\", \"age\" and \"city\" holding those facts, and no other text.", arg=[name, age, city])
    for t in RULE_TOPICS:
        add("rules", "three_bullets", f"Give advice on {t}. Reply with exactly three bullet points, each on its own line starting with \"- \", and nothing before or after them.")
        add("rules", "lowercase", f"Write two sentences about {t}. Use only lowercase letters: no capital letters anywhere.")
        add("rules", "word_limit", f"Explain {t} in fewer than 20 words.", arg=19)
        add("rules", "last_line", f"Write a short paragraph about {t}. End your reply with exactly this sentence: Does that help?", arg="Does that help?")
        add("rules", "two_sentences", f"Describe {t} in exactly two sentences.")
    for q, a in RULE_SUMS:
        add("rules", "number_only", f"{q} Reply with only the number, no words and no units.", arg=a)
    probe = {json.loads(l)["prompt"] for l in open("data/behaviour.jsonl")} if __import__("os").path.exists("data/behaviour.jsonl") else set()
    assert not any(i["prompt"] in probe for i in items), "a replay prompt repeats a behaviour-check prompt"
    assert not (set(TOOLS) & set(behaviour.TOOLS)), "a replay tool repeats a behaviour-check tool"
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(dict(collections.Counter((i["suite"], i["rule"]) for i in items)), len(items))


def keep(item: dict, ans: dict) -> bool:
    text = (ans.get("text") or "").strip()
    calls = ans.get("tool_calls") or []
    if ans.get("error") or ans.get("finish") == "length" or len(text) > 5000:
        return False
    if item["suite"] == "tools":
        if item["rule"] == "no_call":
            return bool(text) and not calls and "[TOOL_CALLS]" not in text
        if len(calls) != 1 or calls[0]["name"] != item["expect"] or text:
            return False
        try:
            got = json.loads(calls[0]["arguments"])
        except ValueError:
            return False
        _, props, required = TOOLS[item["expect"]]
        return isinstance(got, dict) and all(k in got for k in required) and all(k in props for k in got)
    if item["suite"] == "code":
        if item["rule"] == "code_only":
            return bool(re.fullmatch(r"```\w*\n.*?\n?```", text, re.S)) and text.count("```") == 2
        return "```" in text
    return behaviour.check_instruction(item, text)


def message(role: str, content: str, calls: list | None = None) -> dict:
    return {"role": role, "content": content, "tool_calls": calls}          # the same keys in every message of the file


def rows(prompt_path: str, answers: str, base: str, out: str) -> None:
    qs = {json.loads(l)["id"]: json.loads(l) for l in open(prompt_path)}
    stats = collections.Counter()
    new = []
    for line in open(answers):
        a = json.loads(line)
        it = qs.get(a["id"])
        if it is None or not keep(it, a):
            stats[f"dropped:{it['suite'] if it else 'unknown'}"] += 1
            continue
        if a.get("tool_calls"):
            c = a["tool_calls"][0]
            reply = message("assistant", "", [{"id": f"call{len(new):05d}", "type": "function",
                                                "function": {"name": c["name"], "arguments": c["arguments"]}}])
        else:
            reply = message("assistant", a["text"].strip())
        new.append({"messages": [message("user", it["prompt"]), reply], "tools": it.get("tools"), "task_id": it["id"],
                    "family": "general", "source": "base model's own answer"})
        stats[f"kept:{it['suite']}/{it['rule']}"] += 1
    with open(out, "w") as f:
        # rows that carry tools and tool calls come first, so a loader that infers column types from the first
        # rows sees their full shape; every other row holds nulls in those places
        for r in sorted(new, key=lambda r: r["tools"] is None):
            f.write(json.dumps(r) + "\n")
        for line in open(base):
            r = json.loads(line)
            f.write(json.dumps({"messages": [message(m["role"], m["content"]) for m in r["messages"]], "tools": None,
                                "task_id": r["task_id"], "family": r["family"], "source": r["source"]}) + "\n")
            stats["previous_rows"] += 1
    stats["new_rows"] = len(new)
    print(json.dumps(stats, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["prompts", "rows"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="data/replay2_prompts.jsonl")
    ap.add_argument("--answers", default="")
    ap.add_argument("--base", default="")
    a = ap.parse_args()
    if a.phase == "prompts":
        prompts(a.out)
    else:
        rows(a.prompts, a.answers, a.base, a.out)


if __name__ == "__main__":
    main()
