# Checks train.jsonl and test.jsonl before training.
# Run from the ticket-sorter folder: python scripts/check_data.py

import json
import string
import sys
from difflib import SequenceMatcher

CATEGORIES = ["billing", "technical", "delivery", "account", "other"]
URGENCIES = ["low", "medium", "high"]

# 1.0 means the two messages are identical
TEXT_LIMIT = 0.75
WORD_LIMIT = 0.60

problems = []


def clean(text):
    # lowercase, no punctuation, single spaces
    text = text.lower()
    for mark in string.punctuation:
        text = text.replace(mark, " ")
    return " ".join(text.split())


def load_file(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            place = f"{path} line {number}"
            try:
                row = json.loads(line)
                message = row["message"]
                category = row["category"]
                urgency = row["urgency"]
            except (ValueError, KeyError, TypeError):
                problems.append(f"{place}: bad JSON or a missing field")
                continue

            if len(row) != 3:
                problems.append(f"{place}: has extra fields")
            if not isinstance(message, str) or message.strip() == "":
                problems.append(f"{place}: message is empty or not text")
                continue
            if category not in CATEGORIES:
                problems.append(f"{place}: unknown category {category}")
            if urgency not in URGENCIES:
                problems.append(f"{place}: unknown urgency {urgency}")

            row["place"] = place
            row["clean"] = clean(message)
            rows.append(row)
    return rows


def check_counts(name, rows, expected):
    print(f"{name}: {len(rows)} messages")
    if len(rows) != expected:
        problems.append(f"{name}: expected {expected} messages, found {len(rows)}")

    per_category = expected // len(CATEGORIES)
    for category in CATEGORIES:
        labels = [row["urgency"] for row in rows if row["category"] == category]
        low = labels.count("low")
        medium = labels.count("medium")
        high = labels.count("high")
        print(f"  {category}: {len(labels)} (low {low}, medium {medium}, high {high})")

        if len(labels) != per_category:
            problems.append(f"{name}: {category} should have {per_category}, found {len(labels)}")
        if low == 0 or medium == 0 or high == 0:
            problems.append(f"{name}: {category} is missing an urgency level")


def check_duplicates(rows):
    seen = {}
    for row in rows:
        text = row["clean"]
        if text in seen:
            problems.append(f"duplicate: {seen[text]} and {row['place']}")
        else:
            seen[text] = row["place"]


def check_near_duplicates(train, test):
    # If a test message is almost the same as a training one,
    # the model has already seen the answer and the score is not fair.
    highest = 0
    for a in train:
        for b in test:
            # sorted because SequenceMatcher can change its answer with the order
            first, second = sorted([a["clean"], b["clean"]])
            text_score = SequenceMatcher(None, first, second, autojunk=False).ratio()

            words_a = set(first.split())
            words_b = set(second.split())
            all_words = words_a | words_b
            word_score = len(words_a & words_b) / len(all_words) if all_words else 0

            if text_score >= TEXT_LIMIT or word_score >= WORD_LIMIT:
                problems.append(f"too similar: {a['place']} and {b['place']}")
            highest = max(highest, text_score)
    print(f"highest train/test similarity: {highest:.2f} (limit {TEXT_LIMIT})")


train = load_file("data/train.jsonl")
test = load_file("data/test.jsonl")

check_counts("train", train, 160)
check_counts("test", test, 40)
check_duplicates(train + test)
check_near_duplicates(train, test)

if problems:
    print(f"\nFAILED, {len(problems)} problem(s):")
    for problem in problems:
        print("-", problem)
    sys.exit(1)

print("\nPASSED")
