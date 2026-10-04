"""Generate data/sample_reviews.csv: ~320 SYNTHETIC headphone reviews for development and demos.

Deterministic (seeded). Built-in properties, on purpose:
  * a rising battery-complaint trend in the last four months (useful for the trend feature later)
  * dirty rows: duplicates, empty text, invalid ratings, PII, Hindi/Hinglish text
  * a few rating/text mismatches (5 stars with negative text and vice versa)
Replace it with a real dataset (see docs/DECISIONS.md) before drawing any real conclusions.
Usage: python scripts/make_sample_data.py
"""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

rng = random.Random(42)
PRODUCT = "Aura X1 Wireless Headphones"
START, DAYS = date(2025, 10, 1), 365

T = {
    "sound": {
        "positive": ["The sound is rich and detailed.", "Bass is deep and the audio is very clear.", "Excellent sound for everyday music.", "Vocals come through crisp and clean.", "The sound quality beats my old pair."],
        "neutral": ["The sound is okay, nothing special.", "Audio is acceptable for the price band.", "Sound is average but fine for calls."],
        "negative": ["The sound is muddy at high volume.", "Bass is weak and the audio feels flat.", "Sound is distorted and tiring to listen to.", "Vocals sound thin and harsh.", "The sound quality is disappointing."],
    },
    "battery": {
        "positive": ["Battery lasts for days on a single charge.", "The battery life is genuinely impressive.", "Charging is quick and the battery holds up well."],
        "neutral": ["Battery life is average.", "The battery is okay and gets me through a workday."],
        "negative": ["The battery drains far too quickly.", "Battery died after a couple of weeks.", "Battery life is poor and charging takes ages.", "The battery barely lasts a few hours.", "Battery gets weaker every week."],
    },
    "comfort": {
        "positive": ["Very comfortable even after hours of wear.", "The fit is snug and the ear pads are soft.", "Comfort is excellent for long trips."],
        "neutral": ["Comfort is fine for short sessions.", "The fit is acceptable."],
        "negative": ["Uncomfortable after about an hour.", "The headband is tight and gives me a headache.", "The ear pads get hot and the fit is poor."],
    },
    "price": {
        "positive": ["Great value for the price.", "Worth the money and then some.", "Very affordable for what you get."],
        "neutral": ["The price is fair, neither cheap nor expensive.", "Value is about what you would expect."],
        "negative": ["Overpriced for what it offers.", "Too expensive for the quality.", "Not good value at this price."],
    },
    "delivery": {
        "positive": ["Delivery was quick and smooth.", "It arrived a day early.", "Shipping was fast and well handled."],
        "neutral": ["Delivery took the expected time.", "It arrived as scheduled."],
        "negative": ["Delivery was late by over a week.", "It arrived damaged after slow shipping.", "The courier delayed my delivery twice."],
    },
    "build": {
        "positive": ["The build feels sturdy and premium.", "Durable build and a solid hinge.", "Build quality is excellent."],
        "neutral": ["The build is acceptable, a bit plastic.", "Build quality is average."],
        "negative": ["The plastic feels flimsy and cracked within a month.", "The hinge broke after light use.", "Build quality is poor."],
    },
    "connectivity": {
        "positive": ["Bluetooth pairing is instant and stable.", "The connection never drops and latency is low."],
        "neutral": ["Bluetooth pairing works, nothing remarkable."],
        "negative": ["Bluetooth keeps disconnecting.", "Pairing fails half the time and the connection drops.", "Noticeable latency and constant dropouts."],
    },
}
ASPECTS = list(T)
NEG_BASE = {"sound": 1, "battery": 2, "comfort": 1, "price": 1, "delivery": 1.5, "build": 1, "connectivity": 1}
POS_BASE = {"sound": 3, "battery": 1, "comfort": 2, "price": 2, "delivery": 1, "build": 1.5, "connectivity": 1}
TREND_START = START + timedelta(days=DAYS - 120)


def pick(weights):
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def rating_for(sent):
    if sent == "positive":
        return rng.choices([5, 4], [0.7, 0.3])[0]
    if sent == "neutral":
        return rng.choices([3, 2, 4], [0.7, 0.15, 0.15])[0]
    return rng.choices([1, 2], [0.55, 0.45])[0]


def make_review(d):
    kind = rng.choices(["positive", "neutral", "negative", "mixed"], [0.47, 0.12, 0.28, 0.13])[0]
    if kind == "mixed":
        a, b = rng.sample(ASPECTS, 2)
        pos_part = rng.choice(T[a]["positive"]).rstrip(".")
        neg_part = rng.choice(T[b]["negative"])
        text = f"{pos_part} but {neg_part[0].lower()}{neg_part[1:]}"
        return text, 3, "neutral"
    w = dict(POS_BASE if kind == "positive" else NEG_BASE)
    if kind == "negative" and d >= TREND_START:
        w["battery"] = 6
    first = pick(w)
    parts = [rng.choice(T[first][kind])]
    if rng.random() < 0.45:
        w.pop(first)
        parts.append(rng.choice(T[pick(w)][kind]) if kind != "neutral" else rng.choice(T[pick({k: 1 for k in w})][kind]))
    sent = kind
    r = rating_for(sent)
    if rng.random() < 0.03:                      # deliberate rating/text mismatch
        r = 5 if sent == "negative" else 1
    return " ".join(parts), r, sent


rows = []
for i in range(1, 301):
    d = START + timedelta(days=rng.randrange(DAYS))
    text, rating, sent = make_review(d)
    rows.append([f"S{i:04d}", PRODUCT, text, rating, d.isoformat(), sent])

# ---- dirty rows (gold_sentiment left blank where it would be meaningless)
dirty = []
for j, src in enumerate(rng.sample(rows, 6), 1):                       # exact duplicates
    dirty.append([f"D{j:03d}", PRODUCT, src[2], src[3], src[4], src[5]])
for j, t in enumerate(["", "   ", "...", ""], 7):                       # empty text
    dirty.append([f"D{j:03d}", PRODUCT, t, rng.choice([3, 4, 5]), (START + timedelta(days=rng.randrange(DAYS))).isoformat(), ""])
for j, r in enumerate(["0", "7", "five"], 11):                          # invalid ratings
    dirty.append([f"D{j:03d}", PRODUCT, "Decent headphones overall.", r, (START + timedelta(days=rng.randrange(DAYS))).isoformat(), ""])
pii = ["Great sound! Mail me at ravi.k@example.com if you want a comparison.",
       "Battery is poor. Call +91 98765 43210 if the seller wants proof.",
       "Comfortable fit. See https://example.com/my-photos for pictures.",
       "Decent value for the price, follow @gadget_guru for my other reviews."]
for j, t in enumerate(pii, 14):                                          # PII to redact
    dirty.append([f"D{j:03d}", PRODUCT, t, rng.choice([2, 4, 5]), (START + timedelta(days=rng.randrange(DAYS))).isoformat(), ""])
other = ["बहुत अच्छा साउंड है और बैटरी भी अच्छी चलती है", "Sound bahut accha hai lekin battery ek din bhi nahi chalti",
         "La batería dura muy poco y el sonido es regular", "Sound quality ekdam mast hai, bass bhi badhiya",
         "बैटरी बहुत जल्दी खत्म हो जाती है", "Delivery bahut late hui aur box damage tha"]
for j, t in enumerate(other, 18):                                        # non-English / code-mixed
    dirty.append([f"D{j:03d}", PRODUCT, t, rng.choice([2, 3, 5]), (START + timedelta(days=rng.randrange(DAYS))).isoformat(), ""])

all_rows = sorted(rows + dirty, key=lambda r: (r[4], r[0]))
out = Path(__file__).resolve().parents[1] / "data" / "sample_reviews.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["review_id", "product_name", "review_text", "rating", "review_date", "gold_sentiment"])
    w.writerows(all_rows)
print(f"wrote {out} with {len(all_rows)} rows ({len(rows)} clean + {len(dirty)} dirty)")
