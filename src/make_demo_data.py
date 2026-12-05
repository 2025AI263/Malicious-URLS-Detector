"""
make_demo_data.py
-----------------
SIRF code test karne ke liye chhota synthetic dataset banata hai.
Report me real Kaggle dataset hi use karna!

Run:  python -m src.make_demo_data
"""
import random
import string

import pandas as pd

random.seed(42)
GOOD_DOMAINS = ["google.com", "wikipedia.org", "github.com", "amazon.com", "bbc.co.uk",
                "stackoverflow.com", "nytimes.com", "microsoft.com", "python.org", "cnn.com"]
BAD_WORDS = ["login", "verify", "secure", "update", "account", "paypal", "bank", "free"]
BAD_TLDS = ["xyz", "top", "tk", "ru", "info", "click"]


def rnd(n):
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=n))


def benign():
    d = random.choice(GOOD_DOMAINS)
    path = "/".join(random.choices(["news", "docs", "about", "products", "wiki", "blog"], k=random.randint(0, 3)))
    return f"{random.choice(['https://', 'http://', ''])}{random.choice(['www.', ''])}{d}/{path}"


def malicious():
    kind = random.choice(["phish", "ip", "random"])
    if kind == "phish":
        w = "-".join(random.sample(BAD_WORDS, 2))
        return f"http://{random.choice(['paypa1', 'amaz0n', 'g00gle'])}-{w}.{random.choice(BAD_TLDS)}/{rnd(8)}.php?id={rnd(6)}&token={rnd(12)}"
    if kind == "ip":
        ip = ".".join(str(random.randint(1, 254)) for _ in range(4))
        return f"http://{ip}:{random.choice([80, 8080, 8888])}/{rnd(5)}/{random.choice(BAD_WORDS)}.html"
    return f"http://{rnd(random.randint(10, 18))}.{random.choice(BAD_TLDS)}/{rnd(14)}"


rows = [(benign(), "benign") for _ in range(2500)]
rows += [(malicious(), random.choice(["phishing", "malware", "defacement"])) for _ in range(1500)]
random.shuffle(rows)
pd.DataFrame(rows, columns=["url", "type"]).to_csv("data/demo_urls.csv", index=False)
print("Saved data/demo_urls.csv with", len(rows), "rows")
