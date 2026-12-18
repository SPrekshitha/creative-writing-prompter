import sys
import gc
import time
import psutil

from pathlib import Path

from baseline import tokenize
from fast_ablation import DIGMQModel
from compact_memory import CompactDIGM
from kneser_ney import OnlineMKN
from compact_mkn import CompactMKN
from fast_mkn import FastMKN
from real_domain_shift import evaluate


mode = sys.argv[1]
cap = int(sys.argv[2])
order = int(sys.argv[3])

stories = tokenize(
    Path("research/data/tinystories.txt")
    .read_text(encoding="utf-8")[2000000:3000000]
)

science = tokenize(
    Path("research/data/science.txt")
    .read_text(encoding="utf-8")[10000:]
)

assert len(stories) >= 90000
assert len(science) >= 40000

warmup = stories[:60000]

vocab = {
    word: i+1
    for i, word in enumerate(
        sorted(set(warmup + science[:20000]))
    )
}

def encode(tokens):

    return [
        vocab.get(word, 0)
        for word in tokens
    ]


train = encode(warmup)

phases = [
    ("A - Stories", encode(stories[60000:75000])),
    ("B - Science", encode(science[20000:40000])),
    ("A - Return", encode(stories[75000:90000]))
]

vocab_size = len(vocab)+1

# Release original text lists before measuring.
del stories, science, warmup, vocab

gc.collect()

process = psutil.Process()

before = process.memory_info().rss / 1024**2

if mode in ("fast", "fixed", "adaptive"):

    model = FastMKN(
        vocab_size=vocab_size,
        capacity=cap if cap else None,
        mode=mode
    )

elif mode == "compact_mkn":

    model = CompactMKN(
        vocab_size=vocab_size,
        capacity=cap if cap else None
    )

elif mode in ("mkn", "mkn_cache"):

    model = OnlineMKN(
        vocab_size=vocab_size,
        cache_weight=0.2 if mode == "mkn_cache" else 0.0
    )

elif mode == "compact":

    model = CompactDIGM(
        vocab_size=vocab_size,
        n=order,
        capacity=cap if cap else None
    )

elif mode == "reference":

    model = DIGMQModel(
        capacity=cap if cap else None,
        decay=0.5,
        q_weight=0,
        n=order
    )

else:

    raise ValueError("Use reference or compact")

start = time.perf_counter()

model.bounded_train(train)

if mode == "reference":

    model.vocab = set(range(vocab_size))

gc.collect()

after = process.memory_info().rss / 1024**2

print("Mode:", mode)
print("N-gram order:", order)
print("Memory budget:", cap or "Unlimited")

print(f"RAM before training: {before:.2f} MB")
print(f"RAM after training: {after:.2f} MB")
print(f"Training RSS increase: {after-before:.2f} MB")

print(
    "Training time:",
    round(time.perf_counter()-start, 3)
)

print("Initial entries:", model.memory_entries())

for name, tokens in phases:

    evaluate(model, tokens, name)
    if hasattr(model, "alpha"):
        print("Cache weight:", round(model.alpha, 4))

    if cap:
        assert model.memory_entries() <= cap

print("Total evictions:", getattr(model, "evictions", 0))
