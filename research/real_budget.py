import sys
import math
import time
import psutil

from pathlib import Path

from baseline import tokenize
from fast_ablation import DIGMQModel
from confirmed_memory import ConfirmedMemory
from recall_memory import RecallMemory


def evaluate(model, tokens, name):

    history = []
    loss = 0.0
    correct = 0

    start = time.perf_counter()

    for word in tokens:

        predicted = model.predict(history)
        p = model.probability(word, history)

        correct += predicted == word

        loss -= math.log(max(p, 1e-12))

        model.observe(word, history)

        history.append(word)
        history = history[-(model.n-1):]

    elapsed = time.perf_counter() - start

    print(f"\n--- {name} ---")

    print(f"Accuracy: {correct/len(tokens)*100:.2f}%")

    print(f"Perplexity: {math.exp(loss/len(tokens)):.2f}")

    print(f"OOV rate: {tokens.count(0)/len(tokens)*100:.2f}%")

    print("Memory entries:", model.memory_entries())

    print(
        "RAM MB:",
        round(
            psutil.Process().memory_info().rss
            / 1024**2,
            2
        )
    )

    print(f"Throughput: {len(tokens)/elapsed:.2f} tokens/s")


if __name__ == "__main__":

    mode = sys.argv[1]
    budget = int(sys.argv[2])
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

    # Separate reference text for a shared vocabulary.
    vocab_reference = warmup + science[:20000]

    vocab = {
        word: i+1
        for i, word in enumerate(
            sorted(set(vocab_reference))
        )
    }

    def encode(tokens):

        return [
            vocab.get(word, 0)
            for word in tokens
        ]

    if mode in ("full3", "full5"):

        model = DIGMQModel(
            capacity=None,
            decay=0.5,
            q_weight=0,
            n=3 if mode == "full3" else 5
        )

    elif mode == "digm":

        model = DIGMQModel(
            capacity=budget,
            decay=0.5,
            q_weight=0,
            n=order
        )

    elif mode in ("confirmed", "recall"):

        cls = (
            RecallMemory
            if mode == "recall"
            else ConfirmedMemory
        )

        model = cls(
            total_budget=56224,
            short_budget=1536,
            alpha=0.65
        )

    else:

        raise ValueError("Unknown model")

    model.bounded_train(encode(warmup))

    # Freeze the same reference vocabulary for all models.
    model.vocab = set(vocab.values()) | {0}

    if hasattr(model, "short_enabled"):

        model.short_enabled = True

    print("Mode:", mode)

    phases = [
        ("A - Stories", stories[60000:75000]),
        ("B - Science", science[20000:40000]),
        ("A - Return", stories[75000:90000])
    ]

    for name, tokens in phases:

        evaluate(
            model,
            encode(tokens),
            name
        )

    if mode not in ("full3", "full5"):
        assert model.memory_entries() <= budget
