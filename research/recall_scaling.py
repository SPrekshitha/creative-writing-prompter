import sys
import math
import random
import time

import psutil

from dual_memory import DualMemoryDIGM
from confirmed_memory import ConfirmedMemory
from recall_memory import RecallMemory
from fast_ablation import DIGMQModel


def generate_domain(
    shift,
    epochs,
    seed,
    noise=0.0,
    topics=512
):

    rng = random.Random(seed)

    tokens = []
    targets = []

    for _ in range(epochs):

        indices = list(range(topics))
        rng.shuffle(indices)

        for i in indices:

            clean = (i + shift) % topics
            observed = clean

            # Occasionally corrupt an association.
            if rng.random() < noise:

                observed = (
                    clean + rng.randint(1, topics-1)
                ) % topics

            tokens.extend([
                "the",
                "unit",
                f"topic{i}",
                "uses",
                f"value{observed}",
                "."
            ])

            targets.append(f"value{clean}")

    return tokens, targets


def evaluate(model, tokens, targets, name):

    history = []

    clean_correct = 0
    observed_correct = 0
    loss = 0.0

    target_hits = []
    target_index = 0

    start = time.perf_counter()

    for i, word in enumerate(tokens):

        predicted = model.predict(history)

        p = model.probability(word, history)

        loss -= math.log(max(p, 1e-12))

        if i % 6 == 4:

            correct_target = targets[target_index]

            hit = int(predicted == correct_target)

            clean_correct += hit

            observed_correct += (
                predicted == word
            )

            target_hits.append(hit)
            target_index += 1

        # Learn only after evaluating.
        model.observe(word, history)

        history.append(word)
        history = history[-(model.n-1):]

    elapsed = time.perf_counter() - start

    ram = (
        psutil.Process().memory_info().rss
        / 1024**2
    )

    early = target_hits[:256]
    late = target_hits[-256:]

    print(f"\n--- {name} ---")

    print(
        f"Clean association accuracy: "
        f"{clean_correct/len(targets)*100:.2f}%"
    )

    print(
        f"Observed association accuracy: "
        f"{observed_correct/len(targets)*100:.2f}%"
    )

    print(
        f"Early clean accuracy: "
        f"{sum(early)/len(early)*100:.2f}%"
    )

    print(
        f"Late clean accuracy: "
        f"{sum(late)/len(late)*100:.2f}%"
    )

    print(
        f"Perplexity: "
        f"{math.exp(loss/len(tokens)):.2f}"
    )

    print("Memory entries:", model.memory_entries())

    print(f"RAM: {ram:.2f} MB")

    print(
        f"Throughput: "
        f"{len(tokens)/elapsed:.2f} tokens/s"
    )


if __name__ == "__main__":

    mode = sys.argv[1]
    noise = float(sys.argv[2])
    seed = int(sys.argv[3])

    topics = (
        int(sys.argv[4])
        if len(sys.argv) > 4
        else 512
    )

    total_budget = int(sys.argv[5]) if len(sys.argv) > 5 else 8000
    short_budget = int(sys.argv[6]) if len(sys.argv) > 6 else 1536

    warmup, _ = generate_domain(
        0, 8, seed, 0.0, topics
    )

    vocab = {
        word: i+1
        for i, word
        in enumerate(sorted(set(warmup)))
    }

    def encode(tokens):

        return [
            vocab.get(word, 0)
            for word in tokens
        ]

    if mode in ("surprise", "lru", "confirmed", "recall"):

        cls = {"confirmed": ConfirmedMemory, "recall": RecallMemory}.get(mode, DualMemoryDIGM)
        model = cls(
            total_budget=total_budget,
            short_budget=short_budget,
            alpha=0.65,
            mode=mode
        )

    elif mode == "long":

        model = DIGMQModel(
            capacity=total_budget,
            decay=0.5,
            q_weight=0,
            n=5
        )

    else:

        raise ValueError("Invalid mode")

    model.bounded_train(encode(warmup))

    if isinstance(model, DualMemoryDIGM):

        model.short_enabled = True

    print("Model:", mode)
    print("Noise:", noise)
    print("Seed:", seed)
    print("Topics:", topics)
    print("Memory budget:", total_budget)

    phases = [
        ("A - Original", 0, 2, 0.0),
        ("B - Changed", 137 % topics, 6, noise),
        ("A - Return", 0, 6, noise)
    ]

    for i, (name, shift, epochs, corruption) in enumerate(phases):

        tokens, targets = generate_domain(
            shift,
            epochs,
            seed + (i+1)*100,
            corruption,
            topics
        )

        evaluate(
            model,
            encode(tokens),
            encode(targets),
            name
        )

        assert model.memory_entries() <= total_budget

