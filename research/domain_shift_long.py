import sys
import math
import random
import time
import psutil

from fast_ablation import DIGMQModel


TOPICS = 512


def generate_domain(shift, epochs, seed):

    rng = random.Random(seed)
    tokens = []

    for _ in range(epochs):

        topics = list(range(TOPICS))
        rng.shuffle(topics)

        for i in topics:

            value = (i + shift) % TOPICS

            tokens.extend([
                "the",
                "unit",
                f"topic{i}",
                "uses",
                f"value{value}",
                "."
            ])

    return tokens


def evaluate_phase(model, tokens, name):

    history = []

    loss = 0.0
    correct = 0

    target_hits = []

    start = time.perf_counter()

    for i, word in enumerate(tokens):

        prediction = model.predict(history)

        p = model.probability(word, history)

        loss -= math.log(max(p, 1e-12))

        hit = int(prediction == word)
        correct += hit

        # Evaluate prediction of the associated value.
        if i % 6 == 4:
            target_hits.append(hit)

        # Learn only after prediction.
        model.observe(word, history)

        history.append(word)
        history = history[-(model.n-1):]

        if (i+1) % (TOPICS*6) == 0:

            recent = target_hits[-TOPICS:]

            print(
                f"Epoch {(i+1)//(TOPICS*6)} | "
                f"Association accuracy: "
                f"{sum(recent)/len(recent)*100:.2f}%"
            )


    elapsed = time.perf_counter() - start

    ram = (
        psutil.Process().memory_info().rss
        / 1024**2
    )

    first = target_hits[:256]
    last = target_hits[-256:]

    print(f"\n--- {name} ---")

    print(f"Perplexity: {math.exp(loss/len(tokens)):.2f}")

    print(f"Overall accuracy: {correct/len(tokens)*100:.2f}%")

    print(
        f"Association accuracy: "
        f"{sum(target_hits)/len(target_hits)*100:.2f}%"
    )

    print(
        f"Early association accuracy: "
        f"{sum(first)/len(first)*100:.2f}%"
    )

    print(
        f"Late association accuracy: "
        f"{sum(last)/len(last)*100:.2f}%"
    )

    print("Memory entries:", model.memory_entries())

    print(f"RAM: {ram:.2f} MB")

    print(f"Throughput: {len(tokens)/elapsed:.2f} tokens/s")


if __name__ == "__main__":

    cap = int(sys.argv[1])
    q_weight = float(sys.argv[2])
    order = int(sys.argv[3])

    warmup = generate_domain(0, 8, 42)

    phases = [
        ("A - Original", generate_domain(0, 2, 100)),
        ("B - Changed", generate_domain(137, 16, 200)),
        ("A - Return", generate_domain(0, 16, 300))
    ]

    vocab = {
        word: i+1
        for i, word in enumerate(sorted(set(warmup)))
    }

    def encode(tokens):
        return [vocab.get(w, 0) for w in tokens]

    model = DIGMQModel(
        capacity=cap if cap else None,
        decay=0.5,
        q_weight=q_weight,
        n=order
    )

    model.bounded_train(encode(warmup))

    print("Context order:", order)
    print("Memory budget:", cap or "Unlimited")
    print("Query weight:", q_weight)
    print("Warmup entries:", model.memory_entries())

    for name, tokens in phases:

        evaluate_phase(
            model,
            encode(tokens),
            name
        )
