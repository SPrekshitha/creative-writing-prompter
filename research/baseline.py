import re
import math
import time
import argparse
from collections import Counter, defaultdict
from pathlib import Path


class NGramModel:

    def __init__(self, n=5):
        self.n = n
        self.tables = [defaultdict(Counter) for _ in range(n)]
        self.vocab = set()
        self.totals = [Counter() for _ in range(n)]

    def train(self, tokens):
        self.vocab = set(tokens) | {"<unk>"}

        for i, word in enumerate(tokens):
            for k in range(min(self.n, i + 1)):
                context = tuple(tokens[i-k:i])

                self.tables[k][context][word] += 1
                self.totals[k][context] += 1

    def probability(self, word, history):

        if word not in self.vocab:
            word = "<unk>"

        counts = self.tables[0][()]

        # Add-one smoothing for unigram.
        p = (
            (counts[word] + 1)
            / (self.totals[0][()] + len(self.vocab))
        )

        # Interpolate higher-order contexts.
        for k in range(1, min(self.n, len(history) + 1)):
            context = tuple(history[-k:])
            counts = self.tables[k].get(context)

            if counts:
                total = self.totals[k][context]
                weight = total / (total + 5)

                p = (
                    weight * counts[word] / total
                    + (1 - weight) * p
                )

        return p

    def predict(self, history):

        # Candidate words from matching contexts.
        candidates = {
            self.tables[0][()].most_common(1)[0][0]
        }

        for k in range(1, min(self.n, len(history) + 1)):
            context = tuple(history[-k:])
            candidates.update(self.tables[k].get(context, {}))

        return max(
            sorted(candidates),
            key=lambda w: self.probability(w, history)
        )

    def memory_entries(self):
        return sum(
            len(counts)
            for table in self.tables
            for counts in table.values()
        )


def tokenize(text):
    return re.findall(r"\b\w+\b|[^\w\s]", text.lower())


def evaluate(model, tokens):

    correct = 0
    loss = 0.0
    start = time.perf_counter()

    tokens = [
        w if w in model.vocab else "<unk>"
        for w in tokens
    ]

    for i, word in enumerate(tokens):
        history = tokens[max(0, i-model.n+1):i]

        prediction = model.predict(history)
        probability = model.probability(word, history)

        correct += prediction == word
        loss -= math.log(max(probability, 1e-12))

    return {
        "accuracy": correct / len(tokens) * 100,
        "perplexity": math.exp(loss / len(tokens)),
        "seconds": time.perf_counter() - start
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    text = Path(args.text).read_text(encoding="utf-8")
    tokens = tokenize(text)

    if len(tokens) < 20:
        raise ValueError("Provide a larger text corpus.")

    split = int(len(tokens) * 0.8)

    train = tokens[:split]
    test = tokens[split:][:20000]

    print("Training tokens:", len(train))
    print("Testing tokens:", len(test))

    for n in range(1, 6):

        model = NGramModel(n=n)

        start = time.perf_counter()
        model.train(train)
        training_time = time.perf_counter() - start

        results = evaluate(model, test)

        print(f"\n--- {n}-GRAM MODEL ---")
        print("Vocabulary:", len(model.vocab))
        print("Memory entries:", model.memory_entries())
        print(f"Accuracy: {results['accuracy']:.2f}%")
        print(f"Perplexity: {results['perplexity']:.2f}")
        print(f"Training time: {training_time:.2f}s")
        print(f"Evaluation time: {results['seconds']:.2f}s")
