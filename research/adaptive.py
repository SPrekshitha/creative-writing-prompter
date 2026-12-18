import sys
import math
from pathlib import Path
from baseline import NGramModel, tokenize, evaluate


class AdaptiveNGram(NGramModel):

    def __init__(self, n=5, tau=None):
        super().__init__(n)
        self.tau = tau or [5.0] * n

    def probability(self, word, history):

        if word not in self.vocab:
            word = "<unk>"

        counts = self.tables[0][()]

        p = (
            (counts[word] + 1)
            / (self.totals[0][()] + len(self.vocab))
        )

        for k in range(1, min(self.n, len(history) + 1)):

            context = tuple(history[-k:])
            counts = self.tables[k].get(context)

            if counts:
                total = self.totals[k][context]

                # Order-specific confidence weight
                weight = total / (total + self.tau[k])

                p = (
                    weight * counts[word] / total
                    + (1 - weight) * p
                )

        return p


def validation_loss(model, tokens):

    tokens = [
        w if w in model.vocab else "<unk>"
        for w in tokens
    ]

    loss = 0.0

    for i, word in enumerate(tokens):
        history = tokens[max(0, i-model.n+1):i]

        p = model.probability(word, history)
        loss -= math.log(max(p, 1e-12))

    return loss / len(tokens)


if __name__ == "__main__":
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    tokens = tokenize(text)

    split = int(len(tokens) * 0.8)

    train = tokens[:split]
    test = tokens[split:][:20000]

    # Reserve calibration data inside training data.
    cal_split = int(len(train) * 0.9)

    cal_train = train[:cal_split]
    validation = train[cal_split:]

    model = AdaptiveNGram(n=5)
    model.train(cal_train)

    # Tune each context order independently.
    for k in range(1, 5):

        best_tau = model.tau[k]
        best_loss = float("inf")

        for value in [0.5, 1, 2, 5, 10, 20, 50, 100]:

            model.tau[k] = value
            loss = validation_loss(model, validation)

            if loss < best_loss:
                best_loss = loss
                best_tau = value

        model.tau[k] = best_tau

        print(f"Context order {k}: tau = {best_tau}")

    # Refit with the complete training set.
    adaptive = AdaptiveNGram(n=5, tau=model.tau.copy())
    adaptive.train(train)

    baseline = NGramModel(n=5)
    baseline.train(train)

    for name, m in [
        ("BASELINE", baseline),
        ("ADAPTIVE V1", adaptive)
    ]:
        results = evaluate(m, test)

        print(f"\n--- {name} ---")
        print("Memory entries:", m.memory_entries())
        print(f"Accuracy: {results['accuracy']:.2f}%")
        print(f"Perplexity: {results['perplexity']:.2f}")
        print(f"Evaluation time: {results['seconds']:.2f}s")

    print("\nSelected tau values:", adaptive.tau)
