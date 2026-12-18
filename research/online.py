import sys
import time
import math
import psutil
import resource

from pathlib import Path
from baseline import tokenize
from adaptive import AdaptiveNGram


class OnlineNGram(AdaptiveNGram):

    def observe(self, word, history):

        if word not in self.vocab:
            word = "<unk>"

        # Update every matching context order.
        for k in range(min(self.n, len(history) + 1)):

            context = tuple(history[-k:]) if k else ()

            self.tables[k][context][word] += 1
            self.totals[k][context] += 1


def run_online(model, tokens, learn=True):

    correct = 0
    loss = 0.0
    window_loss = 0.0
    window_correct = 0

    history = []
    process = psutil.Process()
    start = time.perf_counter()

    initial_entries = model.memory_entries()

    for i, raw_word in enumerate(tokens):

        word = (
            raw_word
            if raw_word in model.vocab
            else "<unk>"
        )

        # STEP 1: Predict before observing.
        prediction = model.predict(history)
        probability = model.probability(word, history)

        token_loss = -math.log(max(probability, 1e-12))
        hit = int(prediction == word)

        correct += hit
        loss += token_loss

        window_correct += hit
        window_loss += token_loss

        # STEP 2: Learn from the observed token.
        if learn:
            model.observe(word, history)

        history.append(word)
        history = history[-(model.n - 1):]

        # Monitor adaptation every 1000 tokens.
        if (i + 1) % 1000 == 0:

            ram = process.memory_info().rss / 1024**2

            print(
                f"Tokens: {i+1} | "
                f"PPL: {math.exp(window_loss/1000):.2f} | "
                f"Acc: {window_correct/10:.2f}% | "
                f"RAM: {ram:.2f} MB | "
                f"Entries: {model.memory_entries()}"
            )

            window_loss = 0
            window_correct = 0

    elapsed = time.perf_counter() - start

    peak_ram = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / 1024

    print("\n--- FINAL RESULTS ---")
    print(f"Online learning: {learn}")
    print(f"Accuracy: {correct/len(tokens)*100:.2f}%")
    print(f"Perplexity: {math.exp(loss/len(tokens)):.2f}")
    print(f"Initial entries: {initial_entries}")
    print(f"Final entries: {model.memory_entries()}")
    print(f"Peak RAM: {peak_ram:.2f} MB")
    print(f"Throughput: {len(tokens)/elapsed:.2f} tokens/s")


if __name__ == "__main__":

    mode = sys.argv[1]

    if mode not in ("frozen", "online"):
        raise ValueError("Use frozen or online")

    text = Path(sys.argv[2]).read_text(
        encoding="utf-8"
    )

    tokens = tokenize(text)

    split = int(len(tokens) * 0.8)

    train = tokens[:split]
    test = tokens[split:][:20000]

    model = OnlineNGram(
        n=5,
        tau=[5, 100, 100, 100, 100]
    )

    model.train(train)

    print("Training tokens:", len(train))
    print("Streaming tokens:", len(test))

    run_online(
        model,
        test,
        learn=(mode == "online")
    )
