import sys
import math
import time
import psutil

from pathlib import Path
from collections import deque

from baseline import tokenize
from online import OnlineNGram, run_online


source = (
    Path(__file__).resolve().parents[2]
    / "DIGM" / "digm"
)

sys.path.insert(0, str(source))

from selection_cpu import evict_one_cpu


class CPUDIGM(OnlineNGram):

    def __init__(self, capacity=None, n=5, decay=1.0):

        super().__init__(
            n=n,
            tau=[5, 100, 100, 100, 100]
        )

        self.capacity = capacity
        self.decay = decay
        self.entries = 0
        self.evictions = 0

        self.recent = deque(maxlen=8192)

    def observe(self, word, history):

        for k in range(min(self.n, len(history)+1)):

            context = tuple(history[-k:]) if k else ()

            if word not in self.tables[k].get(context, {}):
                self.entries += 1

            if k > 0:
                self.recent.append((k, context, word))

        super().observe(word, history)

        if (
            self.capacity is not None
            and self.entries > self.capacity
        ):
            self.prune()

    def prune(self):

        protected = len(self.tables[0][()])

        target = max(
            protected + 1,
            int(self.capacity * 0.95)
        )

        budget = target - protected
        n_items = self.entries - protected

        # Identify recent live patterns to protect.
        pinned = set()
        recent_budget = max(1, int(budget * 0.1))

        for key in reversed(self.recent):

            k, context, word = key

            if word in self.tables[k].get(context, {}):
                pinned.add(key)

            if len(pinned) >= recent_budget:
                break

        # Stream scalar key norms instead of building tensors.
        def candidates():

            for k in range(1, self.n):

                for context, counts in self.tables[k].items():

                    for word, count in counts.items():

                        utility = count * self.decay ** (k - 1)
                        norm = 1 / math.sqrt(1 + utility)

                        yield (
                            (k, context, word),
                            norm
                        )

        evicted = evict_one_cpu(
            candidates(),
            n_items,
            budget,
            pinned
        )

        for k, context, word in evicted:

            counts = self.tables[k][context]
            count = counts.pop(word)

            self.totals[k][context] -= count

            if not counts:
                del self.tables[k][context]
                del self.totals[k][context]

        self.entries -= len(evicted)
        self.evictions += len(evicted)

    def bounded_train(self, tokens):

        self.vocab = set(tokens)
        self.vocab.add(0)

        history = []

        for word in tokens:

            self.observe(word, history)

            history.append(word)
            history = history[-(self.n-1):]


if __name__ == "__main__":

    path = sys.argv[1]
    cap = int(sys.argv[2])
    order = int(sys.argv[3])
    decay = float(sys.argv[4])

    tokens = tokenize(
        Path(path).read_text(encoding="utf-8")
    )

    split = int(len(tokens) * 0.8)

    train = tokens[:split]
    test = tokens[split:][:20000]

    # Convert words into integer token IDs.
    vocab = {
        word: i+1
        for i, word in enumerate(sorted(set(train)))
    }

    train = [vocab[word] for word in train]

    # ID zero represents unknown words.
    test = [vocab.get(word, 0) for word in test]

    if cap and cap <= len(vocab):
        raise ValueError("Budget too small for unigrams")

    model = CPUDIGM(
        capacity=cap if cap > 0 else None, n=order, decay=decay
    )

    process = psutil.Process()

    start = time.perf_counter()

    model.bounded_train(train)

    print("\n--- INITIAL LEARNING ---")
    print("N-gram order:", order)
    print("Order decay:", decay)
    print("Memory budget:", cap or "Unlimited")
    print("Memory entries:", model.memory_entries())

    print(
        "RAM:",
        round(process.memory_info().rss / 1024**2, 2),
        "MB"
    )

    print("Training time:", round(
        time.perf_counter()-start, 3
    ))

    run_online(model, test, learn=True)

    print("Total evicted:", model.evictions)

    assert model.entries == model.memory_entries()

    if cap:
        assert model.entries <= cap
