import sys
import math
import time
import psutil

from pathlib import Path
from collections import Counter, defaultdict, deque

from order_weighted import CPUDIGM
from baseline import tokenize
from online import run_online

from selection_q_cpu import evict_q_cpu


class DIGMQModel(CPUDIGM):

    def __init__(self, capacity, decay=0.5, q_weight=0.0, n=5):

        super().__init__(
            capacity=capacity,
            n=n,
            decay=decay
        )

        self.q_weight = q_weight
        self.query_window = deque(maxlen=64)

        self.top_word = None
        self.word_rank = {}

        self.order_weights = [
            decay ** max(k-1, 0)
            for k in range(self.n)
        ]

    def observe(self, word, history):

        if self.q_weight > 0:
            self.query_window.append(tuple(history))

        if word not in self.word_rank:
            self.word_rank[word] = len(self.word_rank)

        super().observe(word, history)

        counts = self.tables[0][()]

        if self.top_word is None:

            self.top_word = word

        elif (
            counts[word] > counts[self.top_word]
            or (
                counts[word] == counts[self.top_word]
                and self.word_rank[word]
                < self.word_rank[self.top_word]
            )
        ):

            self.top_word = word

    # OPTIMIZED SPARSE PREDICTION
    def predict(self, history):

        scores = defaultdict(float)
        remaining = 1.0

        for k in range(
            min(self.n-1, len(history)), 0, -1
        ):

            context = tuple(history[-k:])
            counts = self.tables[k].get(context)

            if not counts:
                continue

            total = self.totals[k][context]

            weight = total / (total + self.tau[k])

            factor = remaining * weight / total

            for word, count in counts.items():
                scores[word] += factor * count

            remaining *= 1 - weight

        counts0 = self.tables[0][()]

        base_factor = remaining / (
            self.totals[0][()] + len(self.vocab)
        )

        scores[self.top_word] += 0.0

        return max(
            scores,
            key=lambda w: (
                scores[w]
                + base_factor * (counts0[w]+1),
                -w
            )
        )

    # STATISTICAL QUERY RELEVANCE
    def query_scores(self):

        result = defaultdict(float)

        if not self.query_window:
            return result

        queries = Counter(self.query_window)

        for history, multiplicity in queries.items():

            remaining = 1.0
            active = []

            for k in range(
                min(self.n-1, len(history)), 0, -1
            ):

                context = tuple(history[-k:])
                counts = self.tables[k].get(context)

                if not counts:
                    continue

                total = self.totals[k][context]

                weight = total / (
                    total + self.tau[k]
                )

                active.append(
                    (k, context, counts,
                     remaining * weight / total)
                )

                remaining *= 1 - weight

            mass = 1 - remaining

            if mass <= 0:
                continue

            scale = multiplicity / (
                len(self.query_window) * mass
            )

            for k, context, counts, factor in active:

                for word, count in counts.items():

                    result[(k, context, word)] += (
                        factor * count * scale
                    )

        return result

    # DIGM-Q MEMORY CONTROLLER
    def prune(self):

        protected = len(self.tables[0][()])

        target = max(
            protected+1,
            int(self.capacity * 0.95)
        )

        budget = target - protected
        n_items = self.entries - protected

        pinned = set()

        recent_budget = max(
            1, int(budget * 0.1)
        )

        for key in reversed(self.recent):

            k, context, word = key

            if word in self.tables[k].get(context, {}):

                pinned.add(key)

            if len(pinned) >= recent_budget:
                break

        relevance = (
            self.query_scores()
            if self.q_weight > 0
            else {}
        )

        # Cache duplicate norm computations.
        norm_cache = {}

        def rows():

            for k in range(1, self.n):

                for context, counts in self.tables[k].items():

                    for word, count in counts.items():

                        cache_key = (k, count)

                        if cache_key not in norm_cache:

                            utility = (
                                count * self.order_weights[k]
                            )

                            norm_cache[cache_key] = (
                                1 / math.sqrt(1 + utility)
                            )

                        key = (k, context, word)

                        yield (
                            key,
                            norm_cache[cache_key],
                            relevance.get(key, 0.0)
                        )

        removed = evict_q_cpu(
            rows,
            n_items,
            budget,
            pinned,
            self.q_weight
        )

        for k, context, word in removed:

            counts = self.tables[k][context]
            count = counts.pop(word)

            self.totals[k][context] -= count

            if not counts:

                del self.tables[k][context]
                del self.totals[k][context]

        self.entries -= len(removed)
        self.evictions += len(removed)


if __name__ == "__main__":

    path = sys.argv[1]
    cap = int(sys.argv[2])
    q_weight = float(sys.argv[3])
    order = int(sys.argv[4]) if len(sys.argv) > 4 else 5

    tokens = tokenize(
        Path(path).read_text(encoding="utf-8")
    )

    split = int(len(tokens) * 0.8)

    train = tokens[:split]
    test = tokens[split:][:20000]

    vocab = {
        word: i+1
        for i, word in enumerate(sorted(set(train)))
    }

    train = [vocab[word] for word in train]
    test = [vocab.get(word, 0) for word in test]

    if cap and cap <= len(vocab):
        raise ValueError("Budget too small")

    model = DIGMQModel(
        capacity=cap if cap > 0 else None,
        decay=0.5,
        q_weight=q_weight,
        n=order
    )

    start = time.perf_counter()

    model.bounded_train(train)

    print("\n--- INITIAL LEARNING ---")
    print("Memory budget:", cap)
    print("Query weight:", q_weight)
    print("Memory entries:", model.memory_entries())

    print(
        "Training time:",
        round(time.perf_counter()-start, 3)
    )

    print(
        "RAM:",
        round(
            psutil.Process().memory_info().rss
            / 1024**2, 2
        )
    )

    run_online(model, test, learn=True)

    assert model.entries == model.memory_entries()

    if cap:
        assert model.entries <= cap

    print("Total evicted:", model.evictions)
