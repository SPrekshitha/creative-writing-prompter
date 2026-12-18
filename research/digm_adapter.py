import sys
import math
import time
import types
import torch
import psutil

from pathlib import Path
from collections import deque

from baseline import tokenize
from online import OnlineNGram, run_online


# Load original DIGM modules without the GPU backend.
source = (
    Path(__file__).resolve().parents[2]
    / "DIGM" / "digm"
)

if not source.exists():
    raise FileNotFoundError(source)

package = types.ModuleType("digm_core")
package.__path__ = [str(source)]
sys.modules["digm_core"] = package

from digm_core.config import DIGMConfig
from digm_core.selection import keep_one


class DIGMOnline(OnlineNGram):

    def __init__(self, mode="digm"):
        super().__init__(
            n=5,
            tau=[5, 100, 100, 100, 100]
        )

        self.mode = mode
        self.recent = deque(maxlen=8192)
        self.entries = 0
        self.capacity = None
        self.evictions = 0

    def train(self, tokens):

        super().train(tokens)
        self.entries = self.memory_entries()

        # Initialise recent pattern information.
        for i in range(max(0, len(tokens)-2048), len(tokens)):

            for k in range(1, min(self.n, i+1)):
                context = tuple(tokens[i-k:i])
                self.recent.append((k, context, tokens[i]))

    def observe(self, word, history):

        if word not in self.vocab:
            word = "<unk>"

        # Count newly created entries.
        for k in range(min(self.n, len(history)+1)):

            context = tuple(history[-k:]) if k else ()

            if word not in self.tables[k].get(context, {}):
                self.entries += 1

            if k > 0:
                self.recent.append((k, context, word))

        super().observe(word, history)

        # Evict only when memory exceeds the budget.
        if (
            self.capacity is not None
            and self.entries > self.capacity
        ):
            target = max(
                self.totals[0][()] * 0,
                int(self.capacity * 0.95)
            )

            self.prune(int(target))

    def prune(self, target):

        # Protect unigrams so fallback prediction remains intact.
        protected = len(self.tables[0][()])
        budget = max(1, target-protected)

        rows = []

        for k in range(1, self.n):
            for context, counts in self.tables[k].items():
                for word, count in counts.items():
                    rows.append((k, context, word, count))

        if len(rows) <= budget:
            return

        # Place genuinely recent patterns near the end.
        positions = {
            item: i
            for i, item in enumerate(self.recent)
        }

        rows.sort(
            key=lambda row: positions.get(row[:3], -1)
        )

        features = []

        for k, context, word, count in rows:

            if self.mode == "freq":

                # Frequency-based control.
                utility = count

            else:

                # Statistical context utility.
                conditional = (
                    count / self.totals[k][context]
                )

                backoff = self.probability(
                    word, context[1:]
                )

                gain = max(
                    0.0,
                    math.log(
                        (conditional+1e-12)
                        / (backoff+1e-12)
                    )
                )

                utility = count * (1 + gain)

            # DIGM-One retains lower-norm keys.
            features.append(
                1.0 / math.sqrt(1.0 + utility)
            )

        # Represent statistical patterns as scalar keys.
        keys = torch.tensor(
            features, dtype=torch.float32
        ).reshape(-1, 1, 1)

        # Match DIGM's combined K/V interface.
        kv = torch.cat(
            [keys, torch.zeros_like(keys)],
            dim=-1
        )

        recent_count = sum(
            row[:3] in positions for row in rows
        )

        cfg = DIGMConfig(
            sel="one",
            budget=budget,
            lstar=0,
            n_sink=0,
            pool=1,
            recent_frac=min(
                0.10, recent_count / budget
            )
        )

        # ACTUAL DIGM selection function.
        with torch.inference_mode():

            keep_idx = keep_one(
                cfg,
                lambda layer: kv,
                len(rows),
                len(rows),
                1,
                torch.device("cpu")
            )

        keep = set(keep_idx.tolist())

        removed = 0

        # Physically delete unselected N-gram entries.
        for i, (k, context, word, count) in enumerate(rows):

            if i not in keep:

                counts = self.tables[k][context]

                del counts[word]
                self.totals[k][context] -= count

                if not counts:
                    del self.tables[k][context]
                    del self.totals[k][context]

                removed += 1

        self.entries -= removed
        self.evictions += removed


if __name__ == "__main__":

    mode = sys.argv[1]
    path = sys.argv[2]
    fraction = float(sys.argv[3])

    assert mode in ("full", "freq", "digm")
    assert 0 < fraction <= 1

    torch.set_num_threads(1)

    tokens = tokenize(
        Path(path).read_text(encoding="utf-8")
    )

    split = int(len(tokens) * 0.8)

    train = tokens[:split]
    test = tokens[split:][:20000]

    model = DIGMOnline(mode)
    model.train(train)

    initial = model.memory_entries()

    print("Original entries:", initial)
    print("Mode:", mode)

    if mode != "full":

        model.capacity = int(initial * fraction)

        protected = len(model.tables[0][()])

        if model.capacity <= protected:
            raise ValueError("Budget too small for unigrams")

        start = time.perf_counter()
        model.prune(model.capacity)

        print("Memory budget:", model.capacity)
        print(
            "Initial pruning time:",
            round(time.perf_counter()-start, 3)
        )

    print("Entries before streaming:", model.memory_entries())

    process = psutil.Process()

    print(
        "RAM before streaming:",
        round(process.memory_info().rss / 1024**2, 2),
        "MB"
    )

    run_online(model, test, learn=True)

    print("Total evicted entries:", model.evictions)

    if model.capacity is not None:
        assert model.memory_entries() <= model.capacity
