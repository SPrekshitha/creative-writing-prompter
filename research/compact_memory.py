import sys
import math

from pathlib import Path
from collections import deque, defaultdict
from array import array


source = (
    Path(__file__).resolve().parents[2]
    / "DIGM" / "digm"
)

sys.path.insert(0, str(source))

from selection_cpu import evict_one_cpu


COUNT_BITS = 32
COUNT_MASK = (1 << COUNT_BITS) - 1


class CompactDIGM:

    def __init__(
        self,
        vocab_size,
        n=5,
        capacity=None,
        decay=0.5
    ):

        self.n = n
        self.vocab_size = vocab_size
        self.capacity = capacity

        self.bits = max(1, (vocab_size-1).bit_length())

        self.tables = [{} for _ in range(n)]

        self.unigrams = array("Q", [0]) * vocab_size

        self.word_rank = array("I", [0]) * vocab_size

        self.unigram_total = 0
        self.unigram_entries = 0

        self.top_word = None
        self.entries = 0
        self.evictions = 0

        self.tau = [5, 100, 100, 100, 100]

        self.recent = deque(maxlen=8192)

        self.weights = [
            decay ** max(k-1, 0)
            for k in range(n)
        ]

    # PACK CONTEXT INTO ONE INTEGER
    def contexts(self, history):

        packed = 0
        result = []

        for k, word in enumerate(
            reversed(history[-(self.n-1):])
        ):

            packed |= word << (k*self.bits)

            result.append(packed)

        return result

    @staticmethod
    def singleton(word, count):

        return (word << COUNT_BITS) | count

    @staticmethod
    def total(row):

        if isinstance(row, int):
            return row & COUNT_MASK

        return row[-1]

    @staticmethod
    def count(row, word):

        if isinstance(row, int):

            if row >> COUNT_BITS == word:
                return row & COUNT_MASK

            return 0

        return row.get(word, 0)

    @staticmethod
    def items(row):

        if isinstance(row, int):

            yield (
                row >> COUNT_BITS,
                row & COUNT_MASK
            )

        else:

            for word, count in row.items():

                if word != -1:
                    yield word, count

    # COMPACT CONTEXT UPDATE
    def increment(self, k, context, word):

        table = self.tables[k]

        row = table.get(context)

        if row is None:

            table[context] = self.singleton(word, 1)

            self.entries += 1

        elif isinstance(row, int):

            old_word = row >> COUNT_BITS
            count = row & COUNT_MASK

            if old_word == word:

                if count < COUNT_MASK:

                    table[context] = row + 1

                else:

                    table[context] = {
                        -1: count+1,
                        word: count+1
                    }

            else:

                # Expand only when another
                # continuation is observed.
                table[context] = {
                    -1: count+1,
                    old_word: count,
                    word: 1
                }

                self.entries += 1

        else:

            if word not in row:
                self.entries += 1

            row[word] = row.get(word, 0) + 1
            row[-1] += 1

    # CONTINUOUS ONLINE LEARNING
    def observe(self, word, history):

        if self.unigrams[word] == 0:

            self.word_rank[word] = self.unigram_entries

            self.entries += 1
            self.unigram_entries += 1

        self.unigrams[word] += 1
        self.unigram_total += 1

        if (
            self.top_word is None
            or self.unigrams[word]
            > self.unigrams[self.top_word]
            or (
                self.unigrams[word]
                == self.unigrams[self.top_word]
                and self.word_rank[word]
                < self.word_rank[self.top_word]
            )
        ):

            self.top_word = word

        for k, context in enumerate(
            self.contexts(history), 1
        ):

            self.increment(k, context, word)

            self.recent.append(
                (k, context, word)
            )

        if (
            self.capacity is not None
            and self.entries > self.capacity
        ):

            self.prune()

    # INTERPOLATED PROBABILITY
    def probability(self, word, history):

        p = (
            (self.unigrams[word] + 1)
            / (self.unigram_total + self.vocab_size)
        )

        for k, context in enumerate(
            self.contexts(history), 1
        ):

            row = self.tables[k].get(context)

            if row is None:
                continue

            total = self.total(row)

            weight = total / (total + self.tau[k])

            p = (
                weight * self.count(row, word) / total
                + (1-weight)*p
            )

        return p

    # FAST SPARSE PREDICTION
    def predict(self, history):

        scores = defaultdict(float)

        remaining = 1.0

        contexts = self.contexts(history)

        for k in range(len(contexts), 0, -1):

            row = self.tables[k].get(contexts[k-1])

            if row is None:
                continue

            total = self.total(row)

            weight = total / (total+self.tau[k])

            factor = remaining * weight / total

            for word, count in self.items(row):

                scores[word] += factor*count

            remaining *= 1-weight

        base = remaining / (
            self.unigram_total + self.vocab_size
        )

        scores[self.top_word] += 0.0

        return max(
            scores,
            key=lambda word: (
                scores[word]
                + base*(self.unigrams[word]+1),
                -word
            )
        )

    # DELETE PATTERN AND RECOMPACT
    def remove(self, k, context, word):

        table = self.tables[k]

        row = table[context]

        if isinstance(row, int):

            del table[context]

        else:

            count = row.pop(word)

            row[-1] -= count

            # Recompact when only one continuation remains.
            if len(row) == 2:

                remaining_word, remaining_count = next(
                    self.items(row)
                )

                if remaining_count <= COUNT_MASK:

                    table[context] = self.singleton(
                        remaining_word,
                        remaining_count
                    )

        self.entries -= 1

    # ACTUAL CPU DIGM CONTROLLER
    def prune(self):

        target = max(
            self.unigram_entries+1,
            int(self.capacity*0.95)
        )

        budget = target - self.unigram_entries

        n_items = self.entries - self.unigram_entries

        pinned = set()

        recent_budget = max(
            1, int(budget*0.1)
        )

        for key in reversed(self.recent):

            k, context, word = key

            row = self.tables[k].get(context)

            if row is not None and self.count(row, word):

                pinned.add(key)

            if len(pinned) >= recent_budget:
                break

        norm_cache = {}

        def candidates():

            for k in range(1, self.n):

                for context, row in self.tables[k].items():

                    for word, count in self.items(row):

                        cache_key = (k, count)

                        if cache_key not in norm_cache:

                            utility = count*self.weights[k]

                            norm_cache[cache_key] = (
                                1/math.sqrt(1+utility)
                            )

                        yield (
                            (k, context, word),
                            norm_cache[cache_key]
                        )

        removed = evict_one_cpu(
            candidates(),
            n_items,
            budget,
            pinned
        )

        for k, context, word in removed:

            self.remove(k, context, word)

        self.evictions += len(removed)

    def bounded_train(self, tokens):

        history = []

        for word in tokens:

            self.observe(word, history)

            history.append(word)

            history = history[-(self.n-1):]

    def memory_entries(self):

        return self.entries
