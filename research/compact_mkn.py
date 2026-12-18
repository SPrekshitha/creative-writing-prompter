import math
from array import array
from collections import Counter, defaultdict

from compact_memory import CompactDIGM, evict_one_cpu
from kneser_ney import Row, estimate_discounts


class CompactMKN(CompactDIGM):

    def __init__(self, vocab_size, capacity=None):

        super().__init__(
            vocab_size=vocab_size,
            n=3,
            capacity=None,
            decay=0.5
        )

        self.total_capacity = capacity

        self.continuations = {}

        self.kn_base = array("Q", [0]) * vocab_size
        self.kn_total = 0

        self.kn_top = 0
        self.aux_entries = 0

        self.d2 = [0.75] * 3
        self.d3 = [0.75] * 3

        self.mask = (1 << self.bits)-1

        if capacity and capacity <= 2*vocab_size+1:

            raise ValueError("Memory budget too small")

    def increment(self, k, context, word):

        row = self.tables[k].get(context)

        new_type = (
            row is None
            or self.count(row, word) == 0
        )

        super().increment(k, context, word)

        if not new_type:
            return

        if k == 1:

            self.kn_base[word] += 1
            self.kn_total += 1

            if (
                self.kn_base[word] > self.kn_base[self.kn_top]
                or (
                    self.kn_base[word] == self.kn_base[self.kn_top]
                    and word < self.kn_top
                )
            ):

                self.kn_top = word

        elif k == 2:

            previous = context & self.mask

            lower = self.continuations.get(previous)

            if lower is None:

                lower = Row()

                self.continuations[previous] = lower

            if lower.add(word):

                self.aux_entries += 1

    def remove(self, k, context, word):

        if k == 1:

            self.kn_base[word] -= 1
            self.kn_total -= 1

        elif k == 2:

            previous = context & self.mask

            lower = self.continuations[previous]

            old = lower.counts[word]

            # Update continuation count-of-counts.
            if old == 1:

                lower.hist[0] -= 1

            elif old == 2:

                lower.hist[1] -= 1
                lower.hist[0] += 1

            elif old == 3:

                lower.hist[2] -= 1
                lower.hist[1] += 1

            lower.counts[word] -= 1
            lower.total -= 1

            if lower.counts[word] == 0:

                del lower.counts[word]

                self.aux_entries -= 1

            if lower.total == 0:

                del self.continuations[previous]

        super().remove(k, context, word)

    def estimate_trigram_discounts(self):

        coc = Counter()

        for row in self.tables[2].values():

            for _, count in self.items(row):

                if count <= 4:
                    coc[count] += 1

        n1, n2, n3, n4 = [
            coc[i] for i in range(1, 5)
        ]

        if not n1 or not n2:

            return [0.75]*3

        y = n1 / (n1+2*n2)

        d1 = 1-2*y*n2/n1

        d2 = 2-3*y*n3/n2 if n3 else 0.75

        d3 = 3-4*y*n4/n3 if n3 and n4 else 0.75

        return [
            min(0.99, max(0.01, d1)),
            min(1.99, max(0.01, d2)),
            min(2.99, max(0.01, d3))
        ]

    def bounded_train(self, tokens):

        super().bounded_train(tokens)

        self.d2 = estimate_discounts(
            self.continuations
        )

        self.d3 = self.estimate_trigram_discounts()

        print("MKN lower discounts:", self.d2)
        print("MKN upper discounts:", self.d3)

    def base_probability(self, word):

        return (
            (self.kn_base[word]+0.1)
            / (self.kn_total+0.1*self.vocab_size)
        )

    @staticmethod
    def discount(count, values):

        return values[min(count, 3)-1] if count else 0

    def components(self, history):

        result = []

        contexts = self.contexts(history)

        if len(contexts) >= 2:

            row = self.tables[2].get(contexts[1])

            if row is not None:

                result.append(
                    (row, self.total(row), self.d3, True)
                )

        if history:

            row = self.continuations.get(history[-1])

            if row:

                result.append(
                    (row, row.total, self.d2, False)
                )

        return result

    def pairs(self, row, packed):

        if packed:

            return self.items(row)

        return row.counts.items()

    def probability(self, word, history):

        p = self.base_probability(word)

        for row, total, discounts, packed in reversed(
            self.components(history)
        ):

            count = (
                self.count(row, word)
                if packed
                else row.counts[word]
            )

            mass = sum(
                self.discount(c, discounts)
                for _, c in self.pairs(row, packed)
            )

            p = (
                max(
                    0,
                    count-self.discount(count, discounts)
                ) / total
                + (mass/total)*p
            )

        return p

    def predict(self, history):

        scores = defaultdict(float)

        remaining = 1.0

        for row, total, discounts, packed in (
            self.components(history)
        ):

            mass = 0.0

            for word, count in self.pairs(row, packed):

                d = self.discount(count, discounts)

                scores[word] += (
                    remaining * (count-d) / total
                )

                mass += d

            remaining *= mass/total

        scores[self.kn_top] += 0.0

        return max(
            scores,
            key=lambda word: (
                scores[word]
                + remaining*self.base_probability(word),
                -word
            )
        )

    def memory_entries(self):

        return (
            self.entries
            + self.aux_entries
            + self.vocab_size
        )

    def observe(self, word, history):

        super().observe(word, history)

        if (
            self.total_capacity
            and self.memory_entries() > self.total_capacity
        ):

            self.prune_mkn()

    def prune_mkn(self):

        target = max(
            2*self.vocab_size+1,
            int(self.total_capacity*0.95)
        )

        excess = self.memory_entries()-target

        n_items = self.entries-self.unigram_entries

        budget = max(1, n_items-excess)

        pinned = set()

        recent_budget = max(1, int(budget*0.1))

        for key in reversed(self.recent):

            k, context, word = key

            row = self.tables[k].get(context)

            if row is not None and self.count(row, word):

                pinned.add(key)

            if len(pinned) >= recent_budget:
                break

        def candidates():

            for k in range(1, self.n):

                for context, row in self.tables[k].items():

                    for word, count in self.items(row):

                        utility = count*self.weights[k]

                        yield (
                            (k, context, word),
                            1 / math.sqrt(1+utility)
                        )

        removed = evict_one_cpu(
            candidates(),
            n_items,
            budget,
            pinned
        )

        for k, context, word in removed:

            self.remove(k, context, word)

            self.evictions += 1

            # A removed pattern may also free
            # an auxiliary continuation record.
            if self.memory_entries() <= target:

                break

        self.kn_top = max(
            range(self.vocab_size),
            key=lambda w: (self.kn_base[w], -w)
        )

        assert self.memory_entries() <= self.total_capacity
