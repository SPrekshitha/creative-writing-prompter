from collections import Counter, defaultdict, deque
from array import array


class Row:

    __slots__ = ("counts", "total", "hist")

    def __init__(self):

        self.counts = Counter()
        self.total = 0
        self.hist = [0, 0, 0]

    def add(self, word):

        old = self.counts[word]

        if old == 0:
            self.hist[0] += 1
        elif old == 1:
            self.hist[0] -= 1
            self.hist[1] += 1
        elif old == 2:
            self.hist[1] -= 1
            self.hist[2] += 1

        self.counts[word] += 1
        self.total += 1

        return old == 0


def estimate_discounts(table):

    coc = Counter()

    for row in table.values():

        for count in row.counts.values():

            if count <= 4:
                coc[count] += 1

    n1, n2, n3, n4 = [
        coc[i] for i in range(1, 5)
    ]

    if not n1 or not n2:
        return [0.75] * 3

    y = n1 / (n1 + 2*n2)

    d1 = 1 - 2*y*n2/n1

    d2 = 2 - 3*y*n3/n2 if n3 else 0.75

    d3 = 3 - 4*y*n4/n3 if n3 and n4 else 0.75

    return [
        min(0.99, max(0.01, d1)),
        min(1.99, max(0.01, d2)),
        min(2.99, max(0.01, d3))
    ]


class OnlineMKN:

    def __init__(self, vocab_size, cache_weight=0.0):

        self.n = 3
        self.vocab_size = vocab_size

        self.trigrams = {}
        self.continuations = {}

        self.seen_bigrams = set()

        self.base = array("Q", [0]) * vocab_size
        self.base_total = 0
        self.top_word = 0

        self.d3 = [0.75] * 3
        self.d2 = [0.75] * 3

        self.cache_weight = cache_weight

        self.cache = deque()
        self.cache_counts = Counter()

        self.cache_size = 256

    def observe(self, word, history):

        if history:

            pair = (history[-1], word)

            if pair not in self.seen_bigrams:

                self.seen_bigrams.add(pair)

                self.base[word] += 1
                self.base_total += 1

                if (
                    self.base[word] > self.base[self.top_word]
                    or (
                        self.base[word] == self.base[self.top_word]
                        and word < self.top_word
                    )
                ):

                    self.top_word = word

        if len(history) >= 2:

            context = tuple(history[-2:])

            row = self.trigrams.get(context)

            if row is None:

                row = Row()

                self.trigrams[context] = row

            new_type = row.add(word)

            # Lower-order counts use distinct predecessors.
            if new_type:

                prev = history[-1]

                lower = self.continuations.get(prev)

                if lower is None:

                    lower = Row()

                    self.continuations[prev] = lower

                lower.add(word)

        if self.cache_weight > 0:

            self.cache.append(word)
            self.cache_counts[word] += 1

            if len(self.cache) > self.cache_size:

                removed = self.cache.popleft()

                self.cache_counts[removed] -= 1

                if self.cache_counts[removed] == 0:

                    del self.cache_counts[removed]

    def bounded_train(self, tokens):

        history = []

        for word in tokens:

            self.observe(word, history)

            history.append(word)
            history = history[-2:]

        # Estimate discounts using initial training only.
        self.d3 = estimate_discounts(self.trigrams)

        self.d2 = estimate_discounts(
            self.continuations
        )

    def base_probability(self, word):

        return (
            (self.base[word]+0.1)
            / (
                self.base_total
                + 0.1*self.vocab_size
            )
        )

    @staticmethod
    def discount(count, values):

        return values[min(count, 3)-1] if count else 0

    def backoff_mass(self, row, discounts):

        return (
            sum(
                h*d for h, d in
                zip(row.hist, discounts)
            )
            / row.total
        )

    def components(self, history):

        rows = []

        if len(history) >= 2:

            row = self.trigrams.get(
                tuple(history[-2:])
            )

            if row:
                rows.append((row, self.d3))

        if history:

            row = self.continuations.get(history[-1])

            if row:
                rows.append((row, self.d2))

        return rows

    def probability(self, word, history):

        p = self.base_probability(word)

        for row, discounts in reversed(
            self.components(history)
        ):

            count = row.counts[word]

            p = (
                max(0, count-self.discount(count, discounts))
                / row.total
                + self.backoff_mass(row, discounts)*p
            )

        if self.cache_weight and self.cache:

            cache_p = (
                self.cache_counts[word]
                / len(self.cache)
            )

            p = (
                (1-self.cache_weight)*p
                + self.cache_weight*cache_p
            )

        return p

    def predict(self, history):

        scores = defaultdict(float)
        remaining = 1.0

        for row, discounts in self.components(history):

            for word, count in row.counts.items():

                scores[word] += remaining * (
                    max(
                        0,
                        count-self.discount(count, discounts)
                    )
                    / row.total
                )

            remaining *= self.backoff_mass(
                row, discounts
            )

        scores[self.top_word] += 0.0

        use_cache = bool(
            self.cache_weight and self.cache
        )

        if use_cache:

            for word in self.cache_counts:
                scores[word] += 0.0

        def value(word):

            p = scores[word] + (
                remaining*self.base_probability(word)
            )

            if use_cache:

                p = (
                    (1-self.cache_weight)*p
                    + self.cache_weight
                    * self.cache_counts[word]
                    / len(self.cache)
                )

            return p, -word

        return max(scores, key=value)

    def memory_entries(self):

        return (
            len(self.seen_bigrams)
            + sum(
                len(row.counts)
                for row in self.trigrams.values()
            )
            + sum(
                len(row.counts)
                for row in self.continuations.values()
            )
            + self.vocab_size
            + len(self.cache)
        )
