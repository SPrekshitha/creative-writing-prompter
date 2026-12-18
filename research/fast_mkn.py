from collections import defaultdict, Counter, deque

from compact_mkn import CompactMKN


class FastMKN(CompactMKN):

    def __init__(self, vocab_size, capacity=None, mode="fast"):

        super().__init__(vocab_size, capacity)

        self.mode = mode

        self.cached_history = None
        self.cached_distribution = None

        self.cache = deque()
        self.cache_counts = Counter()

        self.cache_size = 256

        self.alpha = 0.0 if mode == "fast" else 0.2

        self.learning_rate = 0.02

    # COMPUTE DISTRIBUTION ONLY ONCE
    def distribution(self, history):

        key = tuple(history[-2:])

        if self.cached_history == key:

            return self.cached_distribution

        scores = defaultdict(float)
        remaining = 1.0

        for row, total, discounts, packed in (
            self.components(history)
        ):

            mass = 0.0

            for word, count in self.pairs(row, packed):

                d = self.discount(count, discounts)

                scores[word] += (
                    remaining*(count-d)/total
                )

                mass += d

            remaining *= mass/total

        self.cached_history = key

        self.cached_distribution = (
            scores, remaining
        )

        return self.cached_distribution

    def mkn_probability(self, word, history):

        scores, remaining = self.distribution(history)

        return (
            scores.get(word, 0.0)
            + remaining*self.base_probability(word)
        )

    def probability(self, word, history):

        p = self.mkn_probability(word, history)

        if self.alpha and self.cache:

            cache_p = (
                self.cache_counts[word]
                / len(self.cache)
            )

            p = (
                (1-self.alpha)*p
                + self.alpha*cache_p
            )

        return p

    def predict(self, history):

        scores, remaining = self.distribution(history)

        candidates = set(scores)

        candidates.add(self.kn_top)

        if self.alpha and self.cache:

            candidates.update(self.cache_counts)

        base_scale = remaining / (
            self.kn_total + 0.1*self.vocab_size
        )

        use_cache = bool(self.alpha and self.cache)

        cache_scale = (
            self.alpha / len(self.cache)
            if use_cache else 0.0
        )

        def score(word):

            p = (
                scores.get(word, 0.0)
                + base_scale*(self.kn_base[word]+0.1)
            )

            if use_cache:

                p = (
                    (1-self.alpha)*p
                    + cache_scale*self.cache_counts[word]
                )

            return p, -word

        return max(candidates, key=score)

    def observe(self, word, history):

        # Adapt cache weight using only the actual
        # token after prediction.
        if (
            self.mode == "adaptive"
            and self.cached_history == tuple(history[-2:])
            and self.cache
        ):

            base_p = self.mkn_probability(
                word, history
            )

            cache_p = (
                self.cache_counts[word]
                / len(self.cache)
            )

            mixture = (
                (1-self.alpha)*base_p
                + self.alpha*cache_p
            )

            responsibility = (
                self.alpha*cache_p
                / max(mixture, 1e-12)
            )

            self.alpha = (
                (1-self.learning_rate)*self.alpha
                + self.learning_rate*responsibility
            )

            self.alpha = min(
                0.5, max(0.02, self.alpha)
            )

        # Invalidate distribution after model update.
        self.cached_history = None
        self.cached_distribution = None

        super().observe(word, history)

        if self.mode != "fast":

            self.cache.append(word)

            self.cache_counts[word] += 1

            if len(self.cache) > self.cache_size:

                removed = self.cache.popleft()

                self.cache_counts[removed] -= 1

                if self.cache_counts[removed] == 0:

                    del self.cache_counts[removed]

        if (
            self.total_capacity
            and self.memory_entries() > self.total_capacity
        ):

            self.prune_mkn()

    def memory_entries(self):

        return (
            super().memory_entries()
            + len(self.cache)
            + len(self.cache_counts)
        )
