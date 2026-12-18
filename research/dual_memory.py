import sys

from collections import OrderedDict

from fast_ablation import DIGMQModel

from domain_shift_long import (
    generate_domain,
    evaluate_phase
)


class DualMemoryDIGM(DIGMQModel):

    def __init__(
        self,
        total_budget=8000,
        short_budget=1024,
        alpha=0.65,
        mode="surprise"
    ):

        super().__init__(
            capacity=total_budget-short_budget,
            decay=0.5,
            q_weight=0,
            n=5
        )

        self.total_budget = total_budget
        self.short_budget = short_budget
        self.alpha = alpha
        self.mode = mode

        self.short_memory = OrderedDict()
        self.short_enabled = False

    def lookup_short(self, history):

        if not self.short_enabled or len(history) < 2:
            return None

        return self.short_memory.get(
            tuple(history[-2:])
        )

    def predict(self, history):

        recent = self.lookup_short(history)

        # Alpha > 0.5 makes the cached token
        # the highest-probability candidate.
        if recent is not None:
            return recent

        return super().predict(history)

    def probability(self, word, history):

        base_p = super().probability(word, history)

        recent = self.lookup_short(history)

        if recent is None:
            return base_p

        # Proper normalized mixture distribution.
        return (
            (1-self.alpha) * base_p
            + self.alpha * int(word == recent)
        )

    def observe(self, word, history):

        if self.short_enabled and len(history) >= 2:

            context = tuple(history[-2:])

            if self.mode == "lru":

                admit = True

            else:

                counts = self.tables[2].get(context)

                admit = False

                if counts:

                    best = max(
                        counts,
                        key=counts.get
                    )

                    total = self.totals[2][context]

                    confidence = counts[best] / total

                    # Unexpected change in a reliable context.
                    admit = (
                        word != best
                        and total >= 2
                        and confidence >= 0.5
                    )

                    # Remove the temporary override
                    # when established knowledge is correct.
                    if word == best:
                        self.short_memory.pop(
                            context, None
                        )

            if admit or context in self.short_memory:

                self.short_memory[context] = word

                self.short_memory.move_to_end(context)

            while len(self.short_memory) > self.short_budget:

                self.short_memory.popitem(last=False)

        # Continue learning in DIGM-managed long-term memory.
        super().observe(word, history)

    def memory_entries(self):

        return (
            super().memory_entries()
            + len(self.short_memory)
        )


if __name__ == "__main__":

    total_budget = int(sys.argv[1])
    short_budget = int(sys.argv[2])

    mode = sys.argv[3]

    warmup = generate_domain(0, 8, 42)

    phases = [
        ("A - Original", generate_domain(0, 2, 100)),
        ("B - Changed", generate_domain(137, 16, 200)),
        ("A - Return", generate_domain(0, 16, 300))
    ]

    vocab = {
        word: i+1
        for i, word in enumerate(sorted(set(warmup)))
    }

    def encode(tokens):
        return [vocab.get(w, 0) for w in tokens]

    model = DualMemoryDIGM(
        total_budget=total_budget,
        short_budget=short_budget,
        alpha=0.65,
        mode=mode
    )

    model.bounded_train(encode(warmup))

    # Activate rapid adaptation after initial learning.
    model.short_enabled = True

    print("Total budget:", total_budget)
    print("Short-term budget:", short_budget)
    print("Mode:", mode)

    for name, tokens in phases:

        evaluate_phase(
            model,
            encode(tokens),
            name
        )

        print(
            "Short-term entries:",
            len(model.short_memory)
        )

        print(
            "Long-term entries:",
            model.entries
        )

        assert model.memory_entries() <= total_budget
