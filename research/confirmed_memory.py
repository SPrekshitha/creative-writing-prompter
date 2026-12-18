from collections import OrderedDict

from dual_memory import DualMemoryDIGM
from fast_ablation import DIGMQModel


class ConfirmedMemory(DualMemoryDIGM):

    def __init__(self, confirmations=2, **kwargs):

        kwargs["mode"] = "surprise"

        super().__init__(**kwargs)

        self.confirmations = confirmations

        # context -> (candidate, repeat count)
        self.pending = OrderedDict()

    def observe(self, word, history):

        if self.short_enabled and len(history) >= 2:

            context = tuple(history[-2:])

            counts = self.tables[2].get(context)

            base = None
            reliable = False

            if counts:

                base = max(counts, key=counts.get)

                total = self.totals[2][context]

                reliable = (
                    total >= 2
                    and counts[base]/total >= 0.5
                )

            current = self.short_memory.get(
                context, base
            )

            if reliable or context in self.short_memory:

                if word == current:

                    # Existing knowledge confirmed.
                    self.pending.pop(context, None)

                else:

                    candidate, repeats = self.pending.get(
                        context, (None, 0)
                    )

                    if candidate == word:

                        repeats += 1

                    else:

                        candidate = word
                        repeats = 1

                    if repeats >= self.confirmations:

                        # New observation confirmed.
                        self.pending.pop(context, None)

                        if reliable and word == base:

                            self.short_memory.pop(
                                context, None
                            )

                        else:

                            self.short_memory[context] = word

                            self.short_memory.move_to_end(
                                context
                            )

                    else:

                        self.pending[context] = (
                            candidate,
                            repeats
                        )

                        self.pending.move_to_end(context)

            # Pending and accepted memories share a budget.
            while (
                len(self.pending)
                + len(self.short_memory)
                > self.short_budget
            ):

                if self.pending:

                    self.pending.popitem(last=False)

                else:

                    self.short_memory.popitem(last=False)

        # Update the DIGM-managed long-term model.
        DIGMQModel.observe(self, word, history)

    def memory_entries(self):

        return (
            super().memory_entries()
            + len(self.pending)
        )
