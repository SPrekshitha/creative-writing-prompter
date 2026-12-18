from collections import OrderedDict

from confirmed_memory import ConfirmedMemory
from fast_ablation import DIGMQModel


class RecallMemory(ConfirmedMemory):

    def __init__(self, **kwargs):

        super().__init__(**kwargs)

        self.archive = OrderedDict()
        self.evidence = OrderedDict()

        self.active_bank = 1
        self.switches = 0

    def lookup_short(self, history):

        if not self.short_enabled or len(history) < 2:
            return None

        context = tuple(history[-2:])

        if self.active_bank == 0:
            return self.archive.get(context)

        return self.short_memory.get(context)

    def detect_environment(self, context, word):

        old = self.archive.get(context)
        new = self.short_memory.get(context)

        if old is None or new is None or old == new:
            return

        if word == old:
            vote = 0
        elif word == new:
            vote = 1
        else:
            return

        self.evidence[context] = vote
        self.evidence.move_to_end(context)

        while len(self.evidence) > 8:
            self.evidence.popitem(last=False)

        if len(self.evidence) < 8:
            return

        new_votes = sum(self.evidence.values())
        old_votes = len(self.evidence) - new_votes

        proposed = self.active_bank

        if old_votes >= 6:
            proposed = 0
        elif new_votes >= 6:
            proposed = 1

        if proposed != self.active_bank:

            self.active_bank = proposed
            self.switches += 1
            self.evidence.clear()

            print(
                "Memory switch:",
                self.active_bank,
                "| Switches:",
                self.switches
            )

    def observe(self, word, history):

        if self.short_enabled and len(history) >= 2:

            context = tuple(history[-2:])

            if context in self.archive:

                self.detect_environment(context, word)
                self.archive.move_to_end(context)

                if context in self.short_memory:
                    self.short_memory.move_to_end(context)

            else:

                counts = self.tables[2].get(context)

                if counts:

                    base = max(counts, key=counts.get)
                    total = self.totals[2][context]

                    reliable = (
                        total >= 2
                        and counts[base]/total >= 0.5
                    )

                    if reliable and word != base:

                        candidate, repeats = self.pending.get(
                            context, (None, 0)
                        )

                        if candidate == word:
                            repeats += 1
                        else:
                            candidate = word
                            repeats = 1

                        if repeats >= self.confirmations:

                            self.archive[context] = base
                            self.short_memory[context] = word
                            self.pending.pop(context, None)

                        else:

                            self.pending[context] = (
                                candidate,
                                repeats
                            )

                            self.pending.move_to_end(context)

                    elif word == base:

                        self.pending.pop(context, None)

            self.enforce_recall_budget()

        DIGMQModel.observe(self, word, history)

    def enforce_recall_budget(self):

        while (
            len(self.archive)
            + len(self.short_memory)
            + len(self.pending)
            + len(self.evidence)
            > self.short_budget
        ):

            if self.pending:
                self.pending.popitem(last=False)

            elif self.archive:

                context, _ = self.archive.popitem(
                    last=False
                )

                self.short_memory.pop(context, None)
                self.evidence.pop(context, None)

            elif self.evidence:
                self.evidence.popitem(last=False)

            else:
                self.short_memory.popitem(last=False)

    def memory_entries(self):

        return (
            super().memory_entries()
            + len(self.archive)
            + len(self.evidence)
        )
