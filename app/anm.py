"""Optional application adapter for the published FastMKN/DIGM research engine."""

from collections import Counter, deque
from pathlib import Path
from array import array
import json
import os
import random
import sys
import tempfile

from app.core import tokenize, milestone_1

RESEARCH = Path(__file__).resolve().parents[1] / "research"
DEFAULT_BUDGET = 90000
MIN_BUDGET = 2048
STATE_VERSION = 1


def engine_class():
    # Research modules currently use flat imports; keep that layout unchanged.
    if str(RESEARCH) not in sys.path:
        sys.path.insert(0, str(RESEARCH))
    try:
        from fast_mkn import FastMKN
    except ImportError as exc:
        raise ValueError(
            "ANM dependencies unavailable. Set up sibling DIGM as described "
            "in research/README.md."
        ) from exc
    return FastMKN


class ANM:
    def __init__(self, stories=None, budget=DEFAULT_BUDGET):
        if budget < MIN_BUDGET:
            raise ValueError(f"ANM memory budget must be at least {MIN_BUDGET}.")
        stories = milestone_1(preserve_stories=True) if stories is None else stories
        counts = Counter(word for story in stories for word in story)
        if not counts:
            raise ValueError("Training corpus is empty.")
        # Reserve a bounded number of IDs for new words without changing
        # the packed context bit width mid-session. ID 0 is unknown.
        limit = min(16384, (budget - 1024) // 4)
        slots = min(limit, len(counts) + 257)
        self.words = ["<unk>"] + [
            word for word, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:slots-1]
        ]
        self.ids = {word: i for i, word in enumerate(self.words)}
        self.model = engine_class()(slots, capacity=budget, mode="adaptive")
        for story in stories:
            self.learn_tokens(story, add_words=False)
        from kneser_ney import estimate_discounts
        self.model.d2 = estimate_discounts(self.model.continuations)
        self.model.d3 = self.model.estimate_trigram_discounts()

    def encode(self, words):
        return [self.ids.get(word, 0) for word in words]

    def learn_tokens(self, words, add_words=True):
        history = []
        for word in words:
            if add_words and word not in self.ids and len(self.words) < self.model.vocab_size:
                self.ids[word] = len(self.words)
                self.words.append(word)
            token = self.ids.get(word, 0)
            self.model.probability(token, history)
            self.model.observe(token, history)
            history = (history + [token])[-2:]

    def learn(self, text):
        self.learn_tokens(tokenize(text))

    def probabilities(self, history):
        # Restrict and renormalize to named words, excluding OOV and any
        # unused reserved IDs. Benchmark predict() is left unchanged.
        encoded = self.encode(history[-2:])
        scores = [self.model.probability(i, encoded) for i in range(1, len(self.words))]
        total = sum(scores)
        if not total > 0:
            raise ValueError("No valid next-word probability mass.")
        return {word: p / total for word, p in zip(self.words[1:], scores)}

    def generate(self, prompt, length=20, seed=None):
        if length < 0:
            raise ValueError("Length cannot be negative.")
        rng = random.Random(seed)
        words = tokenize(prompt) or ["once", "upon"]
        for _ in range(length):
            distribution = self.probabilities(words)
            words.extend(rng.choices(list(distribution), weights=list(distribution.values()), k=1))
        return " ".join(words)

    def save(self, path):
        """Atomically save bounded statistical state as JSON, never executable pickle."""
        model = self.model
        state = {
            "version": STATE_VERSION,
            "words": self.words,
            "slots": model.vocab_size,
            "budget": model.total_capacity,
            "unigrams": list(model.unigrams),
            "ranks": list(model.word_rank),
            "tables": [
                [[context, list(model.items(row))] for context, row in table.items()]
                for table in model.tables[1:]
            ],
            "recent": list(model.recent),
            "cache": list(model.cache),
            "alpha": model.alpha,
            "discounts": [model.d2, model.d3],
            "evictions": model.evictions,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                             dir=path.parent, delete=False) as stream:
                tmp = Path(stream.name)
                json.dump(state, stream, separators=(",", ":"), allow_nan=False)
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, budget=None):
        """Restore JSON produced by this adapter, reconstructing derived counts."""
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state["version"] != STATE_VERSION:
            raise ValueError("Unsupported ANM state version.")
        stored_budget = state["budget"]
        if budget is not None and budget != stored_budget:
            raise ValueError("Memory budget differs from saved state; use a new state file.")
        slots = state["slots"]
        words = state["words"]
        if (stored_budget < MIN_BUDGET
                or not 2 <= slots <= min(16384, (stored_budget - 1024)//4)
                or not 2 <= len(words) <= slots or words[0] != "<unk>"
                or len(set(words)) != len(words)):
            raise ValueError("Invalid ANM state vocabulary or budget.")
        obj = cls.__new__(cls)
        obj.words = words
        obj.ids = {w: i for i, w in enumerate(words)}
        m = obj.model = engine_class()(slots, capacity=stored_budget, mode="adaptive")
        if len(state["unigrams"]) != slots or len(state["ranks"]) != slots:
            raise ValueError("Invalid ANM state counters.")
        m.unigrams = array("Q", state["unigrams"])
        m.word_rank = array("I", state["ranks"])
        m.unigram_total = sum(m.unigrams)
        m.unigram_entries = sum(c > 0 for c in m.unigrams)
        m.entries = m.unigram_entries
        m.top_word = max(range(slots), key=lambda i: (m.unigrams[i], -m.word_rank[i]))
        if len(state["tables"]) != 2:
            raise ValueError("Invalid ANM state tables.")
        for k, table in enumerate(state["tables"], 1):
            for context, pairs in table:
                counts = dict(pairs)
                if (not counts or not 0 <= context < (1 << (k*m.bits))
                        or any(not 0 <= w < slots or c <= 0 for w, c in counts.items())):
                    raise ValueError("Invalid ANM state pattern.")
                # Call increment once per distinct type to rebuild derived
                # continuation counts, then restore the actual occurrence counts.
                for word in counts:
                    m.increment(k, context, word)
                word, count = next(iter(counts.items()))
                if len(counts) == 1 and count <= (1 << 32)-1:
                    m.tables[k][context] = m.singleton(word, count)
                else:
                    m.tables[k][context] = {-1: sum(counts.values()), **counts}
        m.kn_top = max(range(slots), key=lambda w: (m.kn_base[w], -w))
        if len(state["cache"]) > m.cache_size or any(not 0 <= w < slots for w in state["cache"]):
            raise ValueError("Invalid ANM state cache.")
        m.cache = deque(state["cache"])
        m.cache_counts = Counter(m.cache)
        m.recent = deque((tuple(key) for key in state["recent"]), maxlen=8192)
        m.alpha = state["alpha"]
        m.d2, m.d3 = state["discounts"]
        m.evictions = state["evictions"]
        if m.memory_entries() > stored_budget:
            raise ValueError("Saved ANM state exceeds its entry budget.")
        return obj


def open_model(args):
    path = Path(args.state) if args.state else None
    if path is not None and path.exists():
        if args.corpus:
            raise ValueError("Use a new state file to initialize from a different corpus.")
        return ANM.load(path, args.memory_budget)
    stories = None
    if args.corpus:
        text = Path(args.corpus).read_text(encoding="utf-8")
        # Non-empty lines are independent training sequences.
        stories = [tokens for line in text.splitlines() if (tokens := tokenize(line))]
    return ANM(stories, DEFAULT_BUDGET if args.memory_budget is None else args.memory_budget)


def add_anm_options(parser):
    parser.add_argument("--model", choices=["ngram", "anm"], default="ngram",
                        help="Select the original or adaptive DIGM model.")
    parser.add_argument("--memory-budget", type=int, default=None,
                        help="ANM logical entry cap (default: 90000).")
    parser.add_argument("--corpus", help="Optional ANM text corpus (one sequence per line).")
    parser.add_argument("--state", help="Optional ANM JSON checkpoint path.")
    parser.add_argument("--learn", action="store_true",
                        help="Learn from user-supplied text only, not generated text.")


def interactive(model, args):
    print("\nCreative Writing Prompter — ANM")
    print(f"Memory entries: {model.model.memory_entries()}/{model.model.total_capacity}")
    print("Learning:", "enabled" if args.learn else "disabled")
    while True:
        try:
            text = input("\nEnter your sentence (or 'exit'): ").strip()
        except EOFError:
            break
        if text.lower() == "exit":
            break
        words = tokenize(text)
        if not words:
            print("Please enter some words.")
            continue
        print("\nNext-word suggestions:")
        for word, p in sorted(model.probabilities(words).items(), key=lambda x: (-x[1], x[0]))[:5]:
            print(f"{word}: {p:.4f}")
        try:
            answer = input("\nGenerate a continuation? (yes/no): ").strip().lower()
        except EOFError:
            break
        if answer == "yes":
            print("\nGenerated story:")
            print(model.generate(text, length=10, seed=42))
        if args.learn:
            model.learn(text)
            if args.state:
                model.save(args.state)
    if args.state:
        model.save(args.state)
