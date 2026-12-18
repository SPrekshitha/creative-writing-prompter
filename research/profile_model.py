import sys
import time
import psutil
import resource

from pathlib import Path
from baseline import NGramModel, tokenize, evaluate
from adaptive import AdaptiveNGram


process = psutil.Process()


def ram_mb():
    return process.memory_info().rss / (1024 ** 2)


mode = sys.argv[1]
text = Path(sys.argv[2]).read_text(encoding="utf-8")

tokens = tokenize(text)
split = int(len(tokens) * 0.8)

train = tokens[:split]
test = tokens[split:][:20000]

if mode == "baseline":
    model = NGramModel(n=5)

elif mode == "adaptive":
    model = AdaptiveNGram(
        n=5,
        tau=[5, 100, 100, 100, 100]
    )

else:
    raise ValueError("Use baseline or adaptive")


ram_before = ram_mb()

start = time.perf_counter()
model.train(train)
training_time = time.perf_counter() - start

ram_after = ram_mb()

results = evaluate(model, test)

# Linux reports ru_maxrss in KiB.
peak_ram = resource.getrusage(
    resource.RUSAGE_SELF
).ru_maxrss / 1024

print(f"\n--- {mode.upper()} ---")
print(f"Memory entries: {model.memory_entries()}")
print(f"RAM before training: {ram_before:.2f} MB")
print(f"RAM after training: {ram_after:.2f} MB")
print(f"Training RSS increase: {ram_after-ram_before:.2f} MB")
print(f"Peak process RAM: {peak_ram:.2f} MB")

print(f"Training time: {training_time:.3f}s")
print(f"Accuracy: {results['accuracy']:.2f}%")
print(f"Perplexity: {results['perplexity']:.2f}")

print(
    f"Latency: "
    f"{results['seconds']/len(test)*1000:.3f} ms/token"
)

print(
    f"Throughput: "
    f"{len(test)/results['seconds']:.2f} tokens/s"
)
