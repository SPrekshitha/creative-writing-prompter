# ANM v0.1.0 — Preliminary Experimental Results

## Real-Text Domain Shift

Online prediction and learning across three phases:

1. Stories
2. Science
3. Return to Stories

| Model | Stories PPL | Science PPL | Return PPL | Final RSS (MB) | Return tokens/s |
|---|---:|---:|---:|---:|---:|
| Online MKN | 40.02 | 235.22 | 27.33 | 47.67 | 6049 |
| Online MKN + Cache | 39.15 | 194.20 | 28.58 | 46.99 | 3722 |
| Compact MKN | 40.02 | 235.22 | 27.33 | 36.48 | 4266 |
| DIGM-MKN (90K) | 40.80 | 236.61 | 33.52 | 35.59 | 6212 |
| Adaptive DIGM-MKN (90K) | 38.61 | 194.49 | 32.40 | 35.52 | 4903 |

Compared with the uncapped MKN + Cache baseline,
Adaptive DIGM-MKN achieved:

- 24.4% lower final process RSS.
- 31.7% higher throughput during the return phase.
- Comparable science-domain perplexity.
- Higher perplexity during the return phase.

## Synthetic Associative Recall

20% association noise, 512 topics and 8,000 memory entries.

| Seed | Confirmation Only | Recall Memory |
|---|---:|---:|
| 42 | 56.25% | 99.77% |
| 123 | 57.00% | 99.77% |
| 777 | 54.10% | 99.77% |

Metric: clean association accuracy during the return phase.

## Compact Memory Representation

| Representation | Final RSS |
|---|---:|
| Reference 5-gram | 45.47 MB |
| Compact 5-gram | 34.25 MB |

Both representations achieved identical reported accuracy
and perplexity across the three evaluation phases.

## Limitations and Negative Results

- Query-aware selection provided marginal improvements
  with additional computational overhead.
- Global recall switching was unstable on natural text.
- Associative recall results depend on structured synthetic tasks.
- Memory-entry budgets are not strict RAM budgets.
- Throughput depends on hardware, workload and implementation.
- The real-text development stream was reused for tuning.
- The online MKN implementation requires independent validation.
- These results do not establish state-of-the-art performance.

All results are preliminary CPU-only experiments.
