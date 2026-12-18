import sys
import types
import torch

from pathlib import Path

source = (
    Path(__file__).resolve().parents[2]
    / "DIGM" / "digm"
)

package = types.ModuleType("digm_core")
package.__path__ = [str(source)]
sys.modules["digm_core"] = package

from digm_core.config import DIGMConfig
from digm_core.selection import keep_one
from digm_core.selection_cpu import evict_one_cpu


torch.manual_seed(42)

for n in [100, 1000, 10000]:

    for ratio in [0.25, 0.5, 0.75]:

        budget = int(n * ratio)

        norms = torch.randperm(n).float() + 1

        keys = norms.reshape(n, 1, 1)

        kv = torch.cat(
            [keys, torch.zeros_like(keys)],
            dim=-1
        )

        cfg = DIGMConfig(
            sel="one",
            budget=budget,
            lstar=0,
            n_sink=0,
            pool=1,
            recent_frac=0.1
        )

        original = keep_one(
            cfg,
            lambda layer: kv,
            n, n, 1,
            torch.device("cpu")
        )

        recent = max(int(budget * 0.1), 1)

        pinned = set(range(n-recent, n))

        evicted = evict_one_cpu(
            enumerate(norms.tolist()),
            n,
            budget,
            pinned
        )

        cpu_keep = set(range(n)) - set(evicted)

        assert cpu_keep == set(original.tolist())

        print(f"PASS: n={n}, keep={ratio}")

print("\nCPU backend matches original DIGM in all tests.")
