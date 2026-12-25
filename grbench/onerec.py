"""Local OneRec-1.7B snapshot and fixed-length SID-shaped systems inputs."""
import hashlib
import json
from pathlib import Path
import random
import re


def snapshot(assets):
    root = assets / "models" / "OneRec-1.7B"
    if (root / "config.json").is_file():
        return root
    candidates = [p.parent for p in root.glob("*/config.json") if not p.parent.name.startswith(".")]
    if len(candidates) != 1:
        raise ValueError(f"Expected config.json in {root} or one revision subdirectory, "
                         f"found {len(candidates)} revisions. Check the container's GR_ROOT.")
    return candidates[0]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class OneRec:
    """Use the snapshot's actual SID vocabulary, never infer token IDs by offset."""

    def __init__(self, assets, history_tokens, seed):
        self.path = snapshot(assets)
        config = read(self.path / "config.json")
        required = {"model_type": "qwen3", "num_hidden_layers": 28, "hidden_size": 2048,
                    "num_key_value_heads": 8, "num_attention_heads": 16, "head_dim": 128}
        if any(config.get(k) != v for k, v in required.items()):
            raise ValueError("Unexpected OneRec-1.7B geometry. Inspect config.json.")
        index = self.path / "model.safetensors.index.json"
        names = set(read(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        if not names or any(Path(n).name != n or not n.endswith(".safetensors") for n in names):
            raise ValueError("Invalid OneRec safetensors index")
        # This identifies the config and tokenizer, not a checksum of the weights.
        digest = hashlib.sha256()
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            digest.update((self.path / name).read_bytes())
        if index.is_file():
            digest.update(index.read_bytes())
        self.config_digest = digest.hexdigest()
        self.weights = {}
        for name in sorted(names):
            file = self.path / name
            if not file.is_file() or file.stat().st_size < 1024:
                raise ValueError(f"Missing or incomplete OneRec shard {name}. Check for Git LFS pointers.")
            self.weights[name] = file.stat().st_size
        tokens = read(self.path / "tokenizer_config.json").get("added_tokens_decoder", {})
        vocab = {v["content"]: int(i) for i, v in tokens.items()}
        if "<|sid_begin|>" not in vocab:
            vocab = {v["content"]: v["id"] for v in read(self.path / "tokenizer.json")["added_tokens"]}
        self.begin, self.end = vocab["<|sid_begin|>"], vocab["<|sid_end|>"]
        stages = {stage: {} for stage in "abc"}
        for token, idx in vocab.items():
            match = re.fullmatch(r"<s_([abc])_(\d+)>", token)
            if match:
                stages[match[1]][int(match[2])] = idx
        self.ids = [tuple(d[k] for k in sorted(d)) for d in stages.values()]
        self.allowed = [set(row) for row in self.ids]
        all_ids = {self.begin, self.end}.union(*self.allowed)
        if (min(map(len, self.ids)) < 64 or min(all_ids) < 0 or max(all_ids) >= config["vocab_size"]
                or len(all_ids) != 2 + sum(map(len, self.ids))):
            raise ValueError("Expected three disjoint OneRec SID token families a/b/c")
        self.history_tokens = history_tokens
        self.seed = seed
        # Reserve one final sid_begin and four ordinary header IDs for the 1000-token case.
        self.slots, self.header = divmod(history_tokens - 1, 5)

    def item(self, index):
        # Injective base-64 ordinal for the pre-window catalog. Not a learned SID.
        if not 0 <= index < 64**3:
            raise ValueError("Too many distinct pre-window items for the benchmark encoding")
        a, b, c = self.ids
        return a[index // 4096], b[index // 64 % 64], c[index % 64]

    def prompt(self, key, history):
        if len(history) % 3 or len(history) > self.slots * 3:
            raise ValueError("Unexpected history length for OneRec")
        rng = random.Random(self.seed * 1000000 + key)
        prompt = [1000 + rng.randrange(1000) for _ in range(self.header)]
        for _ in range(self.slots - len(history) // 3):
            prompt.extend((self.begin, *(rng.choice(row) for row in self.ids), self.end))
        for i in range(0, len(history), 3):
            prompt.extend((self.begin, *history[i:i+3], self.end))
        prompt.append(self.begin)
        if len(prompt) != self.history_tokens:
            raise ValueError("Expected fixed-length OneRec input")
        return prompt
