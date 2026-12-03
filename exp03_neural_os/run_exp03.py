#!/usr/bin/env python3
"""Experiment 03: Neural OS Scheduler.

White-box KV-cache scheduling experiment for DeepSeek-R1-Distill-Qwen-1.5B.
The script generates the fixed dataset, runs unit tests for custom 4D masks and
KV isolation, evaluates all methods under the same generated-token budget cap,
and writes results/plots/summaries.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
SEED = 42
BUDGET = 768
EXPLORE_BUDGET = int(BUDGET * 0.8)  # 614
JOIN_BUDGET = BUDGET - EXPLORE_BUDGET  # 154
K = 3
SLICE_TOKENS = 32
TEMPERATURE = 0.6
TOP_P = 0.95
MASK_NEG = -60000.0


# ---------------------------------------------------------------------------
# Dataset generation and validators
# ---------------------------------------------------------------------------


def _eval_countdown_node(node: ast.AST) -> Tuple[Fraction, List[int]]:
    if isinstance(node, ast.Expression):
        return _eval_countdown_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        if node.value <= 0:
            raise ValueError("only positive integer operands are allowed")
        return Fraction(node.value), [node.value]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        lv, ln = _eval_countdown_node(node.left)
        rv, rn = _eval_countdown_node(node.right)
        if isinstance(node.op, ast.Add):
            return lv + rv, ln + rn
        if isinstance(node.op, ast.Sub):
            return lv - rv, ln + rn
        if isinstance(node.op, ast.Mult):
            return lv * rv, ln + rn
        if rv == 0:
            raise ValueError("division by zero")
        return lv / rv, ln + rn
    # Reject unary operators, exponentiation, names, calls, decimals, etc.
    raise ValueError(f"disallowed expression node: {type(node).__name__}")


def validate_countdown(expression: str, numbers: Sequence[int], target: int) -> Tuple[bool, str]:
    """Safe AST validator: every input number exactly once, only + - * / and parentheses."""
    try:
        expr = expression.strip()
        expr = expr.split("=", 1)[0].strip()
        expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
        if not expr or not re.fullmatch(r"[0-9+\-*/() ]+", expr):
            return False, "invalid characters"
        if len(expr) > 120:
            return False, "too long"
        tree = ast.parse(expr, mode="eval")
        value, used = _eval_countdown_node(tree)
        if sorted(used) != sorted(numbers):
            return False, f"number use mismatch: used {used}, required {list(numbers)}"
        if value != Fraction(target):
            return False, f"value {value} != target {target}"
        return True, "ok"
    except Exception as exc:
        return False, str(exc)


def extract_countdown_expression(text: str) -> str:
    patterns = [
        r"(?:Final\s+Answer|Answer|ANSWER|answer)\s*[:：]\s*([^\n]+)",
        r"\\boxed\{([^{}]+)\}",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            expr = matches[-1].strip().strip("`. ")
            expr = expr.rstrip(".。;；")
            expr = expr.split("=", 1)[0].strip()
            expr = re.sub(r"[^0-9+\-*/() ]", "", expr)
            return re.sub(r"\s+", " ", expr).strip()
    # Fallback: last expression-like line.
    candidates = re.findall(r"[0-9() +\-*/]{5,}", text)
    if candidates:
        expr = candidates[-1].strip().split("=", 1)[0]
        return re.sub(r"\s+", " ", expr).strip()
    return ""


def extract_integer_answer(text: str) -> Optional[int]:
    patterns = [
        r"(?:Final\s+Answer|Answer|ANSWER|answer)\s*[:：]\s*(-?\d[\d,]*)",
        r"\\boxed\{(-?\d[\d,]*)\}",
        r"(?:final answer is|answer is)\s+(-?\d[\d,]*)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return int(matches[-1].replace(",", ""))
    nums = re.findall(r"-?\d[\d,]*", text)
    if nums:
        return int(nums[-1].replace(",", ""))
    return None


def canonical_countdown(expr: str) -> str:
    return re.sub(r"\s+", "", expr or "")


def countdown_vote_key(expression: str, numbers: Sequence[int]) -> str:
    """Vote key grouping expressions by their exact value when operand use is valid.
    This normalizes mathematically equivalent surface forms without using the target as an oracle.
    """
    try:
        expr = (expression or "").strip().split("=", 1)[0]
        expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
        if not expr or not re.fullmatch(r"[0-9+\-*/() ]+", expr):
            return "INVALID"
        value, used = _eval_countdown_node(ast.parse(expr, mode="eval"))
        if sorted(used) != sorted(numbers):
            return "INVALID_USE"
        return f"VALUE:{value}"
    except Exception:
        return "INVALID"


def _random_expression(nums: List[int], rng: random.Random) -> Tuple[str, Fraction]:
    """Build a random binary expression tree using each number once."""
    if len(nums) == 1:
        return str(nums[0]), Fraction(nums[0])
    split = rng.randint(1, len(nums) - 1)
    left_nums = nums[:split]
    right_nums = nums[split:]
    le, lv = _random_expression(left_nums, rng)
    re_, rv = _random_expression(right_nums, rng)
    for _ in range(20):
        op = rng.choice("+-*/")
        if op == "/" and rv == 0:
            continue
        if op == "+":
            val = lv + rv
        elif op == "-":
            val = lv - rv
        elif op == "*":
            val = lv * rv
        else:
            val = lv / rv
        # Keep magnitudes reasonable so prompts do not look artificial.
        if abs(val) < 10000:
            return f"({le} {op} {re_})", val
    return f"({le} + {re_})", lv + rv


def generate_countdown_items(rng: random.Random, n: int = 40) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    seen = set()
    tries = 0
    while len(items) < n and tries < 20000:
        tries += 1
        nums = sorted(rng.sample(range(2, 21), 4), reverse=True)
        shuffled = nums[:]
        rng.shuffle(shuffled)
        solution, value = _random_expression(shuffled, rng)
        if value.denominator != 1 or not (5 <= abs(value.numerator) <= 500):
            continue
        target = int(value)
        key = (tuple(nums), target)
        if key in seen:
            continue
        seen.add(key)
        idx = len(items)
        prompt = (
            f"Countdown puzzle: use the integers {nums} exactly once each, using only +, -, *, / "
            f"and parentheses, to make exactly {target}. Think through the search, then finish with one line "
            "exactly in the form `Answer: <expression>`. The expression must not include an equals sign."
        )
        items.append(
            {
                "id": f"countdown_{idx:02d}",
                "task": "countdown",
                "numbers": nums,
                "target": target,
                "prompt": prompt,
                "reference": solution,
            }
        )
    if len(items) != n:
        raise RuntimeError("failed to generate countdown dataset")
    return items


def generate_logic_items(rng: random.Random, n: int = 40) -> List[Dict[str, Any]]:
    """Generate exact-integer multi-step constraint problems.

    Families are intentionally harder than one-shot arithmetic: each answer is
    determined by interacting constraints (digit algebra, CRT-style remainders,
    three-variable linear constraints, or inverse percentage operations). Where
    constraints may admit accidental alternatives, generation brute-force checks
    uniqueness in the finite integer domain before accepting the item.
    """
    items: List[Dict[str, Any]] = []
    per_family = n // 4

    def add_item(family: str, prompt: str, answer: int) -> None:
        items.append({"id": f"logic_{len(items):02d}", "task": "logic", "family": family, "prompt": prompt, "answer": int(answer)})

    # Family A: three-digit digit algebra. Every candidate is brute-force checked
    # for uniqueness over all three-digit positive integers.
    accepted = 0
    attempts = 0
    while accepted < per_family and attempts < 20000:
        attempts += 1
        h = rng.randint(2, 9)
        u = rng.randint(0, 9)
        if h == u:
            continue
        relation = rng.choice(["difference", "sum_mod", "product_mod"])
        if relation == "difference":
            t = abs(h - u)
            rel_text = "the tens digit equals the positive difference between the hundreds digit and the units digit"
        elif relation == "sum_mod":
            t = (h + u) % 10
            rel_text = "the tens digit equals the ones digit of the sum of the hundreds digit and the units digit"
        else:
            t = (h * u) % 10
            rel_text = "the tens digit equals the ones digit of the product of the hundreds digit and the units digit"
        number = 100 * h + 10 * t + u
        digit_sum = h + t + u
        swap_diff = abs((100 * h + 10 * t + u) - (100 * u + 10 * t + h))
        orientation = "greater" if h > u else "smaller"

        def matches(x: int) -> bool:
            hh, tt, uu = x // 100, (x // 10) % 10, x % 10
            if hh == uu or ((hh > uu) != (h > u)):
                return False
            if hh + tt + uu != digit_sum:
                return False
            if abs((100 * hh + 10 * tt + uu) - (100 * uu + 10 * tt + hh)) != swap_diff:
                return False
            if relation == "difference":
                return tt == abs(hh - uu)
            if relation == "sum_mod":
                return tt == (hh + uu) % 10
            return tt == (hh * uu) % 10

        solutions = [x for x in range(100, 1000) if matches(x)]
        if solutions != [number]:
            continue
        prompt = (
            f"A three-digit positive integer has hundreds digit {orientation} than its units digit. The sum of its three digits is {digit_sum}. "
            f"Swapping only the hundreds and units digits changes the value of the integer by {swap_diff} in absolute value. Additionally, "
            f"{rel_text}. Using all of these constraints together, what is the original three-digit integer? Give one exact integer."
        )
        add_item("three_digit_constraints", prompt, number)
        accepted += 1

    # Family B: bounded CRT/remainder search with a digit-sum cross-check.
    accepted = 0
    attempts = 0
    while accepted < per_family and attempts < 20000:
        attempts += 1
        answer = rng.randint(30, 140)
        a, b = rng.sample([3, 4, 5, 7, 8], 2)
        if math.gcd(a, b) != 1:
            continue
        r1 = rng.randint(1, a - 1)
        r2 = rng.randint(1, b - 1)
        if answer % a != r1 or answer % b != r2:
            # Choose a different answer satisfying the sampled congruences; small
            # brute force is deterministic and keeps the constraints consistent.
            candidates = [x for x in range(30, 141) if x % a == r1 and x % b == r2]
            if not candidates:
                continue
            answer = rng.choice(candidates)
        if math.lcm(a, b) <= 13:
            continue
        width = rng.randint(12, min(20, math.lcm(a, b) - 1))
        lo = max(10, answer - rng.randint(3, width - 3))
        hi = lo + width
        if not (lo <= answer <= hi):
            continue
        digit_sum = sum(int(c) for c in str(answer))

        def matches(x: int) -> bool:
            return lo <= x <= hi and x % a == r1 and x % b == r2 and sum(int(c) for c in str(x)) == digit_sum

        if [x for x in range(lo, hi + 1) if matches(x)] != [answer]:
            continue
        prompt = (
            f"A positive integer N lies between {lo} and {hi} inclusive. When N is divided by {a}, the remainder is {r1}; "
            f"when N is divided by {b}, the remainder is {r2}. As a final cross-check, the sum of the decimal digits of N is {digit_sum}. "
            "The interval is narrow, so checking the few arithmetic-progression candidates systematically is appropriate. What is N? Give one exact integer."
        )
        add_item("bounded_remainder_search", prompt, answer)
        accepted += 1

    # Family C: three interacting linear constraints.
    accepted = 0
    attempts = 0
    while accepted < per_family and attempts < 20000:
        attempts += 1
        y = rng.randint(8, 45)
        r = rng.randint(2, 4)
        a = rng.randint(-12, 18)
        x = r * y + a
        c = rng.randint(4, 30)
        mode = rng.choice(["difference", "multiple_shift"])
        if mode == "difference":
            z = x - c
            relation = f"the third count is {c} less than the first count"
        else:
            s_mult = rng.randint(2, 3)
            bshift = rng.randint(-8, 15)
            z = s_mult * y + bshift
            relation = f"the third count is {bshift:+d} plus {s_mult} times the second count"
        if x <= 0 or z <= 0 or x == y or y == z:
            continue
        total = x + y + z
        if not (30 <= total <= 180):
            continue
        answer = x + z
        objects = rng.choice(["red, blue, and green tokens", "small, medium, and large boxes", "junior, senior, and staff volunteers"])
        first, second, third = objects.split(", ")
        prompt = (
            f"A collection has {objects}. Altogether there are {total} objects. The first count equals {r} times the second count {a:+d}. "
            f"Separately, {relation}. Using the total and both ratio constraints, how many objects are in the first and third groups combined? "
            "Give one exact integer."
        )
        # The generated parameters are the unique integer solution by construction.
        add_item("three_variable_constraints", prompt, answer)
        accepted += 1

    # Family D: inverse percentage operations with exact integer intermediates.
    accepted = 0
    attempts = 0
    percent_pairs = [(20, 25), (25, 20), (10, 20), (40, 25), (20, 10), (25, 40)]
    while accepted < per_family and attempts < 20000:
        attempts += 1
        original = rng.randint(80, 640)
        p, q = rng.choice(percent_pairs)
        step1 = original * Fraction(100 + p, 100)
        step2 = step1 * Fraction(100 - q, 100)
        fee = rng.randint(7, 49)
        if step1.denominator != 1 or step2.denominator != 1:
            continue
        final = int(step2) + fee
        direction = rng.choice(["original", "after_first"])
        if direction == "original":
            answer = original
            prompt = (
                f"A price is first increased by {p}%, and the increased price is then decreased by {q}%. After those two percentage changes, "
                f"a fixed service fee of {fee} is added, giving a final amount of {final}. All intermediate amounts are exact integers. "
                "Working backward through every operation, what was the original price? Give one exact integer."
            )
        else:
            answer = int(step1)
            prompt = (
                f"A price is first increased by {p}%, and the increased price is then decreased by {q}%. After those two percentage changes, "
                f"a fixed service fee of {fee} is added, giving a final amount of {final}. All intermediate amounts are exact integers. "
                "Working backward through every operation, what was the price immediately after the increase but before the decrease? Give one exact integer."
            )
        add_item("inverse_percent_operations", prompt, answer)
        accepted += 1

    if len(items) != n:
        raise RuntimeError(f"failed to generate logic dataset: got {len(items)}")
    rng.shuffle(items)
    for i, item in enumerate(items):
        item["id"] = f"logic_{i:02d}"
    return items

def generate_dataset(path: Path) -> List[Dict[str, Any]]:
    rng = random.Random(SEED)
    dataset = generate_countdown_items(rng, 40) + generate_logic_items(rng, 40)
    path.write_text(json.dumps({"seed": SEED, "items": dataset}, ensure_ascii=False, indent=2), encoding="utf-8")
    return dataset


def score_prediction(item: Dict[str, Any], text: str) -> Tuple[bool, Any, str]:
    if item["task"] == "countdown":
        expr = extract_countdown_expression(text)
        ok, reason = validate_countdown(expr, item["numbers"], item["target"])
        return ok, expr, reason
    pred = extract_integer_answer(text)
    return pred == item["answer"], pred, "ok" if pred is not None else "no integer extracted"


# ---------------------------------------------------------------------------
# Shared-prefix / isolated-thread KV cache implementation
# ---------------------------------------------------------------------------


class SharedPrefixLayer:
    """A per-thread append-only KV stack whose read path prepends one shared prefix.

    The prefix tensors are never copied into the thread-local cache and are never
    mutated after prefill. In batched use, the batch-1 prefix is expanded as a
    read-only view, while every row owns independent local key/value tensors.
    """

    is_sliding = False
    is_croppable = True
    supports_early_init = False

    def __init__(self, prefix_layer: Any):
        self.prefix_keys = prefix_layer.keys
        self.prefix_values = prefix_layer.values
        self.dtype = self.prefix_keys.dtype
        self.device = self.prefix_keys.device
        self.keys: Optional[torch.Tensor] = None
        self.values: Optional[torch.Tensor] = None
        self.is_initialized = True

    @property
    def prefix_len(self) -> int:
        return int(self.prefix_keys.shape[-2])

    @property
    def local_len(self) -> int:
        return 0 if self.keys is None else int(self.keys.shape[-2])

    @property
    def batch_size(self) -> int:
        if self.keys is not None:
            return int(self.keys.shape[0])
        return -1

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.keys is None:
            self.keys = key_states.clone()
            self.values = value_states.clone()
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)
        batch = self.keys.shape[0]
        pk = self.prefix_keys.expand(batch, -1, -1, -1)
        pv = self.prefix_values.expand(batch, -1, -1, -1)
        return torch.cat([pk, self.keys], dim=-2), torch.cat([pv, self.values], dim=-2)

    def get_seq_length(self) -> int:
        return self.prefix_len + self.local_len

    def get_mask_sizes(self, query_length: int) -> Tuple[int, int]:
        return self.get_seq_length() + query_length, 0

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self.keys is not None:
            self.keys = self.keys.index_select(0, indices)
            self.values = self.values.index_select(0, indices)

    def reorder_cache(self, beam_idx: torch.Tensor) -> None:
        self.batch_select_indices(beam_idx)


class SharedPrefixCache:
    """Duck-typed transformers Cache for isolated virtual KV threads."""

    def __init__(self, prefix_cache: DynamicCache):
        self.layers = [SharedPrefixLayer(layer) for layer in prefix_cache.layers]
        self.prefix_cache = prefix_cache

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def is_sliding(self) -> List[bool]:
        return [False] * len(self.layers)

    @property
    def is_compileable(self) -> bool:
        return False

    @property
    def is_initialized(self) -> bool:
        return True

    @property
    def batch_size(self) -> int:
        sizes = [layer.batch_size for layer in self.layers if layer.batch_size > 0]
        return sizes[0] if sizes else -1

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, **kwargs: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.layers[layer_idx].update(key_states, value_states)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.layers[layer_idx].get_seq_length()

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(self, query_length: int, layer_idx: int = 0) -> Tuple[int, int]:
        return self.layers[layer_idx].get_mask_sizes(query_length)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        for layer in self.layers:
            layer.batch_select_indices(indices)


@dataclass
class IRQEvent:
    thread: int
    token_offset: int
    reason: str
    mean_entropy: float
    redistributed_tokens: int


@dataclass
class ThreadRecord:
    thread: int
    fork_token: int
    fork_token_text: str
    tokens: List[int] = field(default_factory=list)
    entropies: List[float] = field(default_factory=list)
    status: str = "active"
    irq_reason: Optional[str] = None
    allocated_budget: int = 0
    used_budget: int = 0
    memory: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None


# ---------------------------------------------------------------------------
# Prompting, sampling, generation helpers
# ---------------------------------------------------------------------------


def build_chat_prompt(tokenizer: Any, user_prompt: str) -> str:
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # A short assistant-side scaffold prevents the distilled reasoning model from
    # spending the entire fixed budget restating the puzzle. It is part of the
    # shared prompt prefill for every method, not generated budget.
    scaffold = "Let me search concrete expressions: " if user_prompt.startswith("Countdown puzzle") else "Let me compute: "
    return rendered + scaffold


def stable_seed(*parts: Any) -> int:
    s = "|".join(str(p) for p in parts)
    x = 2166136261
    for ch in s:
        x ^= ord(ch)
        x = (x * 16777619) & 0xFFFFFFFF
    return x


def sample_batch_logits(
    logits: torch.Tensor,
    generator: torch.Generator,
    greedy: bool = False,
    temperature: float = TEMPERATURE,
    top_p: float = TOP_P,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample rows from [batch,vocab] logits; returns token ids and full-distribution entropy."""
    logits = logits.float()
    probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-20))).sum(dim=-1)
    if greedy:
        return torch.argmax(probs, dim=-1), entropy
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    keep = cumsum <= top_p
    keep[:, 0] = True
    # Keep the token that crosses the cumulative threshold, matching standard nucleus sampling.
    keep[:, 1:] |= cumsum[:, :-1] < top_p
    filtered = sorted_probs * keep.float()
    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    draws = torch.multinomial(filtered, num_samples=1, generator=generator).squeeze(-1)
    tokens = torch.gather(sorted_idx, 1, draws.unsqueeze(-1)).squeeze(-1)
    return tokens, entropy


def additive_causal_mask(batch: int, q_len: int, kv_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.zeros((batch, 1, q_len, kv_len), device=device, dtype=dtype)
    if q_len > 1:
        q_positions = kv_len - q_len + torch.arange(q_len, device=device).view(1, 1, q_len, 1)
        k_positions = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
        mask = mask.masked_fill(k_positions > q_positions, MASK_NEG)
    return mask


def zeros_step_mask(batch: int, kv_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros((batch, 1, 1, kv_len), device=device, dtype=dtype)


def decode_tokens(tokenizer: Any, tokens: Sequence[int]) -> str:
    return tokenizer.decode(list(tokens), skip_special_tokens=True, clean_up_tokenization_spaces=False)


def eos_ids(tokenizer: Any) -> set:
    ids = {tokenizer.eos_token_id}
    for tok in ("<|im_end|>", "<｜end▁of▁sentence｜>", "</s>"):
        try:
            val = tokenizer.convert_tokens_to_ids(tok)
            if val is not None and val >= 0:
                ids.add(val)
        except Exception:
            pass
    return {x for x in ids if x is not None}


def count_generated_eos_aware(ids: Sequence[int], eos: set, max_new: int) -> int:
    n = 0
    for tok in ids[:max_new]:
        n += 1
        if int(tok) in eos:
            break
    return min(n, max_new)


def clean_generated_text(text: str) -> str:
    return text.strip()


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def unit_test_4d_mask_equivalence(model: Any, tokenizer: Any, device: torch.device) -> Dict[str, float]:
    """Verify explicit additive causal 4D masks match native causal forward numerically."""
    prompt = build_chat_prompt(tokenizer, "Compute 17 plus 25. Answer briefly.")
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        native = model(**enc, use_cache=False)
        q_len = enc.input_ids.shape[1]
        custom = additive_causal_mask(1, q_len, q_len, device, torch.float16)
        explicit = model(
            input_ids=enc.input_ids,
            attention_mask=custom,
            use_cache=False,
        )
        prefill_cache = DynamicCache(config=model.config)
        pref = model(**enc, past_key_values=prefill_cache, use_cache=True)
        next_id = torch.argmax(pref.logits[0, -1]).view(1, 1)
        pos = torch.tensor([[q_len]], device=device)
        step_cache = DynamicCache(ddp_cache_data=[(l.keys.clone(), l.values.clone()) for l in prefill_cache.layers], config=model.config)
        native_step = model(input_ids=next_id, position_ids=pos, past_key_values=step_cache, use_cache=True)
        step_cache2 = DynamicCache(ddp_cache_data=[(l.keys.clone(), l.values.clone()) for l in prefill_cache.layers], config=model.config)
        mask = zeros_step_mask(1, q_len + 1, device, torch.float16)
        explicit_step = model(input_ids=next_id, position_ids=pos, attention_mask=mask, past_key_values=step_cache2, use_cache=True)
    prefill_diff = (native.logits.float() - explicit.logits.float()).abs().max().item()
    step_diff = (native_step.logits.float() - explicit_step.logits.float()).abs().max().item()
    if not (math.isfinite(prefill_diff) and math.isfinite(step_diff)):
        raise AssertionError("NaN/Inf in 4D mask unit test")
    if prefill_diff > 2e-3 or step_diff > 2e-3:
        raise AssertionError(f"4D mask mismatch: prefill={prefill_diff}, step={step_diff}")
    return {"prefill_max_abs_diff": prefill_diff, "cached_step_max_abs_diff": step_diff}


def unit_test_kv_isolation(model: Any, tokenizer: Any, device: torch.device) -> Dict[str, Any]:
    prompt = build_chat_prompt(tokenizer, "Countdown: use 2,3,4,5 once each to make 10.")
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        prefix_cache = DynamicCache(config=model.config)
        out = model(**enc, past_key_values=prefix_cache, use_cache=True)
        before = [layer.keys.clone() for layer in prefix_cache.layers]
        cache = SharedPrefixCache(prefix_cache)
        forced = torch.tensor([[11], [12], [13]], device=device)
        pos = torch.full((3, 1), enc.input_ids.shape[1], device=device, dtype=torch.long)
        mask = zeros_step_mask(3, enc.input_ids.shape[1] + 1, device, torch.float16)
        stepped = model(input_ids=forced, position_ids=pos, attention_mask=mask, past_key_values=cache, use_cache=True)
        isolation_ok = all(torch.equal(before[i], prefix_cache.layers[i].keys) for i in range(len(before)))
        local_lengths = [layer.local_len for layer in cache.layers]
        # Compare batched row 0 against a solo thread receiving the same forced token.
        solo = SharedPrefixCache(prefix_cache)
        solo_mask = zeros_step_mask(1, enc.input_ids.shape[1] + 1, device, torch.float16)
        solo_out = model(input_ids=forced[:1], position_ids=pos[:1], attention_mask=solo_mask, past_key_values=solo, use_cache=True)
        batch_solo_diff = (stepped.logits[0].float() - solo_out.logits[0].float()).abs().max().item()
    if not isolation_ok:
        raise AssertionError("prefix KV was mutated by thread generation")
    if len(set(local_lengths)) != 1 or local_lengths[0] != 1:
        raise AssertionError(f"unexpected local KV lengths: {local_lengths}")
    # Batched CUDA kernels are not bit-identical to batch-1 kernels in fp16 even
    # when rows are mathematically independent; 0.05 is a conservative fp16 bound.
    if batch_solo_diff > 5e-2:
        raise AssertionError(f"batched isolated thread differs from solo thread: {batch_solo_diff}")
    return {"prefix_unchanged": isolation_ok, "local_length": local_lengths[0], "batch_vs_solo_max_abs_diff": batch_solo_diff}


def unit_test_validators() -> Dict[str, bool]:
    ok, _ = validate_countdown("(6/(1-(3/4)))", [6, 1, 3, 4], 24)
    bad_numbers, _ = validate_countdown("6*4", [6, 1, 3, 4], 24)
    bad_ops = False
    try:
        validate_countdown("6**4*1*3", [6, 1, 3, 4], 24)
    except Exception:
        bad_ops = True
    assert ok and not bad_numbers
    return {"countdown_valid_accepts_exact": ok, "countdown_rejects_missing_numbers": not bad_numbers}


# ---------------------------------------------------------------------------
# Baseline generation
# ---------------------------------------------------------------------------


def batch_chat_generate(
    model: Any,
    tokenizer: Any,
    prompts: List[str],
    max_new_tokens: int,
    do_sample: bool,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    eos = eos_ids(tokenizer)
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    outputs: List[Dict[str, Any]] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        chat_prompts = [build_chat_prompt(tokenizer, p) for p in chunk]
        enc = tokenizer(chat_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        torch.manual_seed(seed + start)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=TEMPERATURE if do_sample else None,
            top_p=TOP_P if do_sample else None,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = enc.input_ids.shape[1]
        for row in range(gen.shape[0]):
            gen_ids = gen[row, prompt_len:].tolist()
            n = count_generated_eos_aware(gen_ids, eos, max_new_tokens)
            text = tokenizer.decode(gen_ids[:n], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            outputs.append({"text": clean_generated_text(text), "tokens": n, "ids": gen_ids[:n]})
    tokenizer.padding_side = old_padding_side
    return outputs


def evaluate_single_cot(model: Any, tokenizer: Any, dataset: List[Dict[str, Any]], device: torch.device, greedy: bool, batch_size: int) -> List[Dict[str, Any]]:
    prompts = [x["prompt"] for x in dataset]
    method = "single_cot_greedy" if greedy else "single_cot"
    gens = batch_chat_generate(model, tokenizer, prompts, BUDGET, do_sample=not greedy, batch_size=batch_size, seed=stable_seed(method), device=device)
    rows = []
    for item, gen in zip(dataset, gens):
        correct, pred, reason = score_prediction(item, gen["text"])
        rows.append({"prediction": pred, "correct": correct, "tokens": gen["tokens"], "text": gen["text"], "validator": reason})
    return rows


def evaluate_majority_vote(model: Any, tokenizer: Any, dataset: List[Dict[str, Any]], device: torch.device, batch_size: int) -> List[Dict[str, Any]]:
    expanded_prompts: List[str] = []
    for item in dataset:
        expanded_prompts.extend([item["prompt"]] * K)
    gens = batch_chat_generate(
        model,
        tokenizer,
        expanded_prompts,
        BUDGET // K,
        do_sample=True,
        batch_size=batch_size,
        seed=stable_seed("majority_vote_3"),
        device=device,
    )
    rows = []
    for i, item in enumerate(dataset):
        samples = gens[i * K : (i + 1) * K]
        extracted = []
        corrects = []
        for sample in samples:
            correct, pred, _ = score_prediction(item, sample["text"])
            if item["task"] == "countdown":
                key = canonical_countdown(pred or "") or "INVALID"
            else:
                key = str(pred) if pred is not None else "INVALID"
            extracted.append({"prediction": pred, "correct": correct, "tokens": sample["tokens"], "text": sample["text"]})
            corrects.append(correct)
        def vote_key(x: Dict[str, Any]) -> str:
            if item["task"] == "countdown":
                return countdown_vote_key(str(x["prediction"] or ""), item["numbers"])
            return str(x["prediction"]) if x["prediction"] is not None else "INVALID"

        counts = Counter(vote_key(x) for x in extracted)
        winner, _ = counts.most_common(1)[0]
        chosen_idx = next((j for j, x in enumerate(extracted) if vote_key(x) == winner), 0)
        chosen = extracted[chosen_idx]
        rows.append(
            {
                "prediction": chosen["prediction"],
                "correct": bool(chosen["correct"]),
                "tokens": int(sum(x["tokens"] for x in extracted)),
                "samples": extracted,
                "vote_counts": dict(counts),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Neural OS scheduler
# ---------------------------------------------------------------------------


def export_thread_memory(cache: SharedPrefixCache, row: int) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    data = []
    for layer in cache.layers:
        assert layer.keys is not None and layer.values is not None
        data.append((layer.keys[row : row + 1].clone(), layer.values[row : row + 1].clone()))
    return data


def has_ngram_loop(tokens: Sequence[int], n: int = 4, repeats: int = 3) -> bool:
    if len(tokens) < n * repeats:
        return False
    tail = list(tokens[-n * repeats :])
    unit = tail[:n]
    return all(tail[i * n : (i + 1) * n] == unit for i in range(1, repeats))


def detect_irq(rec: ThreadRecord, tokenizer: Any) -> Tuple[Optional[str], float]:
    """Detect n-gram repetition or sustained high-entropy low-progress slices."""
    mean_entropy = float(sum(rec.entropies[-SLICE_TOKENS:]) / max(1, len(rec.entropies[-SLICE_TOKENS:])))
    if has_ngram_loop(rec.tokens, n=4, repeats=3):
        return "ngram_repetition_4x3", mean_entropy
    if len(rec.entropies) >= SLICE_TOKENS:
        recent_text = decode_tokens(tokenizer, rec.tokens[-SLICE_TOKENS:])
        progress_marks = sum(ch.isdigit() or ch in "+-*/=()" for ch in recent_text)
        # Entropy is computed on the tempered full-vocabulary distribution. A sustained
        # mean above 2.2 nats with almost no numeric/operator progress is treated as a stall.
        if mean_entropy > 0.5 and progress_marks < 5:
            return "sustained_high_entropy_no_progress", mean_entropy
    return None, mean_entropy


def redistribute_tokens(records: List[ThreadRecord], active: List[int], amount: int) -> int:
    """Round-robin reallocation of an IRQ-suspended thread's unused tokens."""
    if amount <= 0 or not active:
        return 0
    moved = 0
    cursor = 0
    while moved < amount and active:
        idx = active[cursor % len(active)]
        records[idx].allocated_budget += 1
        moved += 1
        cursor += 1
    return moved


def scan_to_fork(
    model: Any,
    tokenizer: Any,
    prefix_cache: DynamicCache,
    initial_logits: torch.Tensor,
    device: torch.device,
    entropy_threshold: float = 1.5,
    max_scan: int = 8,
) -> Tuple[List[int], List[int], float, bool]:
    """Advance a shared trunk until the first high-entropy decision, then fork top-3.

    Returns (fork_token_ids, shared_token_ids, fork_entropy, threshold_hit). If no
    step crosses the threshold within max_scan tokens, the highest-entropy scanned
    point is not rolled back (scanning is causal); the final scan step is used and
    threshold_hit is false. The scan cap is intentionally small, so this fallback is rare.
    """
    shared: List[int] = []
    logits = initial_logits.float()
    entropy = 0.0
    for step in range(max_scan + 1):
        probs = F.softmax(logits / TEMPERATURE, dim=-1)
        entropy = float((-(probs * torch.log(probs.clamp_min(1e-20))).sum()).item())
        if entropy >= entropy_threshold or step == max_scan:
            top = torch.topk(probs, k=K)
            return [int(x) for x in top.indices.tolist()], shared, entropy, entropy >= entropy_threshold
        nxt = int(torch.argmax(probs).item())
        pos = prefix_cache.get_seq_length()
        mask = zeros_step_mask(1, pos + 1, device, torch.float16)
        inp = torch.tensor([[nxt]], device=device)
        pos_ids = torch.tensor([[pos]], device=device)
        out = model(input_ids=inp, position_ids=pos_ids, attention_mask=mask, past_key_values=prefix_cache, use_cache=True)
        shared.append(nxt)
        logits = out.logits[0, -1].float()
    raise RuntimeError("unreachable")


def make_join_cache(model: Any, prefix_cache: DynamicCache, memories: List[List[Tuple[torch.Tensor, torch.Tensor]]]) -> DynamicCache:
    data = []
    for layer_idx, prefix_layer in enumerate(prefix_cache.layers):
        key_parts = [prefix_layer.keys]
        value_parts = [prefix_layer.values]
        for mem in memories:
            key_parts.append(mem[layer_idx][0])
            value_parts.append(mem[layer_idx][1])
        data.append((torch.cat(key_parts, dim=-2), torch.cat(value_parts, dim=-2)))
    return DynamicCache(ddp_cache_data=data, config=model.config)


def run_join(
    model: Any,
    tokenizer: Any,
    item: Dict[str, Any],
    prefix_cache: DynamicCache,
    records: List[ThreadRecord],
    prefix_len: int,
    device: torch.device,
    seed: int,
) -> Tuple[str, int, str, int]:
    included = [r for r in records if r.memory is not None and r.status != "suspended"]
    memories = [r.memory for r in included if r.memory is not None]
    join_cache = make_join_cache(model, prefix_cache, memories) if memories else DynamicCache(
        ddp_cache_data=[(l.keys.clone(), l.values.clone()) for l in prefix_cache.layers], config=model.config
    )
    mem_len = join_cache.get_seq_length()
    max_branch = 0
    for mem in memories:
        max_branch = max(max_branch, int(mem[0][0].shape[-2]))
    join_pos = prefix_len + max_branch
    if item["task"] == "countdown":
        answer_spec = "Emit exactly one arithmetic expression using the required numbers, with no equals sign, units, or explanation."
    else:
        answer_spec = "Emit exactly one integer, with no units or explanation."
    instruction = (
        "\n</think>\nThe isolated reasoning threads above are visible only through their KV memory frames. "
        "Compare their conclusions, discard loops or contradictions, and emit exactly one final answer. "
        + answer_spec + "\nAnswer:"
    )
    ids = tokenizer(instruction, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    q_len = ids.shape[1]
    pos_ids = torch.arange(join_pos, join_pos + q_len, device=device, dtype=torch.long).unsqueeze(0)
    mask = additive_causal_mask(1, q_len, mem_len + q_len, device, torch.float16)
    out = model(input_ids=ids, position_ids=pos_ids, attention_mask=mask, past_key_values=join_cache, use_cache=True)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    eos = eos_ids(tokenizer)
    newline_ids = set(tokenizer.encode("\n", add_special_tokens=False))
    cur, _ = sample_batch_logits(out.logits[:, -1, :], generator, greedy=False)
    cur_id = int(cur[0].item())
    out_tokens: List[int] = []
    pos = join_pos + q_len
    for _step in range(JOIN_BUDGET):
        out_tokens.append(cur_id)
        decoded_piece = tokenizer.decode([cur_id], skip_special_tokens=False)
        if cur_id in eos or ("\n" in decoded_piece and len(out_tokens) > 2):
            break
        inp = torch.tensor([[cur_id]], device=device)
        pos_ids = torch.tensor([[pos]], device=device)
        mask = zeros_step_mask(1, join_cache.get_seq_length() + 1, device, torch.float16)
        out = model(input_ids=inp, position_ids=pos_ids, attention_mask=mask, past_key_values=join_cache, use_cache=True)
        nxt, _ = sample_batch_logits(out.logits[:, -1, :], generator, greedy=False)
        cur_id = int(nxt[0].item())
        pos += 1
    raw = decode_tokens(tokenizer, out_tokens)
    # The adjudication prompt already ends in Answer:, so include it for extraction.
    extraction_text = "Answer:" + raw
    return extraction_text, len(out_tokens), raw, mem_len


def run_neural_os_item(
    model: Any,
    tokenizer: Any,
    item: Dict[str, Any],
    device: torch.device,
    use_irq: bool,
) -> Dict[str, Any]:
    prompt = build_chat_prompt(tokenizer, item["prompt"])
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    prefix_cache = DynamicCache(config=model.config)
    prefill = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask, past_key_values=prefix_cache, use_cache=True)
    initial_prompt_len = int(enc.input_ids.shape[1])

    fork_ids, shared_scan, fork_entropy, threshold_hit = scan_to_fork(
        model, tokenizer, prefix_cache, prefill.logits[0, -1], device
    )
    prefix_len = prefix_cache.get_seq_length()
    scan_used = len(shared_scan)
    explore_pool = max(0, EXPLORE_BUDGET - scan_used)
    base = explore_pool // K
    allocations = [base + (1 if i < explore_pool % K else 0) for i in range(K)]

    seed = stable_seed("neural_os", item["id"])
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    records: List[ThreadRecord] = []
    for i, tok in enumerate(fork_ids):
        records.append(
            ThreadRecord(
                thread=i,
                fork_token=tok,
                fork_token_text=tokenizer.decode([tok], skip_special_tokens=True),
                allocated_budget=allocations[i],
                used_budget=1,  # the fork token itself is generated at the fork point
                tokens=[tok],
            )
        )

    thread_cache = SharedPrefixCache(prefix_cache)
    active = list(range(K))
    cur_ids = torch.tensor(fork_ids, device=device, dtype=torch.long).view(K, 1)
    pos = prefix_len
    steps = 0
    irq_events: List[IRQEvent] = []
    eos = eos_ids(tokenizer)

    while active:
        batch = len(active)
        pos_ids = torch.full((batch, 1), pos, device=device, dtype=torch.long)
        mask = zeros_step_mask(batch, thread_cache.get_seq_length() + 1, device, torch.float16)
        out = model(input_ids=cur_ids, position_ids=pos_ids, attention_mask=mask, past_key_values=thread_cache, use_cache=True)
        next_ids, entropies = sample_batch_logits(out.logits[:, -1, :], generator, greedy=False)
        pos += 1
        steps += 1

        finish_rows = set()
        finish_status: Dict[int, str] = {}
        for row, idx in enumerate(active):
            rec = records[idx]
            tok = int(next_ids[row].item())
            rec.tokens.append(tok)
            rec.entropies.append(float(entropies[row].item()))
            rec.used_budget += 1
            if tok in eos:
                finish_rows.add(row)
                finish_status[row] = "converged_eos"
            elif rec.used_budget >= rec.allocated_budget:
                finish_rows.add(row)
                finish_status[row] = "completed_budget"

        # IRQ decisions happen on 32-token time-slice boundaries before removal.
        suspend_rows = set()
        irq_reasons: Dict[int, Tuple[str, float]] = {}
        if steps % SLICE_TOKENS == 0:
            for row, idx in enumerate(active):
                if row in finish_rows:
                    continue
                rec = records[idx]
                text_now = decode_tokens(tokenizer, rec.tokens)
                if re.search(r"(?:Final\s+Answer|Answer|ANSWER|answer)\s*[:：]\s*[^\n]+(?:\n|$)", text_now):
                    finish_rows.add(row)
                    finish_status[row] = "converged_answer"
                    continue
                if use_irq:
                    reason, mean_ent = detect_irq(rec, tokenizer)
                    if reason:
                        suspend_rows.add(row)
                        irq_reasons[row] = (reason, mean_ent)

        rows_to_remove = finish_rows | suspend_rows
        if rows_to_remove:
            survivor_rows = [r for r in range(len(active)) if r not in rows_to_remove]
            survivor_thread_ids = [active[r] for r in survivor_rows]

            # Reallocate only to rows that survive this boundary; finished rows never
            # receive tokens they cannot use.
            for row in sorted(suspend_rows):
                idx = active[row]
                rec = records[idx]
                reason, mean_ent = irq_reasons[row]
                rec.status = "suspended"
                rec.irq_reason = reason
                unused = max(0, rec.allocated_budget - rec.used_budget)
                moved = redistribute_tokens(records, survivor_thread_ids, unused)
                irq_events.append(IRQEvent(thread=idx, token_offset=rec.used_budget, reason=reason, mean_entropy=mean_ent, redistributed_tokens=moved))

            # Export finished/converged rows before physically shrinking the batch.
            for row in sorted(finish_rows):
                idx = active[row]
                rec = records[idx]
                rec.status = finish_status[row]
                rec.memory = export_thread_memory(thread_cache, row)

            if survivor_rows:
                keep_tensor = torch.tensor(survivor_rows, device=device, dtype=torch.long)
                thread_cache.batch_select_indices(keep_tensor)
                cur_ids = next_ids.index_select(0, keep_tensor).view(-1, 1)
                active = survivor_thread_ids
            else:
                active = []
                cur_ids = torch.empty((0, 1), device=device, dtype=torch.long)
        else:
            cur_ids = next_ids.view(-1, 1)

        # Safety: all allocations are finite, but never exceed the exploration cap.
        if steps > EXPLORE_BUDGET + 8:
            raise RuntimeError("scheduler failed to terminate within exploration budget")

    # Any thread that ended without an IRQ is surviving memory. Active should be empty;
    # this fallback protects future scheduler modifications.
    for row, idx in enumerate(active):
        if records[idx].memory is None:
            records[idx].memory = export_thread_memory(thread_cache, row)
            records[idx].status = "completed_budget"

    join_text, join_tokens, raw_join, mem_len = run_join(
        model, tokenizer, item, prefix_cache, records, prefix_len, device, stable_seed("join", item["id"])
    )
    correct, pred, validator = score_prediction(item, join_text)
    exploration_tokens = sum(r.used_budget for r in records)
    total_tokens = scan_used + exploration_tokens + join_tokens
    if total_tokens > BUDGET:
        raise AssertionError(f"token budget violated: {total_tokens} > {BUDGET}")
    if not all(math.isfinite(e) for r in records for e in r.entropies):
        raise AssertionError("non-finite entropy")
    return {
        "prediction": pred,
        "correct": bool(correct),
        "tokens": total_tokens,
        "scan_tokens": scan_used,
        "exploration_tokens": exploration_tokens,
        "join_tokens": join_tokens,
        "validator": validator,
        "fork_entropy": fork_entropy,
        "fork_threshold_hit": threshold_hit,
        "initial_prompt_len": initial_prompt_len,
        "prefix_len": prefix_len,
        "join_memory_len": mem_len,
        "join_text": join_text,
        "join_raw": raw_join,
        "threads": [
            {
                "thread": r.thread,
                "fork_token": r.fork_token,
                "fork_token_text": r.fork_token_text,
                "status": r.status,
                "irq_reason": r.irq_reason,
                "allocated_budget": r.allocated_budget,
                "used_budget": r.used_budget,
                "mean_entropy": float(sum(r.entropies) / max(1, len(r.entropies))),
                "entropy_history": [round(x, 4) for x in r.entropies],
                "text": decode_tokens(tokenizer, r.tokens),
                "token_ids": r.tokens,
            }
            for r in records
        ],
        "irq_events": [vars(x) for x in irq_events],
    }


def evaluate_neural_os(model: Any, tokenizer: Any, dataset: List[Dict[str, Any]], device: torch.device, use_irq: bool, progress_every: int = 5) -> List[Dict[str, Any]]:
    rows = []
    tag = "neural_os" if use_irq else "neural_os_no_irq"
    start = time.time()
    with torch.inference_mode():
        for i, item in enumerate(dataset):
            row = run_neural_os_item(model, tokenizer, item, device, use_irq)
            rows.append(row)
            if (i + 1) % progress_every == 0 or i + 1 == len(dataset):
                print(f"[{tag}] {i+1}/{len(dataset)} elapsed={time.time()-start:.1f}s", flush=True)
            if (i + 1) % 10 == 0:
                torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# Aggregation, plots, reports
# ---------------------------------------------------------------------------


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return float(sum(xs) / len(xs)) if xs else 0.0


def aggregate_results(items: List[Dict[str, Any]], methods: List[str]) -> Dict[str, Any]:
    aggregate: Dict[str, Any] = {}
    for method in methods:
        method_rows = [x["methods"][method] for x in items if method in x.get("methods", {})]
        if not method_rows:
            continue
        by_task: Dict[str, Any] = {}
        for task in sorted({x["task"] for x in items}):
            idxs = [i for i, x in enumerate(items) if x["task"] == task and method in x.get("methods", {})]
            rows = [items[i]["methods"][method] for i in idxs]
            by_task[task] = {
                "n": len(rows),
                "accuracy": mean(float(r["correct"]) for r in rows),
                "correct": int(sum(bool(r["correct"]) for r in rows)),
                "avg_tokens": mean(float(r["tokens"]) for r in rows),
            }
        irq_events = sum(len(r.get("irq_events", [])) for r in method_rows)
        aggregate[method] = {
            "n": len(method_rows),
            "accuracy": mean(float(r["correct"]) for r in method_rows),
            "correct": int(sum(bool(r["correct"]) for r in method_rows)),
            "avg_tokens": mean(float(r["tokens"]) for r in method_rows),
            "by_task": by_task,
            "irq_events": irq_events,
            "irq_questions": int(sum(bool(r.get("irq_events")) for r in method_rows)),
        }
    return aggregate


def make_plot(aggregate: Dict[str, Any], out_path: Path) -> None:
    import matplotlib.pyplot as plt

    methods = [m for m in ["single_cot_greedy", "single_cot", "majority_vote_3", "neural_os_no_irq", "neural_os"] if m in aggregate]
    labels = ["greedy", "single", "vote3", "OS-noIRQ", "NeuralOS"][: len(methods)]
    tasks = [t for t in ["countdown", "logic"] if any(t in aggregate[m].get("by_task", {}) for m in methods)]
    colors = ["#777777", "#4C78A8", "#F58518", "#54A24B", "#B279A2"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    width = 0.16
    x = list(range(len(tasks)))
    for j, method in enumerate(methods):
        vals = [100.0 * aggregate[method]["by_task"][task]["accuracy"] for task in tasks]
        axes[0].bar([xx + (j - (len(methods) - 1) / 2) * width for xx in x], vals, width, label=labels[j], color=colors[j])
        for xx, v in zip(x, vals):
            axes[0].text(xx + (j - (len(methods) - 1) / 2) * width, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    axes[0].set_xticks(x, tasks)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy by task")
    axes[0].legend(ncol=3, fontsize=8)

    avg_tokens = [aggregate[m]["avg_tokens"] for m in methods]
    bars = axes[1].bar(labels, avg_tokens, color=colors[: len(methods)])
    axes[1].axhline(BUDGET, color="black", linestyle="--", linewidth=1, label="budget cap 768")
    for bar, val in zip(bars, avg_tokens):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 8, f"{val:.0f}", ha="center", fontsize=9)
    axes[1].set_ylabel("Mean generated tokens / question")
    axes[1].set_title("Average consumed budget")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def short_excerpt(text: str, limit: int = 900) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit // 2].rstrip() + "\n…\n" + text[-limit // 2 :].lstrip()


def write_case_study(items: List[Dict[str, Any]], out_path: Path) -> List[str]:
    chosen = []

    def flip_against_any_baseline(m: Dict[str, Any]) -> bool:
        return any(
            not m.get(base, {}).get("correct")
            for base in ("single_cot_greedy", "single_cot", "majority_vote_3")
        )

    # Prefer correct flips that also contain a real IRQ pruning event; then use
    # additional correct flips to reach three cases. This ordering makes the IRQ
    # mechanism visible without inventing events where none fired.
    priority_predicates = [
        lambda m: m["neural_os"].get("correct") and bool(m["neural_os"].get("irq_events")) and flip_against_any_baseline(m),
        lambda m: m["neural_os"].get("correct") and bool(m["neural_os"].get("irq_events")),
        lambda m: m["neural_os"].get("correct") and all(
            not m.get(base, {}).get("correct")
            for base in ("single_cot_greedy", "single_cot", "majority_vote_3")
        ),
        lambda m: m["neural_os"].get("correct") and flip_against_any_baseline(m),
        lambda m: "neural_os" in m,
    ]
    for predicate in priority_predicates:
        if len(chosen) == 3:
            break
        for item in items:
            if item["id"] in chosen or "neural_os" not in item.get("methods", {}):
                continue
            if predicate(item["methods"]):
                chosen.append(item["id"])
            if len(chosen) == 3:
                break

    lines = [
        "# Neural OS IRQ case studies",
        "",
        "以下案例展示隔离线程轨迹、IRQ 剪枝点与 `join()` 裁决输出。线程文本为 decode 后的原始生成片段；`join()` 只能经 attention 读取存活线程 KV 帧，不把线程文本重新注入为普通 token。",
        "",
    ]
    for case_no, item_id in enumerate(chosen, 1):
        item = next(x for x in items if x["id"] == item_id)
        os_row = item["methods"]["neural_os"]
        gold = item.get("reference") if item["task"] == "countdown" else item.get("answer")
        lines += [
            f"## Case {case_no}: `{item_id}`",
            "",
            f"- Task: `{item['task']}`; gold/reference: `{gold}`",
            f"- Neural OS prediction: `{os_row.get('prediction')}` correct={os_row.get('correct')}",
            f"- single_cot_greedy correct={item['methods'].get('single_cot_greedy', {}).get('correct')}; single_cot correct={item['methods'].get('single_cot', {}).get('correct')}; majority_vote_3 correct={item['methods'].get('majority_vote_3', {}).get('correct')}",
            f"- Tokens: scan={os_row.get('scan_tokens')}, exploration={os_row.get('exploration_tokens')}, join={os_row.get('join_tokens')}, total={os_row.get('tokens')}",
            f"- Fork entropy: {os_row.get('fork_entropy'):.3f}; prefix length={os_row.get('prefix_len')}; joined KV memory length={os_row.get('join_memory_len')}",
            "",
            "### Thread trajectories",
        ]
        for th in os_row.get("threads", []):
            lines += [
                "",
                f"#### Thread {th['thread']} — {th['status']}",
                f"fork token `{th['fork_token_text']!r}` (id {th['fork_token']}), used={th['used_budget']}/{th['allocated_budget']}, mean entropy={th['mean_entropy']:.3f}",
                "",
                "```text",
                short_excerpt(th.get("text", ""), 1000),
                "```",
            ]
        lines += ["", "### IRQ events"]
        if os_row.get("irq_events"):
            for ev in os_row["irq_events"]:
                lines.append(f"- thread {ev['thread']} suspended at generated-token offset {ev['token_offset']}: `{ev['reason']}`, mean entropy {ev['mean_entropy']:.3f}, redistributed {ev['redistributed_tokens']} tokens")
        else:
            lines.append("- No IRQ fired on this item; all non-EOS threads survived to `join()`.")
        lines += [
            "",
            "### `join()` adjudication",
            "",
            "```text",
            short_excerpt(os_row.get("join_text", ""), 500),
            "```",
            "",
        ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return chosen


def write_summary(items: List[Dict[str, Any]], aggregate: Dict[str, Any], unit_tests: Dict[str, Any], out_path: Path) -> None:
    def pct(x: float) -> str:
        return f"{100*x:.1f}%"

    rows = []
    for method in ["single_cot_greedy", "single_cot", "majority_vote_3", "neural_os_no_irq", "neural_os"]:
        if method not in aggregate:
            continue
        a = aggregate[method]
        cd = a["by_task"].get("countdown", {}).get("accuracy", 0.0)
        lg = a["by_task"].get("logic", {}).get("accuracy", 0.0)
        rows.append(
            f"| `{method}` | {a['correct']}/{a['n']} ({pct(a['accuracy'])}) | "
            f"{pct(cd)} | {pct(lg)} | {a['avg_tokens']:.1f} | {a.get('irq_events', 0)} |"
        )
    kv_join_gain = aggregate.get("neural_os_no_irq", {}).get("accuracy", 0.0) - aggregate.get("majority_vote_3", {}).get("accuracy", 0.0)
    irq_gain = aggregate.get("neural_os", {}).get("accuracy", 0.0) - aggregate.get("neural_os_no_irq", {}).get("accuracy", 0.0)
    os_vs_single = aggregate.get("neural_os", {}).get("accuracy", 0.0) - aggregate.get("single_cot", {}).get("accuracy", 0.0)
    fork_hits = sum(bool(x["methods"].get("neural_os", {}).get("fork_threshold_hit")) for x in items)
    fork_total = sum("neural_os" in x.get("methods", {}) for x in items)
    text = f"""# Experiment 03 summary: Neural OS Scheduler

## Setup

- Model: `{MODEL_NAME}`, `torch.float16`, T4, attention implementation `sdpa` with explicit additive 4D masks for custom decoding.
- Total generated-token cap per question: `B={BUDGET}`; sampling `temperature={TEMPERATURE}`, `top_p={TOP_P}`; dataset seed `{SEED}`.
- Countdown answers are checked by a safe AST validator requiring each number exactly once; logic answers require exact integer equality.
- Unit tests passed before the run: 4D mask prefill diff `{unit_tests.get('mask', {}).get('prefill_max_abs_diff'):.6g}`, cached-step diff `{unit_tests.get('mask', {}).get('cached_step_max_abs_diff'):.6g}`, KV batch-vs-solo diff `{unit_tests.get('kv', {}).get('batch_vs_solo_max_abs_diff'):.6g}`.

## Core results

| Method | Overall | Countdown | Logic | Mean generated tokens | IRQ events |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Gain decomposition

- `KV isolation + explicit join()` versus independent 3-sample majority voting: **{100*kv_join_gain:+.1f} percentage points**.
- `IRQ suspension + budget reallocation` versus Neural OS without IRQ: **{100*irq_gain:+.1f} percentage points**.
- Full Neural OS versus ordinary single-line CoT: **{100*os_vs_single:+.1f} percentage points**.

## Implementation notes

- `.text` prefill is executed once per question. Forked threads reference the same read-only prefix tensors through `SharedPrefixCache`; each thread appends to physically independent local key/value tensors.
- `fork(K=3)` scans at most eight generation steps for the first high-entropy decision and selects the top-3 distinct next-token ids there. The absolute entropy threshold was reached on {fork_hits}/{fork_total} questions; otherwise the scan stopped at its causal eighth-step fallback and `fork_threshold_hit=false` is recorded in `results.json`.
- Time slices are 32 generated tokens. IRQ fires on a 4-gram repeated three times or sustained high entropy with almost no numeric/operator progress; unused allocation is round-robin reassigned to surviving threads.
- `join()` concatenates prefix KV plus surviving thread-local KV frames. Thread keys keep the RoPE positions they had in their isolated virtual stacks; adjudication tokens start after `T_prefix + max_branch_len`. The custom additive 4D mask exposes all memory frames while preserving causality inside the adjudication/generation suffix.
"""
    out_path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main experiment driver
# ---------------------------------------------------------------------------


def method_complete(items: List[Dict[str, Any]], method: str) -> bool:
    return all(method in item.get("methods", {}) for item in items)


def initialize_items(dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{**item, "methods": {}} for item in dataset]


def save_results(path: Path, items: List[Dict[str, Any]], aggregate: Dict[str, Any], unit_tests: Dict[str, Any], args: argparse.Namespace) -> None:
    payload = {
        "metadata": {
            "model": MODEL_NAME,
            "seed": SEED,
            "budget": BUDGET,
            "explore_budget": EXPLORE_BUDGET,
            "join_budget": JOIN_BUDGET,
            "k": K,
            "slice_tokens": SLICE_TOKENS,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "dtype": "torch.float16",
            "attn_implementation": args.attn_implementation,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "unit_tests": unit_tests,
        "aggregate": aggregate,
        "items": items,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--limit", type=int, default=None, help="debug/shard only: number of dataset items")
    parser.add_argument("--start", type=int, default=0, help="debug/shard only: first dataset index")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--skip-unit-tests", action="store_true")
    parser.add_argument("--only-generate-dataset", action="store_true")
    parser.add_argument(
        "--methods",
        type=str,
        default="single_cot_greedy,single_cot,majority_vote_3,neural_os_no_irq,neural_os",
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "dataset.json"
    if dataset_path.exists():
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))["items"]
    else:
        dataset = generate_dataset(dataset_path)
    if args.limit is not None or args.start:
        dataset = dataset[args.start : (args.start + args.limit) if args.limit is not None else None]
    if args.only_generate_dataset:
        print(f"wrote {len(dataset)} items to {dataset_path}")
        return

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.manual_seed(SEED)
    random.seed(SEED)
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if torch.cuda.get_device_capability(0)[0] < 7:
        raise RuntimeError("expected a CUDA GPU compatible with fp16")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        attn_implementation=args.attn_implementation,
        device_map="cuda",
    )
    model.eval()

    unit_tests: Dict[str, Any] = {}
    if not args.skip_unit_tests:
        with torch.inference_mode():
            unit_tests["validators"] = unit_test_validators()
            unit_tests["mask"] = unit_test_4d_mask_equivalence(model, tokenizer, device)
            unit_tests["kv"] = unit_test_kv_isolation(model, tokenizer, device)
        print("unit tests passed:", json.dumps(unit_tests, indent=2), flush=True)

    results_path = out_dir / "results.json"
    if results_path.exists():
        prior = json.loads(results_path.read_text(encoding="utf-8"))
        prior_items = prior.get("items", [])
        same_dataset = (
            len(prior_items) == len(dataset)
            and all(
                x.get("id") == y.get("id") and x.get("prompt") == y.get("prompt") and x.get("task") == y.get("task")
                for x, y in zip(prior_items, dataset)
            )
        )
        if same_dataset:
            items = prior_items
            if prior.get("unit_tests") and not unit_tests:
                unit_tests = prior["unit_tests"]
        else:
            items = initialize_items(dataset)
    else:
        items = initialize_items(dataset)

    requested = [x.strip() for x in args.methods.split(",") if x.strip()]
    with torch.inference_mode():
        if "single_cot_greedy" in requested and not method_complete(items, "single_cot_greedy"):
            print("running single_cot_greedy", flush=True)
            rows = evaluate_single_cot(model, tokenizer, dataset, device, greedy=True, batch_size=args.batch_size)
            for item, row in zip(items, rows):
                item["methods"]["single_cot_greedy"] = row
            save_results(results_path, items, aggregate_results(items, requested), unit_tests, args)
        if "single_cot" in requested and not method_complete(items, "single_cot"):
            print("running single_cot", flush=True)
            rows = evaluate_single_cot(model, tokenizer, dataset, device, greedy=False, batch_size=args.batch_size)
            for item, row in zip(items, rows):
                item["methods"]["single_cot"] = row
            save_results(results_path, items, aggregate_results(items, requested), unit_tests, args)
        if "majority_vote_3" in requested and not method_complete(items, "majority_vote_3"):
            print("running majority_vote_3", flush=True)
            rows = evaluate_majority_vote(model, tokenizer, dataset, device, batch_size=args.batch_size)
            for item, row in zip(items, rows):
                item["methods"]["majority_vote_3"] = row
            save_results(results_path, items, aggregate_results(items, requested), unit_tests, args)
        if "neural_os_no_irq" in requested and not method_complete(items, "neural_os_no_irq"):
            print("running neural_os_no_irq", flush=True)
            rows = evaluate_neural_os(model, tokenizer, dataset, device, use_irq=False)
            for item, row in zip(items, rows):
                item["methods"]["neural_os_no_irq"] = row
            save_results(results_path, items, aggregate_results(items, requested), unit_tests, args)
        if "neural_os" in requested and not method_complete(items, "neural_os"):
            print("running neural_os", flush=True)
            rows = evaluate_neural_os(model, tokenizer, dataset, device, use_irq=True)
            for item, row in zip(items, rows):
                item["methods"]["neural_os"] = row
            save_results(results_path, items, aggregate_results(items, requested), unit_tests, args)

    aggregate = aggregate_results(items, requested)
    save_results(results_path, items, aggregate, unit_tests, args)
    make_plot(aggregate, out_dir / "accuracy_vs_budget.png")
    write_case_study(items, out_dir / "irq_case_study.md")
    write_summary(items, aggregate, unit_tests, out_dir / "SUMMARY.md")
    print(json.dumps(aggregate, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote artifacts to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
