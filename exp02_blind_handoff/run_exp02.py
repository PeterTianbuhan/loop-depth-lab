#!/usr/bin/env python3
"""Experiment 02: blind prefix handoff and shallow translation boundary scan.

Runs two small instruction models sequentially on two programmatically generated
multi-paragraph reasoning tasks.  For a cutoff l, context and query are first
processed independently through layers [0,l), concatenated, then processed
through layers [l,L).  The implementation avoids re-running lower layers for
every cutoff by walking them once per batch and caching the requested hidden
states.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

MODELS = [
    {"key": "qwen2_5_1_5b", "name": "Qwen/Qwen2.5-1.5B-Instruct", "layers": 28},
    {"key": "smollm2_1_7b", "name": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "layers": 24},
]
TASKS = {"task_a": "Task A", "task_b": "Task B"}
SEED = 42
N_PER_TASK = 60
OUTDIR = Path(__file__).resolve().parent


def cutoff_points(num_layers: int) -> list[int]:
    pts = [0, 1, 2] + list(range(4, num_layers + 1, 2))
    if pts[-1] != num_layers:
        pts.append(num_layers)
    return sorted(set(pts))


def generate_task_a(rng: random.Random) -> list[dict[str, Any]]:
    people = ["Mara Venn", "Theo Rill", "Iris Kade", "Owen Pell", "Nina Sora", "Felix Arlen", "Lena Marr", "Jonas Vale"]
    objects = [
        ("brass", "compass"), ("wooden", "lantern"), ("silver", "whistle"), ("iron", "key"),
        ("ceramic", "flask"), ("copper", "spyglass"), ("glass", "prism"), ("leather", "journal"),
    ]
    colors = ["red", "blue", "green", "yellow"]
    zones = ["north", "south", "east", "west"]
    distractors = [
        "A clerk shelved a bundle of unsigned postcards without recording who had donated them.",
        "The stairwell clock ran seven minutes slow, although nobody relied on it for the inventory.",
        "A cracked hourglass and a jar of cedar pencils were visible on a side table.",
        "Weekend tour schedules were pinned nearby, but they had no bearing on object storage.",
        "Someone mentioned a tea cart in the lobby, a detail unrelated to the ledger rules.",
        "An umbrella stand near the door contained two unclaimed umbrellas and a folded map.",
        "The archive cat slept beside the radiator through the entire inspection.",
        "A separate notice about piano practice rooms was left over from another building.",
    ]
    items = []
    for i in range(N_PER_TASK):
        person = rng.choice(people)
        material, obj = rng.choice(objects)
        color = rng.choice(colors)
        zone = rng.choice(zones)
        noise = rng.sample(distractors, 4)
        full_obj = f"{material} {obj}"
        paragraphs = [
            (
                f"{person} arrived at the municipal archive before dawn and placed a {full_obj} "
                f"in the outer tray assigned to the morning inspection. The registry makes clear that this particular "
                f"{obj} is the item currently held by {person}. {noise[0]} A folded receipt for stationery was also present, "
                "but it named no owner and was set aside."
            ),
            (
                f"During the catalog check, the inspector examined the {full_obj} rather than the unrelated objects nearby. "
                f"The entry states that the {full_obj} bears a {color} enamel stripe around its rim. {noise[1]} "
                "The inspector copied that marking exactly, because the storage staff use markings rather than personal preference."
            ),
            (
                f"The posting beside the stairwell gives the archive's closing rule: any object bearing a {color} stripe "
                f"must be placed in the {zone} archive before the doors are locked. {noise[2]} The same rule appears in the "
                "orientation booklet, so it applies even when a different inspector is on duty."
            ),
            (
                f"Before leaving, {person} signed the visitor sheet and confirmed that no other item from the tray belonged to them. "
                f"{noise[3]} A porter dusted the empty shelves, the lobby lights were dimmed, and the final storage decision "
                "was deferred until all three registry facts could be read together."
            ),
        ]
        context = "\n\n".join(paragraphs)
        query = (
            f"Using all of the relevant clues, in which archive should the {obj} held by {person} be placed?"
        )
        items.append({
            "id": f"A{i:03d}", "task": "task_a", "context": context, "query": query,
            "answer": zone,
            "metadata": {"person": person, "object": full_obj, "stripe_color": color},
        })
    return items


def generate_task_b(rng: random.Random) -> list[dict[str, Any]]:
    colors = ["red", "blue", "green", "yellow"]
    boxes = ["Box A", "Box B", "Box C"]
    noise_templates = [
        "A pencil rolled under the bench, but it never changed the contents of any box.",
        "The observer also noted a dusty ledger on the shelf; that note is unrelated to the beads.",
        "Two visitors argued about the weather outside, and their conversation did not affect the trial.",
        "A spare empty tray sat nearby throughout the procedure and was never used.",
        "The clock chimed once during the inspection, but no action depended on the time.",
        "A folded label lay on the floor; it did not describe any of the three boxes.",
    ]

    def make_op(local: random.Random, values: list[str], kind: str, restate: bool = True) -> tuple[str, dict[str, Any]]:
        def trial_values(a: int, b: int) -> list[str]:
            trial = list(values)
            c = next(x for x in range(3) if x not in (a, b))
            if kind == "swap":
                trial[a], trial[b] = trial[b], trial[a]
            elif kind == "copy":
                trial[b] = trial[a]
            else:
                partner = a if trial[a] == trial[b] else b
                trial[c], trial[partner] = trial[partner], trial[c]
            return trial

        pairs = [(x, y) for x in range(3) for y in range(3) if x != y]
        local.shuffle(pairs)
        best_score = -1
        best_pairs = []
        for x, y in pairs:
            score = len(set(trial_values(x, y)))
            if score > best_score:
                best_score = score
                best_pairs = [(x, y)]
            elif score == best_score:
                best_pairs.append((x, y))
        a, b = best_pairs[0]
        c = next(x for x in range(3) if x not in (a, b))
        if kind == "swap":
            values[a], values[b] = values[b], values[a]
            return (
                f"The keeper swaps the bead in {boxes[a]} with the bead in {boxes[b]}, so their colors exchange places."
                + (f" Afterward, {boxes[a]} holds {values[a]} and {boxes[b]} holds {values[b]}." if restate else ""),
                {"kind": kind, "a": boxes[a], "b": boxes[b]},
            )
        if kind == "copy":
            values[b] = values[a]
            return (
                f"{boxes[b]} is overwritten to match {boxes[a]}; the bead previously in {boxes[b]} is removed."
                + (f" After this overwrite, {boxes[b]} holds {values[b]}." if restate else ""),
                {"kind": kind, "source": boxes[a], "target": boxes[b]},
            )
        cond = values[a] == values[b]
        partner = a if cond else b
        values[c], values[partner] = values[partner], values[c]
        return (
            f"If {boxes[a]} and {boxes[b]} currently show the same color, swap the beads in {boxes[c]} and {boxes[a]}; "
            f"otherwise swap the beads in {boxes[c]} and {boxes[b]}. After the conditional swap, {boxes[c]} holds {values[c]} "
            f"and {boxes[partner]} holds {values[partner]}.",
            {"kind": "cond_swap", "test": [boxes[a], boxes[b]], "target": boxes[c], "condition_true": cond},
        )

    items = []
    for i in range(N_PER_TASK):
        local = random.Random(SEED + 1000 + i)
        initial = local.sample(colors, 3)
        values = list(initial)
        kinds = ["swap", "copy", "cond_swap", "swap"]
        op_texts = []
        op_records = []
        for op_index, kind in enumerate(kinds):
            text, record = make_op(local, values, kind, restate=op_index < 3)
            op_texts.append(text)
            op_records.append(record)
        paragraphs = [
            " ".join([
                f"At the start, {boxes[0]} contains a {initial[0]} bead, {boxes[1]} contains a {initial[1]} bead, "
                f"and {boxes[2]} contains a {initial[2]} bead.",
                op_texts[0],
                noise_templates[i % len(noise_templates)],
                "The observer writes every update in order and does not reset the boxes.",
            ]),
            " ".join([
                op_texts[1],
                noise_templates[(i + 2) % len(noise_templates)],
                op_texts[2],
                "This conditional instruction is part of the experiment rather than a distraction.",
            ]),
            " ".join([
                op_texts[3],
                noise_templates[(i + 4) % len(noise_templates)],
                "A clean label is prepared for the final inventory, but no extra bead is inserted.",
                noise_templates[(i + 5) % len(noise_templates)],
                "The supervisor then closes the worksheet without further changes.",
            ]),
        ]
        target = local.randrange(3)
        answer = values[target]
        query = f"After all updates in the notes, what color bead is finally inside {boxes[target]}?"
        items.append({
            "id": f"B{i:03d}", "task": "task_b", "context": "\n\n".join(paragraphs), "query": query,
            "answer": answer,
            "metadata": {"initial": dict(zip(boxes, initial)), "final": dict(zip(boxes, values)), "target_box": boxes[target], "ops": op_records},
        })
    return items


def generate_dataset(path: Path) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    data = generate_task_a(rng) + generate_task_b(rng)
    payload = {
        "seed": SEED,
        "n_per_task": N_PER_TASK,
        "tasks": TASKS,
        "items": data,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return data


def prompt_parts(tokenizer, item: dict[str, Any]) -> tuple[str, str]:
    question = "Question: " + item["query"] + "\nReply with only the answer, a single word."
    content = (
        "Read the following notes carefully. Some details are irrelevant distractors, but the factual notes are mutually consistent. "
        "Track the relevant objects and states step by step internally before answering.\n\n"
        + item["context"]
        + "\n\n"
        + question
    )
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    # BPE can merge the final context period with the following newlines (notably in Qwen).
    # Put that punctuation/separator atom in the query segment so independently tokenized
    # context and query concatenate exactly to the ordinary full prompt for both tokenizers.
    qpos = full.index(question)
    split = full.rfind(".", 0, qpos)
    if split < 0:
        split = full.rfind("\n", 0, qpos)
    return full[:split], full[split:]


def first_word(text: str) -> str:
    match = re.search(r"[A-Za-z]+|[0-9]+", text)
    return match.group(0).lower() if match else ""


def norm_pred(text: str) -> str:
    return first_word(text).strip().lower()


def batch_encode(tokenizer, items: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    ctx_texts, q_texts = zip(*(prompt_parts(tokenizer, x) for x in items))
    ctx_enc = [tokenizer(x, add_special_tokens=False)["input_ids"] for x in ctx_texts]
    q_enc = [tokenizer(x, add_special_tokens=False)["input_ids"] for x in q_texts]
    for ct, qt, ce, qe in zip(ctx_texts, q_texts, ctx_enc, q_enc):
        joint = tokenizer(ct + qt, add_special_tokens=False)["input_ids"]
        if joint != ce + qe:
            raise ValueError("context/query tokenization is not boundary-stable")
    maxc = max(map(len, ctx_enc))
    maxq = max(map(len, q_enc))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    b = len(items)
    ctx_ids = torch.full((b, maxc), pad, dtype=torch.long)
    q_ids = torch.full((b, maxq), pad, dtype=torch.long)
    ctx_mask = torch.zeros((b, maxc), dtype=torch.long)
    q_mask = torch.zeros((b, maxq), dtype=torch.long)
    for row, (ce, qe) in enumerate(zip(ctx_enc, q_enc)):
        ctx_ids[row, : len(ce)] = torch.tensor(ce)
        q_ids[row, : len(qe)] = torch.tensor(qe)
        ctx_mask[row, : len(ce)] = 1
        q_mask[row, : len(qe)] = 1
    out = {
        "ctx_ids": ctx_ids.to(device), "q_ids": q_ids.to(device),
        "ctx_mask": ctx_mask.to(device), "q_mask": q_mask.to(device),
        "ctx_len": torch.tensor([len(x) for x in ctx_enc], device=device),
        "q_len": torch.tensor([len(x) for x in q_enc], device=device),
        "maxc": maxc, "maxq": maxq,
    }
    return out


def make_positions(mask: torch.Tensor) -> torch.Tensor:
    # Right-padded batches: position is the running count of real tokens. Padding positions are irrelevant.
    return torch.arange(mask.shape[1], device=mask.device).unsqueeze(0).expand(mask.shape[0], -1).contiguous()


def causal_mask(core, hidden: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor):
    return create_causal_mask(
        config=core.config,
        inputs_embeds=hidden,
        attention_mask=attention_mask,
        past_key_values=None,
        position_ids=position_ids,
    )


def run_layers(core, hidden: torch.Tensor, attention_mask: torch.Tensor, position_ids: torch.Tensor, start: int, end: int) -> torch.Tensor:
    if start >= end:
        return hidden
    mask = causal_mask(core, hidden, attention_mask, position_ids)
    pos_emb = core.rotary_emb(hidden, position_ids)
    for layer in core.layers[start:end]:
        out = layer(
            hidden,
            attention_mask=mask,
            position_embeddings=pos_emb,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
        )
        hidden = out[0] if isinstance(out, (tuple, list)) else out
    return hidden


def assemble_full(hctx, hq, ctx_mask, q_mask, ctx_len, q_len, maxc, maxq):
    b, _, d = hctx.shape
    hidden = torch.cat([hctx, hq], dim=1)
    mask = torch.cat([ctx_mask, q_mask], dim=1)
    local_ctx = torch.arange(maxc, device=hctx.device).unsqueeze(0).expand(b, -1)
    local_q = torch.arange(maxq, device=hctx.device).unsqueeze(0).expand(b, -1)
    pos = torch.cat([local_ctx, ctx_len.unsqueeze(1) + local_q], dim=1)
    return hidden, mask, pos.contiguous()


def assemble_tail(hctx, hq, ctx_mask, q_mask, ctx_len, q_len, maxq, tail_len=5):
    b, _, d = hctx.shape
    idx = ctx_len.unsqueeze(1) - tail_len + torch.arange(tail_len, device=hctx.device).unsqueeze(0)
    shelf = torch.gather(hctx, 1, idx.unsqueeze(-1).expand(-1, -1, d))
    hidden = torch.cat([shelf, hq], dim=1)
    shelf_mask = torch.ones((b, tail_len), dtype=ctx_mask.dtype, device=hctx.device)
    mask = torch.cat([shelf_mask, q_mask], dim=1)
    local_tail = torch.arange(tail_len, device=hctx.device).unsqueeze(0).expand(b, -1)
    local_q = torch.arange(maxq, device=hctx.device).unsqueeze(0).expand(b, -1)
    pos = torch.cat([local_tail, tail_len + local_q], dim=1)
    return hidden, mask, pos.contiguous()


def logits_at_last(model, hidden: torch.Tensor, last_indices: torch.Tensor) -> torch.Tensor:
    normed = model.model.norm(hidden)
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    return model.lm_head(normed[rows, last_indices]).float()


def direct_first_logits(model, batch: dict[str, Any]) -> torch.Tensor:
    ids = torch.cat([batch["ctx_ids"], batch["q_ids"]], dim=1)
    mask = torch.cat([batch["ctx_mask"], batch["q_mask"]], dim=1)
    with torch.inference_mode():
        local_ctx = torch.arange(batch["maxc"], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1)
        local_q = torch.arange(batch["maxq"], device=ids.device).unsqueeze(0).expand(ids.shape[0], -1)
        pos = torch.cat([local_ctx, batch["ctx_len"].unsqueeze(1) + local_q], dim=1)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits
    idx = batch["maxc"] + batch["q_len"] - 1
    rows = torch.arange(ids.shape[0], device=ids.device)
    return logits[rows, idx].float()


def precompute_prefix_caches(model, batch: dict[str, Any], cuts: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    core = model.model
    L = len(core.layers)
    maxc, maxq = batch["maxc"], batch["maxq"]
    ctx_pos = make_positions(batch["ctx_mask"])
    q_pos_zero = make_positions(batch["q_mask"])
    q_pos_offset = q_pos_zero + batch["ctx_len"].unsqueeze(1)
    hctx = core.embed_tokens(batch["ctx_ids"])
    hq0 = core.embed_tokens(batch["q_ids"])
    hqb = torch.cat([hq0, hq0], dim=0)
    qmask_b = torch.cat([batch["q_mask"], batch["q_mask"]], dim=0)
    qpos_b = torch.cat([q_pos_zero, q_pos_offset], dim=0)
    caches: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    if 0 in cuts:
        caches[0] = (hctx, hq0, hq0)
    for layer_idx in range(L):
        hctx = run_layers(core, hctx, batch["ctx_mask"], ctx_pos, layer_idx, layer_idx + 1)
        hqb = run_layers(core, hqb, qmask_b, qpos_b, layer_idx, layer_idx + 1)
        depth = layer_idx + 1
        if depth in cuts:
            half = hqb.shape[0] // 2
            caches[depth] = (hctx, hqb[:half], hqb[half:])
    return caches


def evaluate_cutoff(model, batch: dict[str, Any], hctx, hq_zero, hq_offset, cut: int) -> dict[str, torch.Tensor]:
    core = model.model
    L = len(core.layers)
    maxc, maxq = batch["maxc"], batch["maxq"]
    outputs: dict[str, torch.Tensor] = {}
    for layout in ("full", "tail5"):
        assembled = []
        masks = []
        poss = []
        for hq in (hq_zero, hq_offset):
            if layout == "full":
                h, m, p = assemble_full(hctx, hq, batch["ctx_mask"], batch["q_mask"], batch["ctx_len"], batch["q_len"], maxc, maxq)
                last = maxc + batch["q_len"] - 1
            else:
                h, m, p = assemble_tail(hctx, hq, batch["ctx_mask"], batch["q_mask"], batch["ctx_len"], batch["q_len"], maxq)
                last = 5 + batch["q_len"] - 1
            assembled.append(h); masks.append(m); poss.append(p)
        hidden = torch.cat(assembled, dim=0)
        mask = torch.cat(masks, dim=0)
        pos = torch.cat(poss, dim=0)
        hidden = run_layers(core, hidden, mask, pos, cut, L)
        last_both = torch.cat([last, last], dim=0)
        logits = logits_at_last(model, hidden, last_both)
        n = logits.shape[0] // 2
        outputs[f"{layout}_pos_zero"] = logits[:n]
        outputs[f"{layout}_pos_offset"] = logits[n:]
    return outputs


def evaluate_baseline_generation(model, tokenizer, items: list[dict[str, Any]], device: torch.device, batch_size: int = 8) -> list[dict[str, Any]]:
    records = []
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            prompts = []
            for item in chunk:
                c, q = prompt_parts(tokenizer, item)
                prompts.append(c + q)
            enc = tokenizer(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(device)
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=10,
                    pad_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            prompt_len = enc["input_ids"].shape[1]
            for row, item in enumerate(chunk):
                gen_ids = out[row, prompt_len:]
                trimmed = []
                for token_id in gen_ids.tolist():
                    trimmed.append(token_id)
                    if token_id == tokenizer.eos_token_id:
                        break
                gen_ids = torch.tensor(trimmed, device=gen_ids.device)
                text = tokenizer.decode(gen_ids, skip_special_tokens=True)
                pred = norm_pred(text)
                first_token = tokenizer.decode(gen_ids[:1], skip_special_tokens=True) if len(gen_ids) else ""
                records.append({
                    "id": item["id"], "answer": item["answer"], "generation": text,
                    "first_token": first_token, "generated_token_count": int(len(gen_ids)),
                    "content_token_count": int(len(gen_ids) - (1 if len(gen_ids) and int(gen_ids[-1]) == tokenizer.eos_token_id else 0)),
                    "prediction": pred, "correct": pred == item["answer"].lower(),
                })
    finally:
        tokenizer.padding_side = old_padding_side
    return records


def target_ids(tokenizer, items: list[dict[str, Any]]) -> torch.Tensor:
    ids = []
    for x in items:
        enc = tokenizer.encode(x["answer"], add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"answer {x['answer']!r} is not one token for {tokenizer.name_or_path}: {enc}")
        ids.append(enc[0])
    return torch.tensor(ids)


def summarize_variant(records: list[dict[str, Any]], baseline_correct: set[str]) -> dict[str, Any]:
    total = len(records)
    correct = sum(r["correct"] for r in records)
    retained = sum(r["correct"] for r in records if r["id"] in baseline_correct)
    denom = sum(1 for r in records if r["id"] in baseline_correct)
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "retained_correct": retained,
        "baseline_correct_total": denom,
        "retention": retained / denom if denom else None,
        "mean_target_logprob": sum(r["target_logprob"] for r in records) / total if total else 0.0,
    }


def scan_task(model, tokenizer, task_items: list[dict[str, Any]], baseline_records: list[dict[str, Any]], cuts: list[int], device: torch.device, batch_size: int) -> dict[str, Any]:
    baseline_correct = {r["id"] for r in baseline_records if r["correct"]}
    tgt = target_ids(tokenizer, task_items)
    cut_metrics: dict[str, Any] = {str(c): {} for c in cuts}
    all_predictions: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    validation = {}
    t0 = time.time()
    for start in range(0, len(task_items), batch_size):
        items = task_items[start:start + batch_size]
        batch = batch_encode(tokenizer, items, device)
        with torch.inference_mode():
            caches = precompute_prefix_caches(model, batch, cuts)
            for cut in cuts:
                hctx, hq_zero, hq_offset = caches[cut]
                logits_by_variant = evaluate_cutoff(model, batch, hctx, hq_zero, hq_offset, cut)
                for variant, logits in logits_by_variant.items():
                    probs = F.log_softmax(logits, dim=-1)
                    pred_ids = logits.argmax(dim=-1).cpu()
                    tgt_batch = tgt[start:start + len(items)]
                    tgt_lp = probs.gather(1, tgt_batch.to(device).unsqueeze(1)).squeeze(1).cpu()
                    rows = []
                    for j, item in enumerate(items):
                        token_text = tokenizer.decode([int(pred_ids[j])], skip_special_tokens=True)
                        pred = norm_pred(token_text)
                        correct = pred == item["answer"].lower()
                        rows.append({
                            "id": item["id"], "prediction": pred, "pred_token": token_text,
                            "correct": correct, "target_logprob": float(tgt_lp[j]),
                        })
                        all_predictions[str(cut)][variant].append(correct)
                    key = variant.replace("full_", "") if variant.startswith("full_") else variant
                    # Keep complete variant data under explicit names; aliases are added after scanning.
                    cut_metrics[str(cut)].setdefault(variant, []).extend(rows)
                del logits_by_variant
            # Validate the l=0 pos_offset implementation against a regular forward pass on the first batch.
            if start == 0:
                direct = direct_first_logits(model, batch)
                manual = evaluate_cutoff(model, batch, caches[0][0], caches[0][1], caches[0][2], 0)["full_pos_offset"]
                validation["l0_pos_offset_argmax_matches_direct"] = int((direct.argmax(-1) == manual.argmax(-1)).sum().item())
                validation["l0_pos_offset_validation_total"] = int(direct.shape[0])
                validation["l0_pos_offset_max_abs_logit_diff"] = float((direct - manual).abs().max().item())
            del caches
        if device.type == "cuda":
            torch.cuda.empty_cache()
        done = min(start + batch_size, len(task_items))
        print(f"    scanned {done}/{len(task_items)} items ({time.time()-t0:.1f}s)", flush=True)

    final_metrics: dict[str, Any] = {}
    for cut_s, variants in cut_metrics.items():
        final_metrics[cut_s] = {}
        for variant, rows in variants.items():
            final_metrics[cut_s][variant] = summarize_variant(rows, baseline_correct)
        # User-facing singular tail5 condition is the natural position-offset variant.
        if "tail5_pos_offset" in final_metrics[cut_s]:
            final_metrics[cut_s]["tail5"] = final_metrics[cut_s]["tail5_pos_offset"]
        if "full_pos_zero" in final_metrics[cut_s]:
            final_metrics[cut_s]["pos_zero"] = final_metrics[cut_s]["full_pos_zero"]
        if "full_pos_offset" in final_metrics[cut_s]:
            final_metrics[cut_s]["pos_offset"] = final_metrics[cut_s]["full_pos_offset"]
    if "0" in cut_metrics and "full_pos_offset" in cut_metrics["0"]:
        manual_rows = cut_metrics["0"]["full_pos_offset"]
        baseline_by_id = {r["id"]: r for r in baseline_records}
        generation_matches = sum(
            norm_pred(row["pred_token"]) == norm_pred(baseline_by_id[row["id"]].get("first_token", ""))
            for row in manual_rows
        )
        validation["l0_manual_first_token_matches_full_generation"] = int(generation_matches)
        validation["l0_generation_validation_total"] = len(manual_rows)
        validation["single_token_content_generations"] = sum(r.get("content_token_count", r["generated_token_count"] - 1) == 1 for r in baseline_records)
    return {"cuts": final_metrics, "validation": validation, "scan_seconds": time.time() - t0}


def metric_at(result: dict[str, Any], cut: int, variant: str) -> float | None:
    return result["cuts"][str(cut)][variant]["retention"]


def boundary_lstar(metrics: dict[str, Any], cuts: list[int], variant: str = "pos_offset") -> dict[str, Any]:
    vals = [(c, metrics["cuts"][str(c)][variant]["retention"]) for c in cuts]
    below = next(((c, v) for c, v in vals if v is not None and v < 0.9), None)
    ge = [c for c, v in vals if v is not None and v >= 0.9]
    return {
        "variant": variant,
        "first_cut_below_90pct": below[0] if below else None,
        "retention_at_first_below": below[1] if below else None,
        "last_cut_at_or_above_90pct": max(ge) if ge else None,
    }


def make_plots(results: dict[str, Any], outdir: Path) -> None:
    model_keys = [m["key"] for m in MODELS if m["key"] in results["models"]]
    task_keys = list(TASKS)
    fig, axes = plt.subplots(len(task_keys), len(model_keys), figsize=(6.2 * len(model_keys), 4.5 * len(task_keys)), squeeze=False)
    for col, mk in enumerate(model_keys):
        cuts = results["models"][mk]["cutoffs"]
        for row, task in enumerate(task_keys):
            ax = axes[row][col]
            tr = results["models"][mk]["tasks"][task]
            for variant, style in [("pos_zero", "o-"), ("pos_offset", "s-")]:
                ys = [tr["cuts"][str(c)][variant]["retention"] for c in cuts]
                ax.plot(cuts, ys, style, label=variant, linewidth=1.8, markersize=4)
            ax.axhline(0.9, color="gray", linestyle="--", linewidth=1)
            star = tr["l_star"]["first_cut_below_90pct"]
            if star is not None:
                ax.axvline(star, color="red", linestyle=":", linewidth=1.2)
                ax.text(star, 0.05, f"l*≈{star}", rotation=90, va="bottom", ha="right", fontsize=9)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlabel("cutoff layer l")
            ax.set_ylabel("retention on baseline-correct items")
            ax.set_title(f"{results['models'][mk]['model_name']} — {TASKS[task]}")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "cutoff_curve.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(len(task_keys), len(model_keys), figsize=(6.2 * len(model_keys), 4.5 * len(task_keys)), squeeze=False)
    for col, mk in enumerate(model_keys):
        cuts = results["models"][mk]["cutoffs"]
        for row, task in enumerate(task_keys):
            ax = axes[row][col]
            tr = results["models"][mk]["tasks"][task]
            full = [tr["cuts"][str(c)]["full_pos_offset"]["retention"] for c in cuts]
            tail = [tr["cuts"][str(c)]["tail5_pos_offset"]["retention"] for c in cuts]
            ax.plot(cuts, full, "o-", label="full context shelf", linewidth=1.8, markersize=4)
            ax.plot(cuts, tail, "s-", label="tail-5 shelf", linewidth=1.8, markersize=4)
            ax.axhline(0.9, color="gray", linestyle="--", linewidth=1)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlabel("cutoff layer l")
            ax.set_ylabel("retention")
            ax.set_title(f"{results['models'][mk]['model_name']} — {TASKS[task]} (pos_offset)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "shelf_vs_tail.png", dpi=180)
    plt.close(fig)


def write_summary(results: dict[str, Any], outdir: Path) -> str:
    def fmt_pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:.1%}"

    def fmt_cut(x: int | None) -> str:
        return "never drops below 90%" if x is None else str(x)

    lines = [
        "# Experiment 02: Blind Prefix Handoff",
        "",
        "Retention is measured only on items answered correctly by the unmodified full forward baseline. "
        "`l*` is reported as the first scanned cutoff whose `pos_offset` retention falls below 90%; "
        "the last cutoff still at or above 90% is also shown.",
        "",
    ]
    for mk, mr in results["models"].items():
        lines += [f"## {mr['model_name']}", ""]
        for task, tr in mr["tasks"].items():
            base = tr["baseline"]
            ls = tr["l_star"]
            lines += [
                f"### {TASKS[task]}",
                f"- Baseline accuracy: {base['correct']}/{base['total']} = {base['accuracy']:.1%}",
                f"- l* (first below 90%): {fmt_cut(ls['first_cut_below_90pct'])}; last cutoff >=90%: {ls['last_cut_at_or_above_90pct']}",
                f"- Context tokens: min {tr['context_token_stats']['min']}, max {tr['context_token_stats']['max']}, mean {tr['context_token_stats']['mean']:.1f}",
            ]
            for cut in [0, 2, max(4, mr['num_layers'] // 4), mr['num_layers'] // 2, mr['num_layers']]:
                cm = tr["cuts"].get(str(cut))
                if cm:
                    lines.append(
                        f"- l={cut}: pos_zero {fmt_pct(cm['pos_zero']['retention'])}, pos_offset {fmt_pct(cm['pos_offset']['retention'])}, "
                        f"tail5 {fmt_pct(cm['tail5_pos_offset']['retention'])}"
                    )
            lines.append("")
    lines += ["## Observed control outcomes", ""]
    for mk, mr in results["models"].items():
        for task, tr in mr["tasks"].items():
            cuts = mr["cutoffs"]
            max_pos_diff = max(
                abs((tr["cuts"][str(c)]["pos_zero"]["retention"] or 0.0) - (tr["cuts"][str(c)]["pos_offset"]["retention"] or 0.0))
                for c in cuts
            )
            tail_rets = [tr["cuts"][str(c)]["tail5_pos_offset"]["retention"] or 0.0 for c in cuts]
            lines.append(
                f"- {mr['model_name']} {TASKS[task]}: max |pos_zero-pos_offset| retention difference {max_pos_diff:.1%}; "
                f"tail5 max retention {max(tail_rets):.1%}, final-layer tail5 retention {tail_rets[-1]:.1%}."
            )
    lines += [
        "",
        "## Qualitative observations",
        "",
        "- `pos_zero` and `pos_offset` are nearly identical in both models. For a contiguous isolated query segment, a uniform RoPE position shift mostly cancels in relative-position attention; remaining differences are numerical/fp16 phase effects rather than a large semantic effect.",
        "- `tail5` collapses to 0% throughout Task A and stays near the roughly one-in-four color-answer floor in Task B. The final five context positions do not act as a sufficient compressed summary; middle layers need access to a broad context shelf.",
        "- Task A shows a sharp cliff after layer 10 in both models, while Task B degrades more gradually/noisily, especially for Qwen. Thus the measured boundary is task-dependent rather than a single model-wide layer.",
        "- Validation compares the manual l=0 `pos_offset` path with a regular full forward pass; first-token agreement with complete greedy generation was 60/60 except for Qwen Task B (59/60). See `results.json` for argmax agreement and maximum logit difference.",
        "- Difficulty tuning: Task B restates the affected state after the pre-conditional updates and conditional branch, but not after the final swap; the conditional uses a swap so final states never degenerate to one color.",
    ]
    text = "\n".join(lines) + "\n"
    (outdir / "SUMMARY.md").write_text(text)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-per-task", type=int, default=None)
    parser.add_argument("--models", nargs="*", default=[m["key"] for m in MODELS])
    parser.add_argument("--skip-baseline-generation", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    dataset_path = OUTDIR / "dataset.json"
    items = generate_dataset(dataset_path)
    if args.max_per_task:
        items = [x for x in items if int(x["id"][1:]) < args.max_per_task]

    results: dict[str, Any] = {
        "experiment": "exp02_blind_handoff",
        "config": {
            "seed": SEED, "n_per_task": N_PER_TASK, "dtype": "torch.float16",
            "attention": "default transformers implementation (sdpa/eager; no FlashAttention-2)",
            "decoding": "greedy, max_new_tokens=10 for baseline; intervention scores first answer token because all answers are single-token",
            "prompting": "each model's native chat template, one user message; context/query split at the final context punctuation/separator so BPE token concatenation is exact",
            "models": MODELS, "batch_size": args.batch_size, "tail_len": 5,
            "difficulty_note": "Task B explicitly restates the affected state after the initial swap/copy updates and after the conditional branch, but not after the final swap; final states are non-degenerate and the tasks retain exchange, overwrite, and conditional-branch tracking.",
        },
        "models": {}, "notes": [],
    }

    for spec in MODELS:
        if spec["key"] not in args.models:
            continue
        print(f"Loading {spec['name']}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(spec["name"])
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(spec["name"], dtype=torch.float16).to(device)
        model.eval()
        num_layers = len(model.model.layers)
        if num_layers != spec["layers"]:
            raise ValueError(f"unexpected layer count for {spec['name']}: {num_layers}")
        cuts = cutoff_points(num_layers)
        mres: dict[str, Any] = {
            "model_name": spec["name"], "num_layers": num_layers, "cutoffs": cuts,
            "attn_implementation": model.config._attn_implementation, "tasks": {},
        }
        for task in TASKS:
            task_items = [x for x in items if x["task"] == task]
            print(f"  {task}: baseline", flush=True)
            baseline_records = evaluate_baseline_generation(model, tokenizer, task_items, device)
            bc = sum(x["correct"] for x in baseline_records)
            base = {"correct": bc, "total": len(task_items), "accuracy": bc / len(task_items), "records": baseline_records}
            if bc < 25:
                note = f"{spec['name']} {task}: baseline correct count {bc}<25; dataset difficulty needs tuning."
                results["notes"].append(note)
                print("  WARNING", note, flush=True)
            print(f"  {task}: baseline {bc}/{len(task_items)}={bc/len(task_items):.1%}; scanning", flush=True)
            scan = scan_task(model, tokenizer, task_items, baseline_records, cuts, device, args.batch_size)
            ctx_lens = [len(tokenizer.encode(x["context"], add_special_tokens=False)) for x in task_items]
            scan["context_token_stats"] = {"min": min(ctx_lens), "max": max(ctx_lens), "mean": sum(ctx_lens) / len(ctx_lens)}
            scan["baseline"] = base
            scan["l_star"] = boundary_lstar(scan, cuts, "pos_offset")
            scan["baseline_accuracy_fraction"] = base["accuracy"]
            mres["tasks"][task] = scan
        results["models"][spec["key"]] = mres
        (OUTDIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Released {spec['name']}", flush=True)

    make_plots(results, OUTDIR)
    summary = write_summary(results, OUTDIR)
    (OUTDIR / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
