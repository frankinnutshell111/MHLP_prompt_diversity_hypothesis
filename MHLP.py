import os
import re
import json
import math
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM


# =========================
# Config
# =========================

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_JSONL = "aime_train.jsonl"
TEST_JSONL = "aime_test.jsonl"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

NUM_MH_ITERS = 2
BURN_IN = 20
THIN = 5
PROPOSAL_BATCH_SIZE = 4
EVAL_SUBSET_SIZE = 12 
MAX_NEW_TOKENS_ANSWER = 128
MAX_NEW_TOKENS_PROPOSAL = 256
TEMPERATURE_PROPOSAL = 0.8
TARGET_NUM_POSTERIOR_SAMPLES = 10
tau = 0.5

BASE_PROMPT = (
    "Solve the following AIME-style mathematics problem carefully. "
    "Reason step by step, but keep the reasoning concise. "
    "End your response with a line exactly in the format: Final answer: <integer>."
)


# =========================
# Data
# =========================

def load_jsonl(path: str) -> List[Dict[str, str]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            data.append({"problem": row["problem"], "answer": str(row["answer"]).strip()})
    return data


# =========================
# Model loading
# =========================

def load_model(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=DTYPE,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    return tokenizer, model


# =========================
# Prompt formatting
# =========================

def format_math_prompt(system_prompt: str, problem: str) -> str:
    return (
        f"{system_prompt}\n\n"
        f"Problem:\n{problem}\n\n"
        f"Provide your response, and end with:\n"
        f"Final answer: <integer>\n"
    )


def format_proposal_prompt(current_prompt: str) -> str:
    return (
        "You are optimizing a system prompt for solving AIME-style math problems.\n\n"
        "Requirements for the new prompt:\n"
        "1. It must clearly instruct careful mathematical reasoning.\n"
        "2. It must require the final line to be exactly: Final answer: <integer>\n"
        "3. It must require that if the answer is an integer between 0 and 100, append 0s to make it into a 3 digits number, for example if the answer is 33 then output as 033"
        "4. It should stay concise and not become much longer than the current prompt.\n"
        f"Current prompt:\n{current_prompt}\n\n"
        "Return only the improved prompt text, with no explanation."
    )


# =========================
# Generation helpers
# =========================

@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float = 1.0,
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = outputs[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def extract_final_answer(text: str) -> str:
    m = re.search(r"Final answer:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if m:
        ans = m.group(1).strip()
        m2 = re.search(r"-?\d+", ans)
        return m2.group(0) if m2 else ans

    ints = re.findall(r"-?\d+", text)
    return ints[-1] if ints else ""


# =========================
# Likelihood scoring p(D | theta)
# =========================

@torch.no_grad()
def continuation_logprob(
    model,
    tokenizer,
    prefix_text: str,
    continuation_text: str,
) -> float:
    """
    Returns log p(continuation_text | prefix_text) under a causal LM.
    """
    prefix_ids = tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    full_ids = tokenizer(prefix_text + continuation_text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)

    outputs = model(full_ids)
    logits = outputs.logits[:, :-1, :]  
    target = full_ids[:, 1:]          

    log_probs = F.log_softmax(logits, dim=-1)
    token_log_probs = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)

    prefix_len = prefix_ids.shape[1]
    full_len = full_ids.shape[1]

    start = max(prefix_len - 1, 0)
    end = full_len - 1

    if end <= start:
        return 0.0

    return token_log_probs[0, start:end].sum().item()


def log_p_y_given_x_theta(
    model,
    tokenizer,
    theta: str,
    problem: str,
    gold_answer: str,
) -> float:
    prefix = format_math_prompt(theta, problem)
    target = f"Final answer: {gold_answer}"
    return continuation_logprob(model, tokenizer, prefix, target)


def log_p_D_given_theta(
    model,
    tokenizer,
    theta: str,
    dataset: List[Dict[str, str]],
) -> float:
    total = 0.0
    for row in dataset:
        total += log_p_y_given_x_theta(model, tokenizer, theta, row["problem"], row["answer"])
    return total


# =========================
# TextGrad-style proposal
# =========================



def propose_new_prompt(
    model,
    tokenizer,
    current_theta: str,
    problem: str,
) -> str:
    proposal_prompt = format_proposal_prompt(current_theta)
    proposal = generate_text(
        model,
        tokenizer,
        proposal_prompt,
        max_new_tokens=MAX_NEW_TOKENS_PROPOSAL,
        do_sample=True,
        temperature=TEMPERATURE_PROPOSAL,
    )

    proposal = proposal.strip().strip('"').strip()
    proposal = proposal.split("\n\n")[0].strip()
    return proposal if proposal else current_theta


# =========================
# Evaluation
# =========================

def evaluate_prompt_accuracy(
    model,
    tokenizer,
    theta: str,
    dataset: List[Dict[str, str]],
) -> float:
    correct = 0
    for row in dataset:
        prompt = format_math_prompt(theta, row["problem"])
        pred_text = generate_text(
            model, tokenizer, prompt,
            max_new_tokens=MAX_NEW_TOKENS_ANSWER,
            do_sample=False,
        )
        pred = extract_final_answer(pred_text)
        correct += int(pred == row["answer"])
    return correct / max(len(dataset), 1)


def majority_vote_accuracy(
    model,
    tokenizer,
    prompt_samples: List[str],
    dataset: List[Dict[str, str]],
) -> float:
    correct = 0
    for row in dataset:
        votes = []
        for theta in prompt_samples:
            prompt = format_math_prompt(theta, row["problem"])
            pred_text = generate_text(
                model, tokenizer, prompt,
                max_new_tokens=MAX_NEW_TOKENS_ANSWER,
                do_sample=False,
            )
            votes.append(extract_final_answer(pred_text))

        # majority vote
        counts = {}
        for v in votes:
            counts[v] = counts.get(v, 0) + 1
        majority = max(counts.items(), key=lambda kv: kv[1])[0]
        correct += int(majority == row["answer"])
    return correct / max(len(dataset), 1)


# =========================
# MHLP-lite Sampler
# =========================

@dataclass
class ChainState:
    theta: str
    log_like: float


def mhlp_lite(
    model,
    tokenizer,
    train_data: List[Dict[str, str]],
    init_theta: str,
    num_iters: int,
    burn_in: int,
    thin: int,
    target_num_samples: int,
) -> Tuple[List[str], List[ChainState]]:
    """
    MHLP-lite:
      - proposal via LLM rewrite with constraints
      - acceptance using only likelihood ratio
    This matches a practical approximation of the paper rather than exact MH.
    """

    score_subset = random.sample(train_data, min(EVAL_SUBSET_SIZE, len(train_data)))

    current_theta = init_theta
    current_log_like = log_p_D_given_theta(model, tokenizer, current_theta, score_subset)
    states = [ChainState(theta=current_theta, log_like=current_log_like)]

    kept = []

    for t in range(num_iters):
        proposal_theta = propose_new_prompt(model, tokenizer, current_theta, train_data)
        proposal_log_like = log_p_D_given_theta(model, tokenizer, proposal_theta, score_subset)

        log_alpha = (proposal_log_like - current_log_like) / tau
        alpha = min(1.0, math.exp(min(log_alpha, 50.0)))

        if random.random() < alpha:
            current_theta = proposal_theta
            current_log_like = proposal_log_like

        states.append(ChainState(theta=current_theta, log_like=current_log_like))

        idx = t + 1
        if idx > burn_in and ((idx - burn_in) % thin == 0):
            kept.append(current_theta)
            if len(kept) >= target_num_samples:
                break

        print(f"[iter {idx:03d}] alpha={alpha:.4f} log_like={current_log_like:.2f}")
        print(f"Current theta: {current_theta[:160]}")
        print("-" * 80)

    return kept, states


# =========================
# Main
# =========================

def main():
    train_data = load_jsonl(TRAIN_JSONL)
    test_data = load_jsonl(TEST_JSONL)

    tokenizer, model = load_model(MODEL_NAME)

    print("Loaded model.")
    print(f"Train size: {len(train_data)} | Test size: {len(test_data)}")

    prompt_samples, chain = mhlp_lite(
        model=model,
        tokenizer=tokenizer,
        train_data=train_data,
        init_theta=BASE_PROMPT,
        num_iters=NUM_MH_ITERS,
        burn_in=BURN_IN,
        thin=THIN,
        target_num_samples=TARGET_NUM_POSTERIOR_SAMPLES,
    )

    print("\n=== Posterior-like prompt samples ===")
    for i, p in enumerate(prompt_samples, 1):
        print(f"[{i}] {p}")

    print("\n=== Individual prompt accuracies on test ===")
    for i, p in enumerate(prompt_samples, 1):
        acc = evaluate_prompt_accuracy(model, tokenizer, p, test_data)
        print(f"Prompt {i:02d}: {acc:.3f}")

    mv_acc = majority_vote_accuracy(model, tokenizer, prompt_samples, test_data)
    print(f"\nMajority-vote accuracy over sampled prompts: {mv_acc:.3f}")

if __name__ == "__main__":
    main()