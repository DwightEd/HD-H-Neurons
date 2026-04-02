import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from tqdm import tqdm
import os


# ========= H-neurons 精确 answer token 定位 =========
def get_region_indices(full_ids, tokenizer, question, response, answer_tokens):
    full_tokens = [tokenizer.decode([tid]) for tid in full_ids[0]]
    answer_tokens = [t.replace("▁", " ").replace("Ġ", " ") for t in answer_tokens]

    user_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        return_tensors="pt"
    )
    input_len = user_ids.shape[1] - 1
    output_start = input_len + 1

    ans_start, ans_end = None, None
    m = len(answer_tokens)

    for i in range(output_start, len(full_tokens) - m + 1):
        if full_tokens[i:i+m] == answer_tokens:
            ans_start, ans_end = i, i+m
            break

    return (ans_start, ans_end)

#Llama-3.1-8B-Instruct Qwen3-8B
# ========= 主程序 =========
save_type="test"
model_name = "/share/home/tm902089733300000/a902082410/lzs/models/Llama-3.1-8B-Instruct"
data_path = f"data/examples/Llama33_TriviaQA_answer_tokens_{save_type}.jsonl"
train_ids_path = f"data/examples/Llama33_TriviaQA_{save_type}_qids.json"

save_dir = f"attention_hidden_data/Qwen3-8B/Trivial_{save_type}"
os.makedirs(save_dir, exist_ok=True)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    attn_implementation="eager",
    torch_dtype=torch.float16
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
device = "cuda:0"

with open(train_ids_path) as f:
    id_map = json.load(f)
target_ids = set(id_map["t"] + id_map["f"])

samples = [json.loads(line) for line in open(data_path)]

idx = 0
for i, sample_dict in enumerate(tqdm(samples)):
    qid = list(sample_dict.keys())[0]
    if qid not in target_ids:
        continue

    data = sample_dict[qid]
    question = data["question"]
    response = data["response"]
    answer_tokens = data["answer_tokens"]

    # ===== 与 H-neurons 完全一致的 chat 构造 =====
    msgs = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": response}
    ]
    input_ids = tokenizer.apply_chat_template(
        msgs,
        return_tensors="pt",
        add_generation_prompt=False
    ).to(device)

    # ===== forward 拿全 attention（不切）=====
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            output_attentions=True,
            return_dict=True
        )

    all_attentions = torch.stack(
        [att.squeeze(0).cpu() for att in outputs.attentions],
        dim=0
    )  # (layers, heads, seq, seq)

    # ===== 精确定位 answer token =====
    ans_span = get_region_indices(
        input_ids,
        tokenizer,
        question,
        response,
        answer_tokens
    )

    seq_len = input_ids.shape[-1]
    hallucination_labels = [0] * seq_len

    # 关键：只有 answer token 可能为 1
    if ans_span[0] is not None:
        s, e = ans_span
        # 关键：根据 t / f 决定 answer token 是否 hallucination
        if qid in id_map["t"]:          # hallucinated sample
            for t in range(s, e):
                hallucination_labels[t] = 1
        # else: qid in f → 保持 0（faithful）

    # ===== response_idx 和你原代码一致 =====
    user_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        return_tensors="pt"
    )
    if ans_span[0] is not None:
        response_idx = ans_span[0]
        token_ids = input_ids.squeeze(0).cpu()[:ans_span[1]]
        hallucination_labels=hallucination_labels[:ans_span[1]]
        # ===== 截断 all_attentions =====
        all_attentions = all_attentions[:, :, :ans_span[1], :ans_span[1]]
    else:
        response_idx = user_ids.shape[-1]
        token_ids = input_ids.squeeze(0).cpu()

    save_obj = {
        "source_id": qid,
        "response_idx": response_idx,
        "token_ids": token_ids,
        "attention": all_attentions,
        "hallucination_labels": hallucination_labels,
        "original_idx": i,
    }

    idx += 1
    torch.save(save_obj, f"{save_dir}/sample_{idx}.pt")

print(f"Saved {idx} samples to {save_dir}")