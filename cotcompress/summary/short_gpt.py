"""Original process_sample from summary_for_short_gpt.py, with clients supplied by the caller."""

import asyncio
from .compressor import template
from .snapshot import check_prompt, prompt_settings

MIN_WORD_LIMIT = 15
PRUNE_RATIO = 0.7
CONCURRENT_REQUESTS = 8
PROMPT_TEMPLATE = template("short_gpt")
import json

MODEL_NAME = "gpt-5-mini"


def extract_text(resp):
    if hasattr(resp, "output_text") and resp.output_text:
        return resp.output_text.strip()

    texts = []
    for item in getattr(resp, "output", []) or []:
        if getattr(item, "type", None) == "message":
            for c in getattr(item, "content", []):
                if getattr(c, "type", None) == "output_text":
                    texts.append(getattr(c, "text", ""))

    result = "\n".join(texts).strip()

    # 如果还是空，打印完整resp结构帮助排查
    if not result:
        print(f"⚠️ extract_text失败，resp.output = {getattr(resp, 'output', 'NO OUTPUT')}")

    return result


def bind(client, *, PRUNE_RATIO=PRUNE_RATIO, PROMPT_TEMPLATE=PROMPT_TEMPLATE):
    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)
    write_lock = asyncio.Lock()

    async def process_sample(idx, sample, tokenizer, fout):
        async with semaphore:
            question = sample.get("instruction", "").strip()
            answer = sample.get("output", "").strip()

            word_count = len(answer.split())
            word_limit = max(MIN_WORD_LIMIT, int(word_count * PRUNE_RATIO))
            origin_token = len(tokenizer.encode(answer, add_special_tokens=False))

            prompt = PROMPT_TEMPLATE.format(question=question, answer=answer, word_limit=word_limit)

            simplified = ""
            for attempt in range(3):  # 最多重试3次
                try:
                    resp = await client.responses.create(
                        model=MODEL_NAME,
                        input=prompt,
                        max_output_tokens=12000,
                        reasoning={"effort": "medium"},  # 加这一行
                    )
                    simplified = extract_text(resp)

                    if simplified:
                        break
                    else:
                        print(f"⚠️ 行 {idx} 第{attempt + 1}次返回为空，重试...")

                except Exception as e:
                    print(f"❌ 行 {idx} 第{attempt + 1}次失败: {e}")
                    await asyncio.sleep(2**attempt)  # 1s, 2s, 4s 指数退避

            if not simplified:
                print(f"❌ 行 {idx} 最终失败，simplified为空")

            compressed_token = (
                len(tokenizer.encode(simplified, add_special_tokens=False)) if simplified else 0
            )
            compression_ratio = round(compressed_token / origin_token, 4) if origin_token > 0 else 0

            result = {
                "line_num": idx,
                "question": question,
                "original_cot": answer,
                "simplified_cot": simplified,
                "original_word_count": word_count,
                "word_limit": word_limit,
                "origin_token": origin_token,
                "compressed_token": compressed_token,
                "compression_ratio": compression_ratio,
            }

            async with write_lock:
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()

            print(f"✅ 行 {idx} | 原始词数={word_count} | 压缩比={compression_ratio}")

    process_sample.settings = prompt_settings(__name__, MODEL_NAME, PRUNE_RATIO, PROMPT_TEMPLATE)
    return process_sample


import os


async def run(INPUT_FILE, OUTPUT_FILE, process_sample):
    check_prompt(OUTPUT_FILE, process_sample.settings)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

    # 读取已完成的行号（断点续跑）
    done = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["line_num"])
                except:
                    continue
        print(f"⏭️ 已跳过 {len(done)} 条")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        samples = [json.loads(line.strip()) for line in f if line.strip()]

    to_process = [(idx, s) for idx, s in enumerate(samples, 1) if idx not in done]
    print(f"🚀 待处理 {len(to_process)} 条，并发数={CONCURRENT_REQUESTS}")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    # append 模式，边跑边写
    with open(OUTPUT_FILE, "a", encoding="utf-8") as fout:
        tasks = [process_sample(idx, sample, tokenizer, fout) for idx, sample in to_process]
        await asyncio.gather(*tasks)

    print("🎉 全部完成！")
