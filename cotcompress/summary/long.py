"""Original process_sample from summary_for_long.py, with clients supplied by the caller."""

import asyncio
from .compressor import template
from .snapshot import check_prompt, prompt_settings, GEMINI_RETRY_DELAYS

MIN_WORD_LIMIT = 15
PRUNE_RATIO = 0.5
CONCURRENT_REQUESTS = 8
PROMPT_TEMPLATE = template("long")

MODEL_NAME = "gemini-2.5-flash"


def bind(model, *, PRUNE_RATIO=PRUNE_RATIO, PROMPT_TEMPLATE=PROMPT_TEMPLATE):
    async def process_sample(sample, line_num, tokenizer, semaphore):
        async with semaphore:
            for retry in range(len(GEMINI_RETRY_DELAYS) + 1):
                try:
                    question = sample.get("instruction", "").strip()
                    answer = sample.get("output", "").strip()
                    # solution = sample.get("solution_output").strip()

                    # messages = sample.get("messages", [])
                    # question = ""
                    # answer = ""
                    # for msg in messages:
                    #     if msg.get("role") == "user" and not question:
                    #         question = msg.get("content", "").strip()
                    #     elif msg.get("role") == "assistant" and not answer:
                    #         answer = msg.get("content", "").strip()

                    word_count = len(answer.split())
                    word_limit = max(MIN_WORD_LIMIT, int(word_count * PRUNE_RATIO))
                    min_words = int(word_count * PRUNE_RATIO * 0.9)
                    max_words = int(word_count * PRUNE_RATIO * 1.1)

                    origin_token_count = len(tokenizer.encode(answer))
                    token_limit = int(origin_token_count * PRUNE_RATIO)

                    # origin_solution_count = len(tokenizer.encode(solution))

                    prompt = PROMPT_TEMPLATE.format(
                        question=question,
                        answer=answer,
                        word_limit=word_limit,  # word_limit
                        # min_words = min_words,
                        # max_words = max_words
                    )

                    print(prompt)
                    print(
                        f"[行 {line_num}] 词数={word_count}, word上限={word_limit}, token数={origin_token_count}, token limit={token_limit}"
                    )
                    tokens_this_request = len(tokenizer.encode(prompt, add_special_tokens=False))
                    await asyncio.sleep(tokens_this_request / 2000.0)

                    # model = get_model()
                    response = await model.generate_content_async(prompt)
                    simplified = response.text.strip()

                    origin_token = len(tokenizer.encode(answer, add_special_tokens=False))
                    compressed_token = len(tokenizer.encode(simplified, add_special_tokens=False))
                    compression_ratio = (
                        round(compressed_token / origin_token, 4) if origin_token > 0 else 0.0
                    )

                    return {
                        "line_num": line_num,
                        "question": question,
                        "original_cot": answer,
                        "simplified_cot": simplified,
                        # "original_solution": solution,
                        "original_word_count": word_count,
                        "word_limit": word_limit,
                        "origin_token": origin_token,
                        "token_limit": token_limit,
                        # "origin_solution_count": origin_solution_count,
                        "compressed_token": compressed_token,
                        "compression_ratio": compression_ratio,
                    }

                except Exception as e:
                    err = str(e)
                    if "429" in err or "DNS" in err or "500" in err:
                        if retry == len(GEMINI_RETRY_DELAYS):
                            print(f"[行 {line_num}] 重试结束，返回 None")
                            return None
                        wait_time = GEMINI_RETRY_DELAYS[retry]
                        print(f"⚠️ 错误 {err[:80]}... → 等待 {wait_time}s 重试")
                        await asyncio.sleep(wait_time)
                    else:
                        print(f"❌ 未知错误: {err}")
                        return {"line_num": line_num, "error": err}

    process_sample.settings = prompt_settings(__name__, MODEL_NAME, PRUNE_RATIO, PROMPT_TEMPLATE)
    return process_sample


import os, json, time

BATCH_SIZE = 50


async def run(input_file, output_file, process_sample):
    check_prompt(output_file, process_sample.settings)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    semaphore = asyncio.Semaphore(CONCURRENT_REQUESTS)

    # 加载断点
    processed_lines = set()
    if os.path.exists(output_file):
        with open(output_file, "r", encoding="utf-8") as fout:
            for line in fout:
                try:
                    data = json.loads(line)
                    if "line_num" in data:
                        processed_lines.add(data["line_num"])
                except:
                    continue
        print(f"✅ 跳过已处理 {len(processed_lines)} 条")

    # 加载数据
    with open(input_file, "r", encoding="utf-8") as fin:
        all_lines = fin.readlines()

    to_process = [
        (i, json.loads(line.strip())) for i, line in enumerate(all_lines, 1) if i not in processed_lines
    ]
    print(f"🚀 需处理样本数: {len(to_process)}")

    start = time.time()
    with open(output_file, "a", encoding="utf-8") as fout:
        for i in range(0, len(to_process), BATCH_SIZE):
            batch = to_process[i : i + BATCH_SIZE]
            tasks = [
                process_sample(sample, line_num, tokenizer, semaphore) for line_num, sample in batch
            ]
            results = await asyncio.gather(*tasks)
            for res in results:
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
            print(f"✅ 已完成 {i + len(batch)}/{len(to_process)}")

    end = time.time()
    print(f"🎉 所有任务完成，用时 {end - start:.2f} 秒")
