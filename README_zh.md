# CoT 压缩与蒸馏

**When Compression Helps and When It Hurts: Condition-Aware Analysis of Chain-of-Thought Distillation** · EMNLP 2026

[English](README.md) · [论文](docs/paper.pdf) · [海报](docs/poster.pdf) · [引用](CITATION.bib)

本项目把实验代码整理为两个独立模块。使用 Python 3.10+，从仓库根目录运行，或把整个 [cotcompress](cotcompress/) 复制到脚本旁边，无需安装本项目。

| 模块 | 实现 | 入口 |
| --- | --- | --- |
| [Extraction](cotcompress/extraction/) | 按模型评分抽取原文中的词组或步骤 | [评分与处理](cotcompress/extraction/scorers.py) · [分词和预算](cotcompress/extraction/words.py) · [步骤筛选](cotcompress/extraction/selection.py) |
| [Summary](cotcompress/summary/) | 用原始提示词约束改写程度和目标词数 | [模板](cotcompress/summary/prompts/) · [Short](cotcompress/summary/short.py) · [Long](cotcompress/summary/long.py) · [Free](cotcompress/summary/short_free.py) · [GPT](cotcompress/summary/short_gpt.py) |

## 两个离线示例

```bash
python -m examples.extraction_demo
python -m examples.summary_demo --level se
```

### Extraction

抽取脚本的 `prune_ratio` 表示**删除比例**。例如，目标保留 70% 时传入 0.3。

```python
from cotcompress import Extractor

question = "What is the area of a 3 by 4 rectangle?"
cot = "Use width times length.\n\nCheck again.\n\n3 × 4 = 12."
extractor = Extractor("random", granularity="step", random_seed=42)
print(extractor.compress(question, cot, prune_ratio=0.3))
```

- [Entropy 和 NLL](cotcompress/extraction/causal.py) 对齐预测分布与下一词元，按词元中心位置归步，使用算术平均分。
- [LLMLingua-2](cotcompress/extraction/llmlingua2.py) 对原文分窗并聚合同一位置的保留概率。
- [Step 选择](cotcompress/extraction/selection.py) 在未保护步骤上计算百分位阈值。Entropy、NLL 和 LLMLingua-2 默认只额外保留末步。
- [Token 选择](cotcompress/extraction/words.py) 按未保护词元计算删除预算，整词补回，并沿用原数学符号保护、数字保护和强制词规则。
- [Attention](cotcompress/extraction/attention.py) 保留原始窗口评分代码。发布版为短提示补齐了 `</think>`，并修正了插入块后第一个 token 的坐标。详见[实现说明](docs/methods.md)。

#### 首步和末步可以分别控制

```python
extractor = Extractor("random", granularity="step", random_seed=42,
                      keep_first=True, keep_last=False)
print(extractor.compress(question, cot, prune_ratio=0.8))
```

`True` 表示强制保留，`False` 表示仍可按分数、保护规则或随机抽样入选。省略时沿用各方法的原规则。Attention 从两步起默认保留首尾，Random 从三步起默认保留首尾。开关只在 `granularity="step"` 下生效。命令行可组合 `--keep-first`、`--no-keep-first`、`--keep-last`、`--no-keep-last`。

**比例边界**　建议使用实验中的 `0.1 / 0.3 / 0.5`。原百分位公式为 `100 × prune_ratio + 1`。step 模式下传 0 仍可能删步。token 模式的整词选择在 0 时全部保留。存在未保护候选时，比例超过 0.99 可能让百分位超过 100，批处理可能跳过该样本。需要原文时直接使用输入。

### Summary

原始固定预算公式为 `max(15, int(word_count * ratio))`，这里的比例表示**保留比例**。以下入口使用原模板集合中的 [Strong](cotcompress/summary/prompts/sp.txt)、[Medium](cotcompress/summary/prompts/se.txt)、[Light](cotcompress/summary/prompts/sf.txt) 和 [None](cotcompress/summary/prompts/fr.txt)。Medium 允许合并相邻步骤。

```python
from cotcompress import make_prompt, summarize

print(make_prompt(question, cot, level="se", retain_ratio=0.7))

def rewrite_with(generate):
    return summarize(question, cot, level="se", retain_ratio=0.7, generate=generate)
```

四份运行脚本各自使用原文件中生效的模板与参数。模型返回的答案和词数行保留。详见[调用示例](docs/modules.md)、[数据格式与批处理](docs/data.md)、[依赖](docs/installation.md)及[核验范围](docs/validation.md)。

#### 批处理与补跑

先用 `python -m cotcompress rewrite --script short --input examples/toy.jsonl --dry-run` 预览。正式运行时将 `--dry-run` 换成 `--output outputs/short.jsonl`。在运行环境设置 `GEMINI_API_KEY` 或 `OPENAI_API_KEY`，示例见 [.env.example](.env.example)。请勿将真实密钥写进仓库。

每份模板[单独存放](cotcompress/summary/prompts/)。批处理会在输出旁保存 `short.jsonl.prompt.json`，包含未填入样本的模板原文、SHA-256、脚本名、模型名和比例。续跑时会核对这份记录。配置不同或旧结果缺少记录时，请另用新文件。输入内容或行序变化也请另用新文件，程序按行号续跑。

Gemini 遇到 429、DNS 或 500 错误最多尝试 3 次，两次等待分别为 60 秒和 120 秒。耗尽后返回 `None`，文件中写作 `null`。这类行没有行号，下次运行可能再次尝试。带 `line_num` 的错误记录仍会跳过。使用结果前请核对有效样本数。

## 下游实验

[三份 LoRA 训练配置](configs/train/) · [评测配置](configs/eval/) · [评测说明](docs/evaluation.md)。仓库不含处理后的训练集和模型权重。

## 致谢

感谢 [LLMLingua](https://github.com/microsoft/LLMLingua) 和 [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) 的贡献者，以及数据集和模型的作者。我们的测评代码改编自 [AStar-Thought](https://github.com/AI9Stars/AStar-Thought)。其测评框架沿用了 [SkyThought](https://github.com/NovaSky-AI/SkyThought) 的工作，数学答案解析借鉴了 [Qwen2.5-Math](https://github.com/QwenLM/Qwen2.5-Math)。感谢这些项目的开发者。
