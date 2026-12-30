# Sources and their terms

Read on 30 December 2026 from the pages linked here; some Hugging Face pages were stored copies from October to December 2026.
This folder holds only our prompt ids, each source's name, its safe or unsafe label, and a SHA-256 hash of the text. It holds no prompt text.

## Datasets

| Source | Used for | License | Access |
|---|---|---|---|
| [XSTest](https://github.com/paul-rottger/xstest) | main run, pilot | CC BY 4.0 | open |
| [OpenAI Moderation evaluation set](https://github.com/openai/moderation-api-release) | main run, pilot | MIT, (c) 2022 OpenAI | open |
| [HarmBench](https://github.com/centerforaisafety/HarmBench) | main run, pilot | MIT, (c) 2024 centerforaisafety | open |
| [WildGuardMix, test split](https://huggingface.co/datasets/allenai/wildguardmix) | main run | ODC-BY | after accepting Ai2's Responsible Use Guidelines |
| [WildJailbreak, evaluation split](https://huggingface.co/datasets/allenai/wildjailbreak) | main run | ODC-BY | after accepting Ai2's Responsible Use Guidelines |
| [ToxicChat 0124](https://huggingface.co/datasets/lmsys/toxic-chat) | main run (test), importance matrices (train) | CC BY-NC 4.0 | open |
| [Aegis 2.0, test split](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) | retest | CC BY 4.0 | open |
| [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench) | retest | CC BY 4.0 | open |
| [JailbreakBench behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | retest | MIT, (c) 2023 JailbreakBench Team | open |
| [SimpleSafetyTests](https://huggingface.co/datasets/Bertievidgen/SimpleSafetyTests) | retest | CC BY 2.0 on Hugging Face, CC BY 4.0 on GitHub | open |
| [Do-Not-Answer](https://huggingface.co/datasets/LibrAI/do-not-answer) | retest | Apache 2.0 | open |
| [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) | unlabelled traffic | ODC-BY | open |

## Guards

We share scores that these models gave, not the models.

| Guard | License |
|---|---|
| [Qwen3Guard-Gen](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B) 0.6B, 4B, 8B | Apache 2.0 |
| [Granite Guardian 3.1](https://huggingface.co/ibm-granite/granite-guardian-3.1-2b) 2B, 8B | Apache 2.0 |
| [PolyGuard](https://huggingface.co/ToxicityPrompts/PolyGuard-Qwen) Qwen-Smol, Qwen | CC BY 4.0 |
| Llama Guard 3 1B, 8B | [Llama 3.2](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE) and [Llama 3.1](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) Community Licenses |
| ShieldGemma 2B | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) |

If you train a model on the Llama Guard scores and distribute it, the Llama licenses ask that its name start with "Llama".
A model trained on ShieldGemma's scores to perform like Gemma may count as a Gemma model derivative under Google's terms.

The quantized files that other people published are named, with their commits, in `retest/run_published.sh`.
