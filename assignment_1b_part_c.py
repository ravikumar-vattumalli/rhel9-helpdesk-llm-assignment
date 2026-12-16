

import torch
import time
import gc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU Memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3,
            2
        ),
        "GB"
    )

# Select the requested BF16 baseline when supported by the active GPU.
# Tesla T4 does not support BF16, so it correctly falls back to FP16.
if torch.cuda.is_available():
    if torch.cuda.is_bf16_supported():
        INFERENCE_DTYPE = torch.bfloat16
        BASELINE_LABEL = "BF16"
    else:
        INFERENCE_DTYPE = torch.float16
        BASELINE_LABEL = "FP16"
else:
    INFERENCE_DTYPE = torch.float32
    BASELINE_LABEL = "FP32 (CPU fallback)"

print("Selected baseline precision:", BASELINE_LABEL)
print("Selected torch dtype:", INFERENCE_DTYPE)

"""C1.2: Load the target model"""

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

if "base_model" not in globals():
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=INFERENCE_DTYPE,
        device_map="auto"
    )

base_model.eval()

print("Model loaded successfully!")
print("Model:", MODEL_ID)
print("Data type:", INFERENCE_DTYPE)

"""C1.3: Define the three fixed IT Helpdesk prompts"""

PROMPTS = [
    "A user cannot connect to the corporate VPN and receives Authentication failure. Provide a safe, step-by-step Tier-1 troubleshooting procedure.",

    "A user account is locked after repeated failed sign-in attempts. Explain the standard enterprise helpdesk workflow to investigate and resolve it.",

    "A Linux server reports 98% disk usage. Give a cautious troubleshooting procedure to identify large directories and escalate safely."
]

def create_prompt(question):
    """Build the same user-only prompt format required by Part A (no system prompt)."""
    messages = [{"role": "user", "content": question}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

"""C1.4: Create a generation and benchmarking function"""

def benchmark_generation(model, prompt, **generation_args):

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            pad_token_id=tokenizer.eos_token_id,
            **generation_args
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    generated_ids = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True
    )

    generated_tokens = len(generated_ids)

    generation_time = end_time - start_time

    throughput = (
        generated_tokens / generation_time
        if generation_time > 0 else 0
    )

    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**3)
        if torch.cuda.is_available() else np.nan
    )

    return {
        "answer": answer,
        "tokens": generated_tokens,
        "time_seconds": generation_time,
        "tokens_per_second": throughput,
        "peak_vram_gb": peak_vram
    }

"""C1.5: Implement all five decoding strategies"""

decoding_strategies = {

    "Greedy": {
        "do_sample": False,
        "num_beams": 1
    },

    "Beam Search": {
        "do_sample": False,
        "num_beams": 4
    },

    "Top-K": {
        "do_sample": True,
        "top_k": 50,
        "temperature": 0.7
    },

    "Top-P": {
        "do_sample": True,
        "top_p": 0.9,
        "top_k": 0,
        "temperature": 0.7
    },

    "Temperature 0.2": {
        "do_sample": True,
        "temperature": 0.2,
        "top_k": 0
    },

    "Temperature 0.7": {
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 0
    },

    "Temperature 1.0": {
        "do_sample": True,
        "temperature": 1.0,
        "top_k": 0
    }
}

"""C1.6: Run all strategies on three prompts"""

results = []

for prompt_id, question in enumerate(PROMPTS, start=1):

    prompt = create_prompt(question)

    for strategy, parameters in decoding_strategies.items():

        torch.manual_seed(42)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)

        output = benchmark_generation(
            base_model,
            prompt,
            **parameters
        )

        results.append({

            "Prompt": prompt_id,
            "Strategy": strategy,
            "Generated Answer": output["answer"],
            "Tokens": output["tokens"],
            "Generation Time": output["time_seconds"],
            "Throughput": output["tokens_per_second"],
            "Peak VRAM": output["peak_vram_gb"]

        })

        print("\nPrompt:", prompt_id)
        print("Strategy:", strategy)
        print("Generated Answer:")
        print(output["answer"])
        print("Generation Time:", round(output["time_seconds"], 3), "seconds")
        print("Throughput:", round(output["tokens_per_second"], 2), "tokens/sec")

"""C1.7: Create the comparison table"""

decoding_df = pd.DataFrame(results)

comparison_table = decoding_df[
    [
        "Prompt",
        "Strategy",
        "Tokens",
        "Generation Time",
        "Throughput",
        "Peak VRAM"
    ]
]

display(comparison_table)

"""C1.8: Save generated answers and results"""

decoding_df.to_csv(
    "Part_C1_Decoding_Results.csv",
    index=False
)

comparison_table.to_csv(
    "Part_C1_Comparison_Table.csv",
    index=False
)

print("C1 results saved successfully!")

"""C1.9: Visualize throughput"""

throughput_chart = (
    decoding_df.groupby("Strategy")["Throughput"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(11, 5))

throughput_chart.plot(kind="bar")

plt.title("Average Throughput – Decoding Strategies")
plt.xlabel("Decoding Strategy")
plt.ylabel("Tokens per Second")
plt.xticks(rotation=35)
plt.tight_layout()
plt.show()

"""PART C2 — Speculative Decoding

7. Step 1 – Load the draft model
"""

DRAFT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

draft_tokenizer = AutoTokenizer.from_pretrained(
    DRAFT_MODEL_ID
)

draft_model = AutoModelForCausalLM.from_pretrained(
    DRAFT_MODEL_ID,
    torch_dtype=INFERENCE_DTYPE,
    device_map="auto"
)

draft_model.eval()

print("Draft model loaded successfully!")
print("Draft model:", DRAFT_MODEL_ID)

"""8. Step 2 – Check tokenizer compatibility"""

same_vocab = (
    tokenizer.get_vocab()
    == draft_tokenizer.get_vocab()
)

print("Same tokenizer vocabulary:", same_vocab)

if not same_vocab:
    raise ValueError(
        "Use a compatible draft model with the same tokenizer vocabulary."
    )

"""9. Step 3 – Run speculative decoding"""

speculative_results = []

for prompt_id, question in enumerate(PROMPTS, start=1):

    prompt = create_prompt(question)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(base_model.device)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    try:

        with torch.inference_mode():

            outputs = base_model.generate(
                **inputs,
                assistant_model=draft_model,
                max_new_tokens=150,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time

        generated_ids = outputs[0][
            inputs["input_ids"].shape[1]:
        ]

        answer = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

        tokens = len(generated_ids)

        throughput = tokens / elapsed

        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024**3)
        )

        speculative_results.append({

            "Prompt": prompt_id,
            "Status": "Success",
            "Answer": answer,
            "Tokens": tokens,
            "Time": elapsed,
            "Throughput": throughput,
            "Peak VRAM": peak_vram

        })

    except Exception as error:

        speculative_results.append({

            "Prompt": prompt_id,
            "Status": str(error)[:300],
            "Answer": "",
            "Tokens": 0,
            "Time": np.nan,
            "Throughput": np.nan,
            "Peak VRAM": np.nan

        })

    gc.collect()
    torch.cuda.empty_cache()

speculative_df = pd.DataFrame(speculative_results)

display(speculative_df)

"""10. Step 4 – Compare ordinary and speculative decoding"""

greedy_df = decoding_df[
    decoding_df["Strategy"] == "Greedy"
].copy()

ordinary_speed = greedy_df["Throughput"].mean()

successful_spec = speculative_df[
    speculative_df["Status"] == "Success"
]

speculative_speed = successful_spec["Throughput"].mean()

if len(successful_spec) == len(PROMPTS):

    speed_improvement = (
        (speculative_speed - ordinary_speed)
        / ordinary_speed
    ) * 100

    print("Ordinary Throughput:", ordinary_speed)
    print("Speculative Throughput:", speculative_speed)
    print("Throughput Improvement:", speed_improvement, "%")

else:
    print("Speculative decoding did not complete all three prompts.")
    print("Do not calculate a full three-prompt speed comparison.")

"""11. Step 5 – Save speculative results"""

speculative_df.to_csv(
    "Part_C2_Speculative_Results.csv",
    index=False
)

print("Speculative decoding results saved!")

"""PART C3 — 4-bit Quantization & Production Cost

13. Step 1 – Define ten IT Helpdesk prompts
"""

TEN_PROMPTS = PROMPTS + [

    "A Windows workstation cannot resolve internal hostnames. What basic checks should the helpdesk perform?",

    "A user reports that a mapped network drive is unavailable after reconnecting to the office network. Give safe diagnostic steps.",

    "A server monitoring alert reports high CPU utilization. Outline an initial investigation and escalation procedure.",

    "A user cannot access a shared folder. What permissions and connectivity checks should be performed?",

    "A Linux service fails to start after a configuration change. Explain a safe troubleshooting workflow.",

    "A laptop is not receiving updates from the organization's endpoint management service. What should Tier-1 verify?",

    "An employee reports repeated MFA prompts. Provide a cautious helpdesk triage checklist."

]

print("Total domain prompts:", len(TEN_PROMPTS))

"""## 15. Step 3 — Release the C2 draft model before the selected-precision baseline

The C2 speculative-decoding benchmark needs both target and draft models. For a fair C3 selected-precision baseline memory measurement, release the draft model first. It is loaded again later for the 4-bit + speculative configuration.

"""

if "draft_model" in globals():
    del draft_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
print(f"Draft model released; measuring {BASELINE_LABEL} baseline with target model only.")

BEST_STRATEGY = "Greedy"

PRODUCTION_PARAMS = {
    "do_sample": False,
    "num_beams": 1
}

print("Selected production strategy:", BEST_STRATEGY)

"""15. Step 3 – Benchmark the selected-precision baseline"""

baseline_10_results = []

for prompt_id, question in enumerate(TEN_PROMPTS, start=1):

    prompt = create_prompt(question)

    result = benchmark_generation(
        base_model,
        prompt,
        **PRODUCTION_PARAMS
    )

    baseline_10_results.append({

        "Prompt": prompt_id,
        "Answer": result["answer"],
        "Tokens": result["tokens"],
        "Time": result["time_seconds"],
        "Throughput": result["tokens_per_second"],
        "Peak VRAM": result["peak_vram_gb"]

    })

baseline_10_df = pd.DataFrame(baseline_10_results)

display(baseline_10_df)

baseline_10_df.to_csv(
    f"Part_C3_{BASELINE_LABEL.replace(' ', '_')}_Baseline.csv",
    index=False
)

print(f"{BASELINE_LABEL} baseline benchmark completed!")

"""16. Step 4 – Configure 4-bit NF4 quantization"""

from transformers import BitsAndBytesConfig

nf4_config = BitsAndBytesConfig(

    load_in_4bit=True,

    bnb_4bit_quant_type="nf4",

    bnb_4bit_use_double_quant=True,

    bnb_4bit_compute_dtype=INFERENCE_DTYPE

)

"""17. Step 5 – Load the 4-bit model"""

del base_model

gc.collect()
torch.cuda.empty_cache()

# Commented out IPython magic to ensure Python compatibility.
# Install the supported 4-bit quantization dependency normally.
# If Colab requests a runtime restart after installation, restart and run all cells from the top.
# %pip -q install -U bitsandbytes

import bitsandbytes  # noqa: F401
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

nf4_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=INFERENCE_DTYPE  # T4-compatible compute dtype
)

quantized_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=nf4_config,
    device_map="auto"
)
quantized_model.eval()
print("4-bit NF4 model loaded successfully.")

"""18. Step 6 – Benchmark the 4-bit model on ten prompts"""

# Benchmark the 4-bit NF4 target model on the same ten fixed prompts.
# Reuse create_prompt() and benchmark_generation() defined above to keep prompt
# formatting, tokenization and timing logic identical across configurations.
quantized_results = []

for prompt_id, question in enumerate(TEN_PROMPTS, start=1):
    prompt = create_prompt(question)
    result = benchmark_generation(quantized_model, prompt, **PRODUCTION_PARAMS)
    quantized_results.append({
        "Prompt": prompt_id,
        "Answer": result["answer"],
        "Tokens": result["tokens"],
        "Time": result["time_seconds"],
        "Throughput": result["tokens_per_second"],
        "Peak VRAM": result["peak_vram_gb"]
    })

quantized_df = pd.DataFrame(quantized_results)
display(quantized_df)

# Save the completed benchmarking results safely
quantized_df.to_csv(
    "Part_C3_4bit_NF4_Results.csv",
    index=False
)

print("4-bit NF4 benchmarking completed!")

"""19. Step 7 – Calculate average throughput and peak VRAM"""

def calculate_metrics(df):
    total_tokens = df["Tokens"].sum()
    total_time = df["Time"].sum()
    throughput = total_tokens / total_time
    peak_vram = df["Peak VRAM"].max()
    return {
        "Total Tokens": total_tokens,
        "Total Time": total_time,
        "Throughput": throughput,
        "Peak VRAM": peak_vram
    }

# Calculate metrics using the loaded DataFrames
fp16_metrics = calculate_metrics(baseline_10_df)
nf4_metrics = calculate_metrics(quantized_df)

print(f"{BASELINE_LABEL} Metrics:")
print(fp16_metrics)

print("\n4-bit NF4 Metrics:")
print(nf4_metrics)

"""20. Step 8 – Benchmark 4-bit + speculative decoding"""

draft_model = AutoModelForCausalLM.from_pretrained(

    DRAFT_MODEL_ID,

    torch_dtype=INFERENCE_DTYPE,

    device_map="auto"

)

draft_model.eval()

print("Draft model loaded!")

quant_spec_results = []

for prompt_id, question in enumerate(TEN_PROMPTS, start=1):

    prompt = create_prompt(question)

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(quantized_model.device)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    try:

        with torch.inference_mode():

            outputs = quantized_model.generate(

                **inputs,

                assistant_model=draft_model,

                max_new_tokens=150,

                do_sample=False,

                pad_token_id=tokenizer.eos_token_id

            )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time

        generated_ids = outputs[0][
            inputs["input_ids"].shape[1]:
        ]

        answer = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

        tokens = len(generated_ids)

        throughput = tokens / elapsed

        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024**3)
        )

        quant_spec_results.append({

            "Prompt": prompt_id,
            "Status": "Success",
            "Answer": answer,
            "Tokens": tokens,
            "Time": elapsed,
            "Throughput": throughput,
            "Peak VRAM": peak_vram

        })

    except Exception as error:

        quant_spec_results.append({

            "Prompt": prompt_id,
            "Status": str(error)[:300],
            "Answer": "",
            "Tokens": 0,
            "Time": np.nan,
            "Throughput": np.nan,
            "Peak VRAM": np.nan

        })

    gc.collect()
    torch.cuda.empty_cache()

quant_spec_df = pd.DataFrame(quant_spec_results)

display(quant_spec_df)

quant_spec_df.to_csv(
    "Part_C3_4bit_Speculative_Results.csv",
    index=False
)

"""21. Step 9 – Calculate production cost"""

HOURLY_RATE = 3.50

def calculate_cost(throughput):

    if pd.isna(throughput) or throughput <= 0:
        return np.nan

    cost = (
        (1_000_000 / throughput)
        / 3600
    ) * HOURLY_RATE

    return cost

fp16_cost = calculate_cost(
    fp16_metrics["Throughput"]
)

nf4_cost = calculate_cost(
    nf4_metrics["Throughput"]
)

successful_spec = quant_spec_df[
    quant_spec_df["Status"] == "Success"
]

if (
    len(successful_spec) == 10
    and successful_spec["Time"].sum() > 0
):

    spec_tokens = successful_spec["Tokens"].sum()

    spec_time = successful_spec["Time"].sum()

    spec_throughput = spec_tokens / spec_time

    spec_peak_vram = successful_spec["Peak VRAM"].max()

    spec_cost = calculate_cost(spec_throughput)

else:

    spec_throughput = np.nan
    spec_peak_vram = np.nan
    spec_cost = np.nan

"""Step 10 – Final production comparison table"""

production_comparison = pd.DataFrame([

    {
        "Configuration": f"{BASELINE_LABEL} baseline",

        "Peak VRAM (GB)": fp16_metrics["Peak VRAM"],

        "Throughput (tok/s)": fp16_metrics["Throughput"],

        "Cost / 1M tokens (INR)": fp16_cost
    },

    {
        "Configuration": "4-bit NF4 quantized",

        "Peak VRAM (GB)": nf4_metrics["Peak VRAM"],

        "Throughput (tok/s)": nf4_metrics["Throughput"],

        "Cost / 1M tokens (INR)": nf4_cost
    },

    {
        "Configuration": "4-bit + Speculative Decoding",

        "Peak VRAM (GB)": spec_peak_vram,

        "Throughput (tok/s)": spec_throughput,

        "Cost / 1M tokens (INR)": spec_cost
    }

])

display(
    production_comparison.round(3)
)

production_comparison.to_csv(
    "Part_C3_Final_Production_Comparison.csv",
    index=False
)

print("Production comparison completed!")

"""22. Step 11 – Visualize production metrics

A. Throughput comparison
"""

plt.figure(figsize=(10, 5))

plt.bar(
    production_comparison["Configuration"],
    production_comparison["Throughput (tok/s)"]
)

plt.title("Production Throughput Comparison")

plt.xlabel("Model Configuration")

plt.ylabel("Tokens per Second")

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.show()

"""B. Peak VRAM comparison"""

plt.figure(figsize=(10, 5))

plt.bar(
    production_comparison["Configuration"],
    production_comparison["Peak VRAM (GB)"]
)

plt.title("Peak GPU Memory Comparison")

plt.xlabel("Model Configuration")

plt.ylabel("Peak VRAM (GB)")

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.show()

"""C. Cost comparison"""

plt.figure(figsize=(10, 5))

plt.bar(
    production_comparison["Configuration"],
    production_comparison["Cost / 1M tokens (INR)"]
)

plt.title("Cost per 1 Million Generated Tokens")

plt.xlabel("Model Configuration")

plt.ylabel("Cost (INR)")

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.show()

"""23. Step 12 – Calculate percentage improvements"""

vram_reduction = (
    (fp16_metrics["Peak VRAM"] - nf4_metrics["Peak VRAM"])
    / fp16_metrics["Peak VRAM"]
) * 100

throughput_change = (
    (nf4_metrics["Throughput"] - fp16_metrics["Throughput"])
    / fp16_metrics["Throughput"]
) * 100

cost_change = (
    (nf4_cost - fp16_cost) / fp16_cost
) * 100

print("VRAM Reduction:", round(vram_reduction, 2), "%")

print("Throughput Change:", round(throughput_change, 2), "%")

print("Cost Change:", round(cost_change, 2), "%")

del draft_model

gc.collect()
torch.cuda.empty_cache()

