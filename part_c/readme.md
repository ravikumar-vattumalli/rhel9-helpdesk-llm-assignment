# Assignment 1B – Part C: Inference Optimization & Production Metrics

**Domain:** Enterprise IT Helpdesk & Incident Resolution  
**Enterprise Variant:** V5  
**Target Model:** `Qwen/Qwen2.5-1.5B-Instruct`  
**Draft Model:** `Qwen/Qwen2.5-0.5B-Instruct`  
**Execution Environment:** Google Colab – NVIDIA Tesla T4 (~14.56 GB VRAM)

---

## 1. Overview & Objectives

This repository/package contains the experimental benchmarks, visual comparisons, and report for **Part C** of Assignment 1B. The objective is to evaluate inference optimization techniques and production economics for deploying an enterprise IT helpdesk language model on a Tesla T4 GPU.

The evaluation covers three experimental stages:
1. **Part C1 – Decoding Strategy Comparison:** Compares 7 decoding configurations across 3 enterprise IT helpdesk prompts (21 total runs) to measure latency, throughput, token count, and peak VRAM.
2. **Part C2 – Speculative Decoding:** Evaluates greedy speculative decoding (`Qwen2.5-1.5B-Instruct` target + `Qwen2.5-0.5B-Instruct` draft) against standard greedy decoding across 3 helpdesk prompts (max 150 tokens).
3. **Part C3 – 4-bit Quantization & Production Cost Analysis:** Compares **FP16 Baseline**, **4-bit NF4**, and **4-bit NF4 + Speculative Decoding** across 10 enterprise IT helpdesk prompts (150 generated tokens/prompt = 1,500 tokens per configuration).

---

## 2. Hardware & Software Configuration

| Component | Configuration |
| :--- | :--- |
| **Platform** | Google Colab |
| **GPU** | NVIDIA Tesla T4 |
| **Available GPU Memory** | ~14.56 GB |
| **Target Model** | `Qwen/Qwen2.5-1.5B-Instruct` |
| **Draft Model** | `Qwen/Qwen2.5-0.5B-Instruct` |
| **Baseline Precision** | `FP16` *(substituting for BF16; see note below)* |
| **Quantization Scheme** | 4-bit NormalFloat (`NF4`) via `bitsandbytes` |
| **NF4 Compute Dtype** | `torch.float16` (`FP16`) |
| **Configured GPU Hourly Rate** | ₹3.50 / hour |

> **Hardware Precision Note:** The NVIDIA Tesla T4 (Turing architecture, Compute Capability 7.5) does not support native `BF16` tensor core operations. Accordingly, `FP16` was used as the hardware-compatible baseline precision throughout all experiments.

---

## 3. Execution Instructions (Google Colab)

Follow these steps to reproduce the Part C benchmarks in Google Colab:

### Step 1: Configure Runtime
1. Open the Part C Jupyter Notebook (`.ipynb`) in **Google Colab**.
2. Navigate to **Runtime → Change runtime type**.
3. Select **Python 3** and set **Hardware accelerator** to **T4 GPU**, then click **Save**.

### Step 2: Install Required Dependencies
Ensure the required Hugging Face and quantization libraries are installed in the first cell of the notebook:
```bash
pip install -q torch transformers accelerate bitsandbytes pandas matplotlib
```

### Step 3: Verify GPU & Precision Environment
Run the environment check cell to confirm that the NVIDIA Tesla T4 is allocated and active:
```python
import torch
print("GPU:", torch.cuda.get_device_name(0))
print("Total VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
```

### Step 4: Run Experiments Sequentially
Execute the notebook cells in order (**Runtime → Run all**):
* **Cell Block C1:** Loads `Qwen2.5-1.5B-Instruct` in `FP16` and evaluates all 7 decoding strategies (`Greedy`, `Beam Search`, `Top-K`, `Top-P`, `Temperature 0.2`, `Temperature 0.7`, `Temperature 1.0`) across the 3 IT helpdesk prompts, exporting `c1_decoding_strategy_benchmark.csv`.
* **Cell Block C2:** Validates tokenizer vocabulary compatibility between `Qwen2.5-1.5B-Instruct` and `Qwen2.5-0.5B-Instruct`, runs greedy speculative decoding (`max_new_tokens=150`) across 3 prompts, and exports `c2_speculative_decoding_benchmark.csv`.
* **Cell Block C3:** Benchmarks 10 IT helpdesk prompts (`150` tokens each; `1,500` total tokens per setup) across `FP16`, `4-bit NF4`, and `4-bit NF4 + Speculative Decoding`, calculating throughput, peak VRAM (`torch.cuda.max_memory_allocated()`), and cost per 1M tokens, and generating the output CSVs and comparison charts.

### Step 5: Save Executed Outputs
Before downloading or submitting the `.ipynb` file, verify that all cell outputs are populated and saved (**File → Save**).

---

## 4. Key Experimental Results Summary

### Part C2: Speculative Decoding (3 Prompts, Greedy, Max 150 Tokens)
| Metric | Ordinary Greedy | Speculative Decoding | Delta |
| :--- | :---: | :---: | :---: |
| **Average Throughput** | `30.049 tok/s` | `14.089 tok/s` | `-53.11%` |

### Part C3: Production Benchmark Comparison (10 Prompts, 1,500 Total Tokens)
Cost per 1M tokens is calculated using:
$$\text{Cost per 1M tokens} = \left(\frac{1,000,000}{\text{Throughput}}\right) \div 3,600 \times ₹3.50$$

| Configuration | Peak VRAM | Throughput | Cost / 1M Tokens |
| :--- | :---: | :---: | :---: |
| **FP16 Baseline** | `2.891 GB` | `30.037 tok/s` | `₹32.367` |
| **4-bit NF4** | `1.094 GB` (`-62.16%`) | `11.571 tok/s` (`-61.48%`) | `₹84.026` (`+159.60%`) |
| **4-bit NF4 + Speculative Decoding** | `2.098 GB` (`-27.43%`) | `10.517 tok/s` (`-64.99%`) | `₹92.439` (`+185.60%`) |

### Key Takeaways
* **Highest Throughput & Lowest Cost:** `FP16 Baseline` delivered the fastest generation (`30.037 tok/s`) and lowest estimated inference cost (`₹32.367 / 1M tokens`) on the Tesla T4.
* **Lowest Memory Footprint:** `4-bit NF4` reduced peak VRAM by `62.16%` (down to `1.094 GB`), making it ideal for memory-constrained deployments despite dequantization throughput overhead.
* **Speculative Decoding Overhead:** Pairing `Qwen2.5-0.5B-Instruct` with `Qwen2.5-1.5B-Instruct` on the Tesla T4 did not yield a speedup because draft forward passes and verification overhead outweighed token acceptance gains at this model scale.

---

## 5. Submission Deliverables Manifest

1. Executed Part C Jupyter Notebook (`.ipynb`)
2. `c1_decoding_strategy_benchmark.csv` — Part C1 decoding strategy benchmark results
3. `c2_speculative_decoding_benchmark.csv` — Part C2 speculative decoding benchmark results
4. `c3_fp16_baseline_benchmark.csv` — Part C3 FP16 baseline benchmark results
5. `c3_nf4_benchmark.csv` — Part C3 4-bit NF4 benchmark results
6. `c3_nf4_speculative_decoding_benchmark.csv` — Part C3 4-bit NF4 + speculative decoding benchmark results
7. `final_production_comparison.csv` — Aggregated Part C3 comparison table
8. `c3_gpu_memory_comparison.png` — Part C3 peak GPU memory comparison chart
9. `c3_estimated_cost_comparison.png` — Part C3 estimated cost per 1M tokens comparison chart
10. `README.md` — Experiment documentation and execution guide