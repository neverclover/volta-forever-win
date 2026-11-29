"""HuggingFace Transformers 5.x + Qwen2.5-0.5B-Instruct BF16 & FP16 test on Windows Tesla V100."""
import time
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in one concise sentence what CUDA is:"

print(f"PyTorch: {torch.__version__}, Transformers: {transformers.__version__}, Cap: {torch.cuda.get_device_capability()}")
print(f"Loading tokenizer & CPU FP32 reference for {MODEL_ID}...")
tok = AutoTokenizer.from_pretrained(MODEL_ID)
inputs_cpu = tok(PROMPT, return_tensors="pt")

t0 = time.perf_counter()
model_cpu = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
model_cpu.eval()
with torch.no_grad():
    out_cpu = model_cpu.generate(**inputs_cpu, max_new_tokens=32, do_sample=False)
    logits_cpu = model_cpu(**inputs_cpu).logits[:, -1, :]
text_cpu = tok.decode(out_cpu[0], skip_special_tokens=True)
print(f"[REF] CPU FP32 ({time.perf_counter()-t0:.2f}s): {text_cpu!r}")
del model_cpu

for label, dtype in [("BF16 (emulated on V100)", torch.bfloat16), ("FP16 (native Tensor Core)", torch.float16)]:
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to("cuda")
    model.eval()
    inputs = {k: v.to("cuda") for k, v in inputs_cpu.items()}

    with torch.no_grad():
        logits_gpu = model(**inputs).logits[:, -1, :].float().cpu()
        top1_match = logits_gpu.argmax(-1).item() == logits_cpu.argmax(-1).item()
        cos_sim = torch.nn.functional.cosine_similarity(logits_gpu, logits_cpu, dim=-1).item()

        # Warmup 4 tokens, then time 64 generated tokens
        _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
        torch.cuda.synchronize()
        t_gen = time.perf_counter()
        out_gpu = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_gen

    new_tokens = out_gpu.shape[1] - inputs["input_ids"].shape[1]
    tps = new_tokens / dt
    text_gpu = tok.decode(out_gpu[0][: out_cpu.shape[1]], skip_special_tokens=True)
    print(f"[PASS] {label}: top1_match={top1_match}, logit_cos={cos_sim:.6f}, {new_tokens} tok in {dt:.2f}s = {tps:.1f} tok/s")
    print(f"       output: {text_gpu!r}")
    assert cos_sim > 0.995, f"cosine similarity too low: {cos_sim}"
    del model
    torch.cuda.empty_cache()

print("ALL TRANSFORMERS TESTS PASSED")
