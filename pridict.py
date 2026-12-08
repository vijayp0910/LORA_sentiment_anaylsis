import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

CONFIG = {
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "class_names": ["negative", "neutral", "positive"]
}

PROMPT = """Classify the sentiment: negative, neutral, or positive.

Text: {text}

Sentiment:"""

def load_models():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        CONFIG["model_name"],
        quantization_config=bnb_config,
        device_map="auto"
    )
    adapter_path = "lora_adapter"
    if os.path.isdir(adapter_path) and os.path.isfile(os.path.join(adapter_path, "adapter_config.json")):
        lora_model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        print("LoRA adapter not found; using the base model for both columns.")
        lora_model = base_model
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return base_model, lora_model, tokenizer

def predict(model, tokenizer, text):
    prompt = PROMPT.format(text=text)
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, 
                      truncation=True, max_length=128).to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=5, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    decoded = tokenizer.decode(outputs[0, inputs.input_ids.shape[1]:], 
                              skip_special_tokens=True).strip().lower()
    for i, cls in enumerate(CONFIG["class_names"]):
        if cls in decoded:
            return cls
    return "neutral"

def main():
    print("Loading models...")
    base_model, lora_model, tokenizer = load_models()
    
    test_texts = [
        "This product is waste of money",
        "It's okay",
        "Amazing quality"
    ]
    
    print("\n=== COMPARISON ===\n")
    for text in test_texts:
        base_pred = predict(base_model, tokenizer, text)
        lora_pred = predict(lora_model, tokenizer, text)
        print(f"Text: {text}")
        print(f"Base: {base_pred}")
        print(f"LoRA: {lora_pred}")
        print("-" * 50)

if __name__ == "__main__":
    main()