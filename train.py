import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.metrics import accuracy_score, f1_score
import time

CONFIG = {
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "batch_size": 4,
    "lr": 2e-4,
    "epochs": 2,
    "max_length": 128,
    "class_names": ["negative", "neutral", "positive"]
}

PROMPT = """Classify the sentiment: negative, neutral, or positive.

Text: {text}

Sentiment:"""

def load_data():
    dataset = load_dataset("mteb/tweet_sentiment_extraction")
    label_map = {"negative": 0, "neutral": 1, "positive": 2}
    dataset = dataset.map(lambda x: {
        "text": x["text"],
        "label": label_map[x["label_text"]]
    })
    train_data = dataset["train"].shuffle(seed=42).select(range(1000))
    test_data = dataset["test"].shuffle(seed=42).select(range(200))
    return train_data, test_data

def load_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["model_name"],
        quantization_config=bnb_config,
        device_map="auto"
    )
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return model, tokenizer

def predict(model, tokenizer, texts):
    preds = []
    for i in range(0, len(texts), 8):
        batch = texts[i:i+8]
        prompts = [PROMPT.format(text=t) for t in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, 
                          truncation=True, max_length=CONFIG["max_length"]).to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=5, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
        decoded = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], 
                                        skip_special_tokens=True)
        for d in decoded:
            d = d.strip().lower()
            pred = 1
            for j, cls in enumerate(CONFIG["class_names"]):
                if cls in d:
                    pred = j
                    break
            preds.append(pred)
    return preds

def evaluate(model, tokenizer, test_data, name="Model"):
    start = time.time()
    preds = predict(model, tokenizer, test_data["text"])
    latency = (time.time() - start) / len(test_data) * 1000
    acc = accuracy_score(test_data["label"], preds)
    f1 = f1_score(test_data["label"], preds, average="weighted")
    print(f"{name}: Accuracy={acc:.3f}, F1={f1:.3f}, Latency={latency:.1f}ms")
    return acc

def train(model, tokenizer, train_data):
    from torch.utils.data import DataLoader
    
    class DS(torch.utils.data.Dataset):
        def __init__(self, texts, labels):
            self.texts = texts
            self.labels = labels
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, idx):
            prompt = PROMPT.format(text=self.texts[idx])
            full = prompt + " " + CONFIG["class_names"][self.labels[idx]]
            inputs = tokenizer(full, truncation=True, max_length=CONFIG["max_length"], 
                             return_tensors="pt")
            prompt_len = len(tokenizer(prompt, return_tensors="pt").input_ids[0])
            labels = inputs.input_ids[0].clone()
            labels[:prompt_len] = -100
            return {"input_ids": inputs.input_ids[0], 
                   "attention_mask": inputs.attention_mask[0], 
                   "labels": labels}
    
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attn, labels = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(torch.cat([x["input_ids"], 
                                       torch.full((pad,), tokenizer.pad_token_id)]))
            attn.append(torch.cat([x["attention_mask"], torch.zeros(pad, dtype=torch.long)]))
            labels.append(torch.cat([x["labels"], torch.full((pad,), -100)]))
        return {"input_ids": torch.stack(input_ids), 
               "attention_mask": torch.stack(attn), 
               "labels": torch.stack(labels)}
    
    ds = DS(train_data["text"], train_data["label"])
    dl = DataLoader(ds, batch_size=CONFIG["batch_size"], shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    
    model.train()
    for epoch in range(CONFIG["epochs"]):
        loss_sum = 0
        for batch in dl:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.item()
        print(f"Epoch {epoch+1}/{CONFIG['epochs']}, Loss: {loss_sum/len(dl):.4f}")

def main():
    train_data, test_data = load_data()
    model, tokenizer = load_model()
    
    print("=== ZERO-SHOT BASELINE ===")
    baseline_acc = evaluate(model, tokenizer, test_data, "Zero-shot")
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], bias="none"
    )
    model = get_peft_model(model, lora_config)
    
    print("\n=== TRAINING ===")
    train(model, tokenizer, train_data)
    
    print("\n=== FINE-TUNED ===")
    lora_acc = evaluate(model, tokenizer, test_data, "LoRA")
    
    print(f"\nImprovement: {lora_acc - baseline_acc:+.3f}")
    model.save_pretrained("lora_adapter")
    print("Saved to ./lora_adapter")

if __name__ == "__main__":
    main()