import json
import random
import asyncio
import aiohttp
from math import ceil
import time 
import os 
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from tqdm import tqdm

# --- CONFIGURATION CONSTANTS ---
# PASTE YOUR GEMINI API KEY HERE
GEMINI_API_KEY_PLACEHOLDER = "AIzaSyBkGiCAUa5SxC_LJitoiV8X5bq1ikSH900" 

# Target number of examples for every class after augmentation.
TARGET_COUNT_PER_CLASS = 600 #after some testing, this is the max we can go with a free API key without charge using 2.5-falsh-preview
MAX_CONCURRENT_CALLS = 1 # Kept conservative to avoid rate limits
GEMINI_MODEL = "gemini-2.5-flash-preview-09-2025"
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key="

# Training Hyperparameters
MODEL_NAME = 'microsoft/deberta-v3-small'
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 5 # Increased to 5 for better convergence on clean data
LEARNING_RATE = 5e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- INITIAL DATASET ---
INITIAL_DATASET = {
    # HIGH-INTENT: Added "I want to purchase," "I want to subscribe," and "I want to pay"
    'Sales_&_High_importance': [
        'I need to talk to someone about opening a new enterprise account.', 
        'Urgent: I want to upgrade my plan immediately to the Platinum tier.', 
        'We need to discuss renewing our annual software licensing contract.',
        'I am interested in a partnership or API integration for our B2B platform.',
        'I want to purchase a custom software license right now.',
        'I want to subscribe to your premium package today.',
        'I want to subscribe for an annual subscription.',
        'I want to buy this product',
    ], 
    
    # Critical/Legal - Focus on financial fraud, software licensing, and data compliance
    'Legal_&_Fraud': [
        'Unauthorized charge on my card', 
        'Report a security vulnerability on your payment gateway', 
        'Someone accessed my account without permission', 
        'I suspect fraud on my account',
        'There is a breach of our licensing agreement.',
        'I have a compliance concern regarding data usage and GDPR.'
    ], 
    
    # Financial Movement - Core Banking/Fintech focus
    'Banking_Movement': [
        'I want to transfer money to another bank', 
        'How do I wire funds internationaly?', 
        'Deposit did not go through',
        'My ACH transfer is still pending after 48 hours.'
    ], 
    
    # Card & Payments - Core Fintech/E-commerce payment focus
    'Card_&_Payments': [
        'My card was declined', 
        'I need a replacement card', 
        'Activate my new credit card', 
        'Card payment failed',
        'I was double-charged for my recent e-commerce order.',
        'My subscription payment keeps getting rejected.'
    ], 
    
    # Account Management - Focus on software subscriptions, e-commerce orders, and user profiles
    'Account_Mgmt': [
        'Forgot my password', 
        'Change my email address', 
        'How to cancel my subscription', 
        'I need to update my shipping address on an existing e-commerce order.',
        'Can I get a copy of my last invoice?',
        'How to reset my two-factor authentication?'
    ], 
    
    # Product/Feature - Focus on software UI, APIs, and e-commerce app functionality
    'Product_Feature': [
        'Can we get dark mode for the platform?', 
        'Please add support for TypeScript in the SDK.', 
        'How does the new savings vault work?',
        'I have a question about the new AI algorithm for fraud detection.',
        'When will the next API version be released?',
        'How do I use the new filtering feature on the product page?'
    ], 
    
    # System/Tech - Focus on software bugs, platform outages, and e-commerce website errors
    'System_&_Tech': [
        'App crashing on login', 
        'API key expired error', 
        'I can\'t access the settings page', 
        'Website is giving 404 error',
        'The mobile app is freezing when I try to checkout.',
        'The entire platform seems to be down for all users.'
    ], 
    
    # General Inquiry - Low-urgency, broad operational questions
    'General_Inquiry': [
        'What are your business hours', 
        'What is your privacy policy?', 
        'Need general sales info', 
        'Contact phone number',
        'What is your policy on returns and refunds?',
        'Who is the account manager for my region?'
    ]
}

# --- 1. Synthetic Data Generation Logic ---

def create_api_payload(class_label: str, seed_examples: list) -> dict:
    selected_seeds = random.sample(seed_examples, min(3, len(seed_examples)))
    examples_context = "Like these examples: " + "; ".join(selected_seeds)
    
    system_prompt = (
        "You are a data generator for a e-commerce/Software company/banking/fintech customer support AI. "
        "Generate 20 distinct, realistic customer queries for the specific class provided. "
        "Return ONLY a raw JSON array of strings. No markdown, no code blocks."
    )
    user_prompt = (
        f"Class: '{class_label}'. {examples_context}. "
        "Generate 20 queries."
    )

    return {
        "contents": [{ "parts": [{ "text": user_prompt }] }],
        "systemInstruction": { "parts": [{ "text": system_prompt }] },
        "generationConfig": {
            "responseMimeType": "application/json"
        }
    }

async def fetch_synthetic_data(session: aiohttp.ClientSession, api_key: str, class_label: str, seed_examples: list, retries: int = 5):
    payload = create_api_payload(class_label, seed_examples)
    full_api_url = GEMINI_API_URL + api_key
    
    for attempt in range(retries):
        try:
            async with session.post(full_api_url, json=payload, headers={'Content-Type': 'application/json'}) as response:
                
                # --- NEW DEBUGGING CODE: Check for non-200 status ---
                if response.status != 200:
                    error_text = await response.text()
                    print(f"\n[API ERROR - {class_label}, Attempt {attempt+1}] Status {response.status}. Response Body: {error_text[:200]}...")
                    await asyncio.sleep(2 ** attempt)
                    continue
                # --- END NEW DEBUGGING CODE ---

                result = await response.json()
                json_text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text')
                
                # Cleanup potential markdown formatting if the model disobeys
                json_text = json_text.replace("```json", "").replace("```", "").strip()
                
                if json_text:
                    return class_label, json.loads(json_text)
                
        except Exception as e:
            # --- NEW DEBUGGING CODE: Check for parsing/network errors ---
            print(f"\n[PARSING/NETWORK ERROR - {class_label}, Attempt {attempt+1}] Exception: {e}")
            # --- END NEW DEBUGGING CODE ---
            await asyncio.sleep(2 ** attempt)
        finally:
            # --- CRITICAL: MANDATORY 1-SECOND DELAY ---
            # Wait for 1 second between every API request to respect the quota limit.
            await asyncio.sleep(1)
    
    return class_label, []

async def augment_data(dataset: dict, api_key: str) -> dict:
    print(f"--- 1. Generating Synthetic Data with Gemini ---")
    current_dataset = dataset.copy()
    augmentation_tasks_params = []
    
    for cls, data in current_dataset.items():
        count = len(data)
        needed = TARGET_COUNT_PER_CLASS - count
        num_batches = ceil(needed / 20)
        
        if num_batches > 0:
            for _ in range(int(num_batches)):
                augmentation_tasks_params.append((cls, list(data)))
    
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_CALLS)
    
    async def throttled_fetch(cls_label, seed_examples):
        async with semaphore:
            return await fetch_synthetic_data(session, api_key, cls_label, seed_examples)

    async with aiohttp.ClientSession() as session:
        tasks = [throttled_fetch(cls, seeds) for cls, seeds in augmentation_tasks_params]
        
        # simple progress bar
        results = []
        for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Fetching batches"):
            results.append(await f)

    success_count = 0
    for result in results:
        if isinstance(result, tuple) and len(result) == 2:
            cls_label, data = result
            if isinstance(data, list) and len(data) > 0:
                current_dataset[cls_label].extend(data)
                success_count += 1
            
    print(f"\nAugmentation complete. Total queries: {sum(len(v) for v in current_dataset.values())}")
    return current_dataset

# --- 2. PyTorch Dataset & Model Definitions ---

class QueryDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class ClassificationBERT(nn.Module):
    def __init__(self, n_classes, dropout_rate=0.1):
        super(ClassificationBERT, self).__init__()
        self.model = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.model.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]
        pooled_output = self.dropout(pooled_output)
        return self.classifier(pooled_output)

# --- 3. Actual Training Function ---

def train_real_model(dataset_dict):
    print(f"\n--- 2. Preparing Data for DeBERTa Training ---")
    
    # Flatten dataset
    texts = []
    labels = []
    class_names = list(dataset_dict.keys())
    label_map = {name: i for i, name in enumerate(class_names)}
    
    for cls_name, queries in dataset_dict.items():
        for q in queries:
            texts.append(q)
            labels.append(label_map[cls_name])
            
    # Split
    df = pd.DataFrame({'text': texts, 'label': labels})
    train_df, val_df = train_test_split(df, test_size=0.15, stratify=df['label'], random_state=42)
    
    print(f"Training Samples: {len(train_df)} | Validation Samples: {len(val_df)}")
    
    # Tokenizer & Dataloaders
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    train_dataset = QueryDataset(train_df.text.to_numpy(), train_df.label.to_numpy(), tokenizer, MAX_LEN)
    val_dataset = QueryDataset(val_df.text.to_numpy(), val_df.label.to_numpy(), tokenizer, MAX_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Model Setup
    model = ClassificationBERT(len(class_names))
    model = model.to(DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    criterion = nn.CrossEntropyLoss()
    
    print(f"\n--- 3. Starting Training on {DEVICE} ---")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for d in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            input_ids = d["input_ids"].to(DEVICE)
            attention_mask = d["attention_mask"].to(DEVICE)
            targets = d["labels"].to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs, targets)
            
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Train Loss: {avg_loss:.4f}")
        
        # Validation
        model.eval()
        val_preds = []
        val_true = []
        with torch.no_grad():
            for d in val_loader:
                input_ids = d["input_ids"].to(DEVICE)
                attention_mask = d["attention_mask"].to(DEVICE)
                targets = d["labels"].to(DEVICE)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                _, preds = torch.max(outputs, dim=1)
                
                val_preds.extend(preds.cpu().tolist())
                val_true.extend(targets.cpu().tolist())
        
        val_acc = accuracy_score(val_true, val_preds)
        print(f"Epoch {epoch+1} Validation Accuracy: {val_acc:.4f}")

    # Save Model
    print("\n--- 4. Saving Model ---")
    torch.save(model.state_dict(), './8_class_deberta_model.bin')
    print("Model saved successfully to ./8_class_deberta_model.bin")
    
    # Print Report
    print(classification_report(val_true, val_preds, target_names=class_names))

# --- Main Execution ---

async def main():
    api_key = os.environ.get('GEMINI_API_KEY', '')
    if not api_key:
        api_key = GEMINI_API_KEY_PLACEHOLDER
    
    if api_key == "YOUR_API_KEY_HERE":
        print("ERROR: Please set your Gemini API Key in the script.")
        return

    # 1. Augment Data
    augmented_dataset = await augment_data(INITIAL_DATASET, api_key)
    
    # 2. Train Real Model
    train_real_model(augmented_dataset)

if __name__ == '__main__':
    asyncio.run(main())