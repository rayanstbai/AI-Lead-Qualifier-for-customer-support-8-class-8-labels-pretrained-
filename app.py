import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoConfig
import numpy as np
import time

# --- 1. CONFIGURATION AND ARCHITECTURE ---
# Attempt to use CUDA if available, otherwise fallback to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = 'microsoft/deberta-v3-small' 
MAX_LEN = 128

# Set the correct model path to match the trained file
MODEL_PATH = './8_class_deberta_model.bin' 

# Final 8-Class Mapping (Matches training)
EIGHT_CLASS_NAMES = [
    'Sales_&_High_importance', 'Legal_&_Fraud', 'Banking_Movement', 'Card_&_Payments', 
    'Account_Mgmt', 'Product_Feature', 'System_&_Tech', 'General_Inquiry'
]
LABEL_MAP = {name: i for i, name in enumerate(EIGHT_CLASS_NAMES)}

# Lead Score Assignment Function
def assign_lead_score(triage_class):
    if triage_class == 'Sales_&_High_importance': return 95      
    if triage_class == 'Legal_&_Fraud': return 90        
    if triage_class in ['Banking_Movement', 'Card_&_Payments']: return 70 
    if triage_class in ['Account_Mgmt', 'Product_Feature', 'System_&_Tech']: return 50    
    return 10

# Final Single-Task Model Architecture
class ClassificationBERT(nn.Module):
    def __init__(self, n_classes, dropout_rate=0.1):
        super(ClassificationBERT, self).__init__()
        try:
            # Load the pre-trained DeBERTa base model
            self.model = AutoModel.from_pretrained(MODEL_NAME)
        except Exception as e:
            # We catch the error but don't stop execution immediately
            st.error(f"Error loading base model: {e}")
            self.model = None 

        config = AutoConfig.from_pretrained(MODEL_NAME)
        hidden_size = config.hidden_size
        
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_size, n_classes) 

    def forward(self, input_ids, attention_mask):
        if self.model is None:
            raise RuntimeError("Base Model failed to initialize.")
            
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]
        
        pooled_output = self.dropout(pooled_output)
        return self.classifier(pooled_output)

# --- 2. MODEL AND TOKENIZER LOADING ---

@st.cache_resource
def load_tokenizer():
    # Use the appropriate tokenizer for DeBERTa-v3
    return AutoTokenizer.from_pretrained(MODEL_NAME)

@st.cache_resource
def load_model():
    NUM_CLASSIFICATION_LABELS = len(LABEL_MAP)
    # Initialize the architecture
    model = ClassificationBERT(n_classes=NUM_CLASSIFICATION_LABELS)
    
    try:
        # Load state dict and map it to the determined device
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        
        # NOTE: If we were loading the model from a different training script, 
        # we might need to include the key-mapping logic here. 
        # For simplicity, we assume the keys now match the ClassificationBERT class.
        
        model.load_state_dict(state_dict, strict=True)
        model = model.to(DEVICE).eval()
        st.success(f"Model loaded successfully on {DEVICE}! (Using {MODEL_NAME})")
        return model
    except FileNotFoundError:
        st.error(f"Error: Model file not found at '{MODEL_PATH}'. Please ensure the model exists and the file name is correct.")
        return None
    except Exception as e:
        # Catch OOM during model load, which is likely when loading the weights
        st.error(f"Error loading model state or moving to device: {e}")
        return None

# Load resources once
tokenizer = load_tokenizer()
model = load_model()

# --- 3. PREDICTION FUNCTION ---

def predict_triage_class(text, model, tokenizer):
    if model is None:
        return "MODEL ERROR (See sidebar/errors)", 0, 0, 0.0
        
    encoding = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt',
    )
    
    input_ids = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)
    
    with torch.no_grad():
        start_time = time.time()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        prediction_time = time.time() - start_time
        
        probabilities = F.softmax(outputs, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)
        
    predicted_id = prediction.item()
    
    id_to_label = {v: k for k, v in LABEL_MAP.items()}
    triage_class = id_to_label.get(predicted_id, "Unknown Class")
    
    lead_score = assign_lead_score(triage_class)
    
    return triage_class, lead_score, prediction_time, confidence.item()

# --- 4. STREAMLIT UI LAYOUT ---

st.set_page_config(
    page_title="BERT 8-Class Lead Triage System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better contrast in both dark and light mode
st.markdown("""
    <style>
    .big-font {
        font-size: 30px !important;
        font-weight: bold;
    }
    /* Adjusted colors for better contrast in dark mode */
    .high-priority {
        color: #FF6347; /* Bright Tomato Red */
        font-weight: 700;
    }
    .medium-priority {
        color: #FFD700; /* Bright Gold Yellow */
        font-weight: 700;
    }
    .low-priority {
        color: #3CB371; /* Medium Sea Green */
        font-weight: 700;
    }
    /* Ensure text area is readable */
    textarea {
        background-color: #262730 !important; /* Slightly lighter than dark theme background for contrast */
        border: 1px solid #444;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📞 AI Lead Qualifier (8-Class DeBERTa)")
st.caption("Model uses DeBERTa, AI-Clustered data, and 6 epochs for robust classification. For the industries: e-commerce/Software company/banking/fintech")

# Input Area
st.subheader("Enter Customer Query")
query_text = st.text_area(
    "Query:", 
    "I need to speak to someone right now about a massive breach of contract. This is extremely time sensitive and illegal.",
    height=150,
    key="user_query"
)

# Process Button
if st.button("Process Query for Triage", type="primary"):
    if not model:
        st.warning("Model not loaded. Cannot process query.")
    elif not query_text.strip():
        st.warning("Please enter a query to process.")
    else:
        # Perform prediction
        triage_class, lead_score, pred_time, confidence = predict_triage_class(query_text, model, tokenizer)
        
        # Determine score styling and priority label
        if lead_score >= 90:
            score_style = "high-priority"
            priority_label = "🔥 CRITICAL (P0)"
        elif lead_score >= 70:
            score_style = "medium-priority"
            priority_label = "⚠️ HIGH (P1)"
        elif lead_score >= 50:
            score_style = "medium-priority"
            priority_label = "🟡 MEDIUM (P2)"
        else:
            score_style = "low-priority"
            priority_label = "🟢 LOW (P3)"
            
        st.divider()
        
        # Display Results
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            st.markdown("### 🏷️ Predicted Triage Class")
            st.metric(
                label="Class Name", 
                value=triage_class, 
                delta=f"Priority: {priority_label}"
            )
            
        with col2:
            st.markdown("### 💯 Assigned Lead Score")
            st.markdown(f'<p class="big-font {score_style}">{lead_score}</p>', unsafe_allow_html=True)
        
        with col3:
            st.markdown("### 🔎 Model Confidence")
            st.metric(
                label="Confidence Score", 
                value=f"{confidence*100:.2f}%", 
                delta=f"Prediction Time: {pred_time:.4f}s"
            )

        # Display Triage Path Recommendation
        st.subheader("Suggested Triage Action")
        if triage_class == 'Sales_&_High_importance': 
            st.info("**Action:** Route immediately to the **SQL Account Executive** team. This includes all high-value sales and strategic inquiries.", icon="🚨")
        elif triage_class == 'Legal_&_Fraud':
            st.info("**Action:** Route to **Legal/Compliance/Fraud** desk. Do not respond without internal expertise review.", icon="⚖️")
        elif triage_class in ['Banking_Movement', 'Card_&_Payments']:
            st.info("**Action:** Route to Tier 1 **Financial Operations** team. High value but routine transaction queries.", icon="💰")
        elif triage_class == 'System_&_Tech':
            st.info("**Action:** Route to **Technical Troubleshooting** team. Focus on bugs, errors, and system issues (P2).", icon="⚙️")
        elif triage_class in ['Account_Mgmt', 'Product_Feature']:
            st.info("**Action:** Route to Tier 1 **General Account Support** or Self-Service Portal. Routine queries.", icon="👤")
        else:
            st.info("**Action:** Route to **General Information Queue** or FAQ Chatbot. Low urgency.", icon="ℹ️")

# Footer/Model Info in Sidebar
st.sidebar.header("Model Details")
st.sidebar.markdown(f"""
- **Architecture:** `ClassificationBERT` (Single-Task)
- **Base Model:** `{MODEL_NAME}`
- **Triage Classes:** {len(LABEL_MAP)}
- **Prediction Device:** `{DEVICE}`
- **File Loaded:** `{MODEL_PATH}`
- **Training Epochs:** 6
""")