** Please note: ** This was our first AI project and AI model in 2024-2025, it worked fine but if you find some issues contact me on rayansalman2019@gmail.com

NLP PROJECT: LEAD QUALIFICATION AGENT

TEAM MEMBERS: Rayan Salman 231200 | Hovig Madjarian 230875

This document details the final contents of the project package and provides instructions for running the demo interface.

Project Package Contents

This package is designed for a live demonstration and contains the following files:

project_pipeline.ipynb: The complete Jupyter notebook containing all steps for data loading, dataset model feed (hugging face’s), model definition, and training (optimized more in the presentation).

app.py: The Streamlit web application used to load the pre-trained model and classify new customer lead queries.

requirements.txt: A list of all required Python libraries.

retrain_model.py: Our pre-trained will not be included because of the file size limit and because the training of the cell 12  in the .ipynb file is weak. To run a very strong training and test it, it's best to use retrain_model.py and while venv active, run the cmd: python retrain_model.py.

1. SYSTEM SETUP (Dependencies)

The project relies on Python libraries listed in requirements.txt. You must install these first.

Open your command prompt or terminal and run:

pip install -r requirements.txt


2. MODEL INFORMATION & TRAINING DETAILS

The classification model uses DeBERTa-v3.

A. Data Source: The training dataset is a hybrid:


* Base Data: An initial, imbalanced dataset downloaded from the Hugging Face Hub.
* 

We utilized the "Banking77" dataset, a fine-grained intent classification dataset

comprising 10,083 customer service queries labeled with 77 intents.

Dataset Source: Hugging Face

Link: https://huggingface.co/datasets/PolyAI/banking77  

* Augmented Data: The Gemini API is used within the project_pipeline.ipynb to dynamically generate over 8,000 synthetic, balanced training queries, which is crucial for achieving high accuracy across all 8 classes.

B. Training: The complete training process is documented and runnable in the project_pipeline.ipynb. The model included in this package (8_class_deberta_model.bin) is the 1-epoch version, demonstrating the pipeline's readiness for further training.

Step 1: Create a Virtual Environment (Recommended)

Open your terminal/command prompt in the project folder:

- Windows

python -m venv venv

venv\Scripts\activate

- Mac/Linux

python3 -m venv venv

source venv/bin/activate

Step 2: Install Dependencies

Run the following command to install PyTorch, Transformers, Streamlit, etc.:

pip install -r requirements.txt

5. MODEL SETUP (CRITICAL)

Train from Scratch (Reproducibility)

   1. Open 'project_pipeline.ipynb'.

   2. Run All Cells

   3. Cell 12 will train the model (approx. 1.5 hours on CPU) and save

'8_class_bert_model.bin' to the folder automatically. (or with retrain_model.py)

      6. RUNNING THE DEMO (STREAMLIT APP)

Once '8_class_bert_model.bin' is present in the folder, follow these steps to

launch the interactive interface:

      1. Ensure your virtual environment is active (see Section 4).

      2. Run the application command:

streamlit run app.py

Troubleshooting: If the command above is not recognized, use:

python -m streamlit run app.py

      3. The application will automatically open in your default web browser at:

http://localhost:8501

If you find issues with 8_class_aberta.. change in app.py MODEL_PATH = './8_class_deberta_model.bin' to the new .bin file containing the new training.

END OF GUIDE
