# 📩 SMS Spam Classifier (NLP)

A beginner-friendly, well-documented Natural Language Processing (NLP) project that classifies text messages as **spam** or **not spam (ham)** using **TF-IDF** and two classic machine learning models: **Multinomial Naive Bayes** and **Logistic Regression**.

---

## 📌 1. Project Overview & Goal

The goal of this project is to walk step-by-step through a complete, beginner-friendly NLP text classification workflow:
1. **Exploratory Data Analysis (EDA):** Inspect missing values, deduplicate messages, analyze class imbalance (~13% spam), compare message lengths, and uncover common spam vs. ham words.
2. **Text Preprocessing:** Encode labels (`ham = 0`, `spam = 1`) and normalize text with `clean_text()` (lowercasing, stripping punctuation/numbers, and removing stopwords).
3. **Train/Test Split & TF-IDF Vectorization:** Use a stratified 80/20 split and fit `TfidfVectorizer` **only on the training set** to prevent data leakage.
4. **Model Training & Comparison:** Train and compare **Multinomial Naive Bayes** (baseline) and **Logistic Regression** (`class_weight="balanced"`) using accuracy, precision, recall, F1-score, and confusion matrices.
5. **Error Analysis & Packaging:** Inspect misclassified messages and top model word weights, save `model.pkl` and `vectorizer.pkl` with `joblib`, and expose an interactive CLI predictor.

---

## 📊 2. Dataset Description & Source

This project uses the **SMS Spam Collection** dataset from the **UCI Machine Learning Repository** (compiled by Tiago A. Almeida and José María Gómez Hidalgo).

- **Source Page:** [UCI Machine Learning Repository — SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Direct Download Link:** https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
- **Alternative Mirror:** [Kaggle — SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **Local File:** [`data/spam.csv`](data/spam.csv) (converted from UCI's `SMSSpamCollection` tab-separated file to UTF-8 CSV)
- **Raw Size:** **5,574** English SMS messages — **4,827 `ham`** (86.6%) and **747 `spam`** (13.4%), with **0 missing values**.
- **After Deduplication:** Removing **403** exact duplicate rows leaves **5,171** unique messages — **4,518 `ham`** (87.4%) and **653 `spam`** (12.6%).

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `label` | String (`"ham"` or `"spam"`) | Target class — `"ham"` is a legitimate message; `"spam"` is an unwanted promotional or scam message. |
| `message` | String | Raw SMS text content as received. |

---

## 🚀 3. How to Install and Run

1. **Navigate to the project folder:**
   ```bash
   cd spam-classifier
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train and evaluate the models (saves `model.pkl` and `vectorizer.pkl`):**
   ```bash
   python src/train.py
   ```

5. **Run the interactive CLI spam detector:**
   ```bash
   python src/predict.py
   ```
   Type any message to get a prediction (`SPAM` or `HAM`) and confidence score, or type `quit` to exit.

6. **Explore interactively in Jupyter (optional):**
   ```bash
   jupyter notebook notebooks/exploration.ipynb
   ```

---

## 📈 4. Results & Visualizations

Both models were trained on 80% of the unique messages (`4,136` texts) and evaluated on the stratified 20% hold-out test set (`1,035` texts: `904` ham, `131` spam).

### Model Comparison Table (`notebooks/exploration.ipynb`)

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (`class_weight="balanced"`)** 🏆 | **0.9691** | 0.8722 | **0.8855** | **0.8788** |
| **Multinomial Naive Bayes (Baseline)** | 0.9633 | **0.9895** | 0.7176 | 0.8319 |

> *Note: `src/train.py` uses the extended stopword list and reaches `0.9700` accuracy, `0.8788` precision, `0.8855` recall, and `0.8821` F1-score for Logistic Regression.*

### Embedded Charts

#### 1. Model Performance Comparison
![Model Comparison](images/model_comparison.png)

#### 2. Confusion Matrices (Test Set)
![Confusion Matrices](images/confusion_matrices.png)

#### 3. Top 10 Predictive Words (Logistic Regression Coefficients)
![Top Model Words](images/top_model_words.png)

---

## 💬 5. Example Predictions (Interactive Demo)

Sample session from `python src/predict.py`:

```text
SMS Spam Classifier — type a message to test it (type 'quit' to exit).

Enter message: Congratulations! You have won a FREE iPhone! Call now to claim your prize.
Prediction: SPAM (confidence: 96.0%)

Enter message: Hey, are we still meeting for lunch at 1pm?
Prediction: HAM (confidence: 92.9%)

Enter message: quit
Goodbye!
```

You can also import `predict_message` directly in Python:

```python
from src.predict import predict_message

label, confidence = predict_message("URGENT! Win £1000 cash now! Reply CLAIM")
# ('spam', 0.9936959986229442)
```

---

## 💡 6. Key Findings

1. **Class imbalance makes accuracy misleading:** Because `87.4%` of unique messages are `ham`, a dummy classifier predicting `"ham"` for everything would already score `87.4%` accuracy with `0%` spam recall. Tracking **precision**, **recall**, and **F1-score** is essential.
2. **Spam messages are roughly twice as long as ham:** Spam averages **137.7 characters** (median **148**, near the 160-character SMS limit), while ham averages **70.9 characters** (median **53**).
3. **Logistic Regression (`balanced`) gives the best overall trade-off:** It wins on F1 (`0.8788` vs. `0.8319`) and catches `116 / 131` spam texts (`88.55%` recall vs. `71.76%` for Multinomial Naive Bayes). Naive Bayes still shines on precision (`98.95%`, only `1` false positive).
4. **Clear vocabulary drivers—and why mistakes happen:** Words like `txt`, `call`, `mobile`, `reply`, `free`, and `claim` strongly push predictions toward `spam`, while `ok`, `later`, `home`, and `got` signal `ham`. However, bag-of-words TF-IDF lacks context (flagging `"Are you free now?can i call now?"` as a false positive), and stripping digits removes SMS shortcodes (`"ringtoneking 84484"`) and phone numbers.

---

## 🎓 7. What I Learned & What I'd Improve Next

### What I Learned
- **Avoiding data leakage in NLP:** `TfidfVectorizer` must be fitted strictly on `X_train` (`fit_transform`) and applied to `X_test` (`transform`) so test vocabulary and IDF weights never leak into training.
- **Precision vs. Recall in spam filtering:** False positives hide real messages from friends or banks, while false negatives let scams into the inbox. Balancing both with F1-score—and using `class_weight="balanced"`—makes a major difference on imbalanced datasets.
- **Inspecting mistakes reveals preprocessing limits:** Reading misclassified messages and Logistic Regression coefficients immediately shows *why* errors happen instead of treating the model as a black box.

### What I'd Improve Next
1. **Try other models & features:** Benchmark **LinearSVC**, **Complement Naive Bayes**, **Random Forest**, or pretrained transformer embeddings (e.g., DistilBERT), and test TF-IDF **bigrams** (`ngram_range=(1, 2)`) plus engineered features like `message_length`, digit counts, and currency symbol flags.
2. **Handle class imbalance more systematically:** Experiment with decision-threshold tuning (to control the precision/recall balance for users) and compare `class_weight` settings against resampling strategies.
3. **Cross-validation:** Use **Stratified K-Fold Cross-Validation** (`StratifiedKFold` + `cross_val_score`) and `GridSearchCV` to tune regularization (`C`) and `TfidfVectorizer` parameters (`min_df`, `max_df`, `sublinear_tf`) reliably.
4. **Build a Streamlit web app:** Wrap `predict_message()` in a lightweight **Streamlit** UI so anyone can paste messages, inspect confidence scores, and see which words contributed most to the prediction in the browser.

---

## 📁 8. Project Structure

```text
spam-classifier/
├── data/
│   └── spam.csv                        # SMS Spam Collection dataset (UTF-8 CSV)
├── images/
│   ├── class_distribution.png          # Ham vs. spam count plot
│   ├── message_length_distribution.png # Normalized character length histogram
│   ├── top_words_comparison.png        # Top 15 words in ham vs. spam
│   ├── confusion_matrices.png          # Confusion matrices for both models
│   ├── model_comparison.png            # Grouped metric comparison bar chart
│   ├── error_analysis.png              # 5 misclassified messages & probabilities
│   └── top_model_words.png             # Top 10 Logistic Regression word weights
├── notebooks/
│   └── exploration.ipynb               # Step-by-step documented EDA & modeling notebook
├── src/
│   ├── train.py                        # End-to-end training & artifact export script
│   └── predict.py                      # predict_message() helper & interactive CLI
├── model.pkl                           #(you must run python src/train.py first) Saved winning classifier (generated by train.py)
├── vectorizer.pkl                      #(you must run python src/train.py first) Saved TF-IDF vectorizer (generated by train.py)
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
└── .gitignore                          # Git exclusion rules
```
