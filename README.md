# Spam Classifier (NLP)

A beginner-friendly, well-documented Natural Language Processing (NLP) project that classifies text messages as **spam** or **not spam (ham)** using **TF-IDF** and two classic machine learning models.

## Dataset

This project uses the **SMS Spam Collection** dataset from the **UCI Machine Learning Repository** (originally compiled by Tiago A. Almeida and José María Gómez Hidalgo).

- **Source Page:** [UCI Machine Learning Repository — SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Direct Download Link:** https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip
- **Alternative Mirror:** [Kaggle — SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **Local File:** [`data/spam.csv`](data/spam.csv) (converted from the UCI `SMSSpamCollection` tab-separated file to UTF-8 CSV)
- **Size & Balance:** **5,574** English SMS messages — **4,827 `ham`** (86.6%) and **747 `spam`** (13.4%), with **0 missing values**.

| Column | Type | Meaning |
| :--- | :--- | :--- |
| `label` | String (`"ham"` or `"spam"`) | Target class — `"ham"` means a legitimate message; `"spam"` means an unwanted promotional/scam message. |
| `message` | String | The raw SMS text message to be analyzed and classified. |

## Project Structure

```text
spam-classifier/
├── data/               # Dataset CSV files go here
├── notebooks/
│   └── exploration.ipynb  # Interactive EDA, text preprocessing, and model comparison
├── src/
│   ├── train.py        # Training and evaluation pipeline
│   └── predict.py      # Inference script for classifying new messages
├── images/             # Saved charts and visualizations for the README
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── .gitignore          # Files and folders ignored by Git
```

## Setup Instructions

1. **Navigate to the project folder:**
   ```bash
   cd spam-classifier
   ```

2. **Create and activate a virtual environment:**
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

## Exploratory Data Analysis (EDA)

After checking for missing values (`0` found) and removing `403` exact duplicate rows (`5,574` → `5,171` unique messages), several clear patterns emerge:

1. **Strong class imbalance (~13% spam):** `4,518` messages (`87.4%`) are `ham` and `653` (`12.6%`) are `spam`, so evaluation should emphasize precision, recall, and F1-score alongside accuracy.
2. **Spam messages are significantly longer:** Spam averages **137.7 characters** (median **148**, near the 160-character SMS limit), roughly twice the length of ham (**70.9 characters**, median **53**).
3. **Distinctive vocabulary signals:** Spam frequently uses promotional and urgent terms like **`call`**, **`free`**, **`txt`**, **`stop`**, **`claim`**, **`prize`**, and **`cash`**, while ham uses everyday conversational words like **`get`**, **`ok`**, **`go`**, **`got`**, **`know`**, and **`love`**.

![Class Distribution](images/class_distribution.png)

![Message Length Distribution](images/message_length_distribution.png)

![Top Words Comparison](images/top_words_comparison.png)

