import pandas as pd
import re
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# 1. DATASET (Small but effective for demonstration)
data = {
    'review': [
        'I love this product, it is amazing', 'Worst experience ever, very bad',
        'Highly recommended and great quality', 'Waste of money and time',
        'Simply the best, I am happy', 'Terrible service and rude staff',
        'Excellent delivery and nice packaging', 'I hate the color and fit',
        'Great value for money', 'Not good at all, very disappointed'
    ],
    'sentiment': ['Pos', 'Neg', 'Pos', 'Neg', 'Pos', 'Neg', 'Pos', 'Neg', 'Pos', 'Neg']
}
df = pd.DataFrame(data)

# 2. DATA CLEANING (Regex & Lowercasing)
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text) # Remove special characters/numbers
    return text

df['clean_review'] = df['review'].apply(clean_text)

# 3. VECTORIZATION (The "Bag of Words" model)
cv = CountVectorizer()
X = cv.fit_transform(df['clean_review'])
y = df['sentiment']

# 4. SPLIT & TRAIN
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

# 5. PREDICTION
y_pred = model.predict(X_test)

# 6. EVALUATION (The Confusion Matrix)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlGnBu', 
            xticklabels=['Negative', 'Positive'], 
            yticklabels=['Negative', 'Positive'])
plt.title('Confusion Matrix: Sentiment Analysis')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))