import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

df=pd.read_csv("Task-4/data/creditcard.csv")

print(df.head())
print(df.info())
print(df.describe(include="all"))
print(df.shape)
print(df.isnull().sum())

before=df.shape[0]
df.drop_duplicates(inplace=True)
after=df.shape[0]

print(f"\nDuplicates removed: {before - after}")

df.to_csv("Task-4/data/cleaned_creditcard.csv",index=False)
print("cleaned dataset saved!")

# fraud distribution
plt.figure(figsize=(8,5))
df["Class"].value_counts().plot(kind="bar")
plt.title("Fraud vs Normal transaction")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("Task-4/outputs/fraud_distribution.png")
plt.show()

# amount distribution
plt.figure(figsize=(8,5))
df["Amount"].hist(bins=30)
plt.title("Transaction amount Distribution")
plt.xlabel("Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("Task-4/outputs/amount_distribution.png")
plt.show()

# correlation_heatmap
corr=df.corr(numeric_only=True)
plt.figure(figsize=(10,8))
sns.heatmap(corr,cmap="coolwarm")
plt.title("Correlation heatmap")
plt.tight_layout()
plt.savefig("Task-4/outputs/correlation_heatmap.png")
plt.show()
print("Visualization completed!")

# preprocessing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

X=df.drop("Class",axis=1)
y=df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)

# model_training
lr_model=LogisticRegression(max_iter=1000)
lr_model.fit(X_train,y_train)
lr_pred=lr_model.predict(X_test)

mse=mean_squared_error(y_test,lr_pred)
print("MSE:",mse)

accuracy=accuracy_score(y_test,lr_pred)
print("Accuracy:",accuracy)

print(
    classification_report(y_test,lr_pred)
)


# insight report

with open(
    "Task-4/outputs/insight_reports.txt",
    "w"
)as f:
    f.write("EDA Insight reports\n")
    f.write("===================\n")
    f.write(f"Rows: {df.shape[0]}\n")
    f.write(f"Columns: {df.shape[1]}\n")
    f.write("Missing values handled\n")
    f.write("Duplicates removed!")
    f.write(f"Model Accuracy:{accuracy}\n")

print("Model training completed!")
