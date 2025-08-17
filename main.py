import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
num_customers = 500
data = {
    'Campaign_Emails_Opened': np.random.randint(0, 10, num_customers),
    'Campaign_Clicks': np.random.randint(0, 5, num_customers),
    'Campaign_Website_Visits': np.random.randint(0, 20, num_customers),
    'Total_Spend': np.random.randint(10, 1000, num_customers),
    'CLTV': np.random.randint(100, 5000, num_customers)
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering (Minimal in this example) ---
# In a real-world scenario, this section would involve handling missing values, outliers, etc.
# --- 3. Analysis: Predicting CLTV ---
X = df[['Campaign_Emails_Opened', 'Campaign_Clicks', 'Campaign_Website_Visits']]
y = df['CLTV']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")
# --- 4. Visualization ---
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual CLTV")
plt.ylabel("Predicted CLTV")
plt.title("Actual vs. Predicted CLTV")
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], linestyle='--', color='red') #Line of perfect prediction
plt.tight_layout()
output_filename = 'cltv_prediction.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
#Feature Importance Visualization (optional)
feature_importance = pd.DataFrame({'Feature': X.columns, 'Importance': model.coef_})
feature_importance = feature_importance.sort_values(by='Importance', ascending=False)
plt.figure(figsize=(8,6))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title('Feature Importance in CLTV Prediction')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
output_filename = 'feature_importance.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")