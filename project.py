# Veg Crop Price & Season Analyzer
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 1. Create a small dataset automatically if CSV not found 
try:
    df = pd.read_csv("veg_crops.csv")
except FileNotFoundError:
    print("CSV not found. Creating a sample dataset...\n")
    data = {
        "Crop": ["Potato","Tomato","Onion","Carrot","Cabbage","Spinach","Peas","Cauliflower"],
        "Season": ["Rabi","Kharif","Rabi","All","Rabi","All","Rabi","Rabi"],
        "State": ["UP","MH","RJ","DL","PB","KA","PB","UP"],
        "Rainfall(mm)": [400,900,350,650,300,700,320,410],
        "Demand Index": [7.5,8.9,6.8,9.2,6.0,8.0,7.1,7.3],
        "Price (₹/kg)": [28,24,32,45,34,20,58,40]
    }
    df = pd.DataFrame(data)
    df.to_csv("veg_crops.csv", index=False)

# Show dataset
print("Dataset Loaded:\n", df, "\n")
print("Average crop price:", round(df["Price (₹/kg)"].mean(),2), "₹/kg\n")

# 2. Encode categorical columns
encoder = OneHotEncoder(sparse_output=False)
cat_encoded = encoder.fit_transform(df[["Season","State"]])

# 3. Scale numeric columns
scaler = StandardScaler()
num_scaled = scaler.fit_transform(df[["Rainfall(mm)","Demand Index","Price (₹/kg)"]])

# 4. Combine and apply PCA
final_data = np.hstack((cat_encoded, num_scaled[:,:2]))  # excluding price for PCA input
pca = PCA(n_components=2)
pca_result = pca.fit_transform(final_data)
df["PCA1"], df["PCA2"] = pca_result[:,0], pca_result[:,1]

# 5. Visualizations
plt.figure()
sns.scatterplot(x="PCA1", y="PCA2", data=df, hue="Season")
plt.title("Crop Pattern Map (PCA 2D)")
plt.show()

plt.figure()
sns.heatmap(df[["Rainfall(mm)","Demand Index","Price (₹/kg)"]].corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

plt.figure()
sns.barplot(x="Crop", y="Price (₹/kg)", errorbar=None, data=df)
plt.title("Avg Price by Crop")
plt.xticks(rotation=30)
plt.show()

plt.figure()
sns.histplot(df["Rainfall(mm)"], bins=6)
plt.title("Rainfall Distribution")
plt.show()

# 6. Price Prediction Model section
X = final_data
Y = df["Price (₹/kg)"].values

x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.25, random_state=42)
model = LinearRegression()
model.fit(x_train, y_train)

pred = model.predict(x_test)
df_pred = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": np.round(pred,2)
})

print("Price Prediction Output:\n", df_pred, "\n")

# 7. Recommendation based on user input
print("\n--- Crop Sale Season Advisor ---")
rain = float(input("Enter expected rainfall (mm): "))
demand = float(input("Enter demand index (1-10): "))

# simple logic to suggest best season
rabi_avg = df[df["Season"]=="Rabi"]["Price (₹/kg)"].mean()
kharif_avg = df[df["Season"]=="Kharif"]["Price (₹/kg)"].mean()

if rain < 500 and demand < 7:
    print("Suggest Season: Rabi (low rainfall, low demand fields perform better here)")
elif rain > 700 and demand > 8:
    print("Suggest Season: Kharif (good demand & high rainfall season crops do well)")
else:
    print("Suggest Season: All season crops may perform best for these conditions")

# Top 3 crops suggestion
print("\nTop 3 expensive veg crops you can sell:")
print(df.sort_values(by="Price (₹/kg)", ascending=False).head(3)[["Crop","Season","State","Price (₹/kg)"]])
