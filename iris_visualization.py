import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("Iris.csv")

# Scatter plot
plt.scatter(
    df["SepalLengthCm"],
    df["SepalWidthCm"]
)

plt.xlabel("Sepal Length (cm)")
plt.ylabel("Sepal Width (cm)")
plt.title("Iris Dataset Visualization")

plt.show()