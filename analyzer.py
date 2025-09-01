import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def simple_data_analyzer(file_path):
    # Load dataset
    df = pd.read_csv(file_path)

    print("📊 Data Preview:")
    print(df.head(), "\n")

    print("📈 Basic Info:")
    print(df.info(), "\n")

    print("🔢 Summary Statistics:")
    print(df.describe(include="all"), "\n")

    print("❓ Missing Values:")
    print(df.isnull().sum(), "\n")

    # Handle missing values (fill numeric with mean)
    df_clean = df.fillna(df.mean(numeric_only=True))

    # Visualization
    print("📉 Generating plots...")

    # Histogram of numeric columns
    df_clean.hist(figsize=(10, 6))
    plt.suptitle("Histograms of Numeric Columns")
    plt.show()

    # Correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(df_clean.corr(numeric_only=True), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()

    print("✅ Analysis complete!")

# Example usage:
simple_data_analyzer("Titanic-Dataset.csv")
