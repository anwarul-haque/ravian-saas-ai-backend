# filename: column_analyzer.py
import pandas as pd

# Load the data
url = "https://ravian.s3.ap-south-1.amazonaws.com/users/66c5b3578e65bc7247493197/1728033199869-titanic.csv"
data = pd.read_csv(url)

# Analyze the columns
try:
    print(data.columns)
    print(data.head())
except Exception as e:
    print(f"Error analyzing columns: {e}")