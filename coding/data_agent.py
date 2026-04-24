# filename: data_agent.py
import pandas as pd

# Load the data
url = "https://ravian.s3.ap-south-1.amazonaws.com/users/66c5b3578e65bc7247493197/1728033199869-titanic.csv"
try:
    data = pd.read_csv(url)
    print("Data loaded successfully.")
except Exception as e:
    print(f"Error loading data: {e}")