# filename: calculate_survival.py
import pandas as pd

# Load the data
url = "https://ravian.s3.ap-south-1.amazonaws.com/users/66c5b3578e65bc7247493197/1728033199869-titanic.csv"
data = pd.read_csv(url)

# Calculate survival rates
try:
    survival_counts = data.groupby('Sex')['Survived'].value_counts().unstack()
    survival_counts = survival_counts.fillna(0)
    print(survival_counts)
except Exception as e:
    print(f"Error calculating survival rates: {e}")