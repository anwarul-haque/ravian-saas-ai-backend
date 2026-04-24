# filename: age_distribution.py
import pandas as pd
import matplotlib.pyplot as plt
import uuid
import os

# Load the data
url = "https://ravian.s3.ap-south-1.amazonaws.com/users/66c5b3578e65bc7247493197/1728033199869-titanic.csv"
data = pd.read_csv(url)

# Create a directory for saving plots if it doesn't exist
output_dir = '../static'
os.makedirs(output_dir, exist_ok=True)

# Create a histogram for Age distribution
plt.figure(figsize=(10, 5))
data[data['Survived'] == 1]['Age'].hist(alpha=0.5, bins=30, color='g', label='Survived')
data[data['Survived'] == 0]['Age'].hist(alpha=0.5, bins=30, color='r', label='Not Survived')
plt.title('Age Distribution of Survivors and Non-Survivors')
plt.xlabel('Age')
plt.ylabel('Number of Passengers')
plt.legend()
age_filename = f"{output_dir}/{str(uuid.uuid4())}_age_distribution.png"
try:
    plt.savefig(age_filename)
    plt.close()
    print(f"Chart saved as '{age_filename}'")
except Exception as e:
    print(f"Error saving age distribution chart: {e}")