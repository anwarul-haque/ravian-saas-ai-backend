# filename: survival_by_sex.py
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

# Survival by Sex
sex_counts = data.groupby('Sex')['Survived'].value_counts().unstack()
plt.figure(figsize=(8, 5))
sex_counts.plot(kind='bar', stacked=True)
plt.title('Survival Counts by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Passengers')
plt.xticks(rotation=0)
plt.legend(['Not Survived', 'Survived'])
sex_filename = f"{output_dir}/{str(uuid.uuid4())}_survival_by_sex.png"
try:
    plt.savefig(sex_filename)
    plt.close()
    print(f"Chart saved as '{sex_filename}'")
except Exception as e:
    print(f"Error saving survival by sex chart: {e}")