# filename: survival_by_pclass.py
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

# Survival by Pclass
pclass_counts = data.groupby('Pclass')['Survived'].value_counts().unstack()
plt.figure(figsize=(8, 5))
pclass_counts.plot(kind='bar', stacked=True)
plt.title('Survival Counts by Passenger Class')
plt.xlabel('Passenger Class')
plt.ylabel('Number of Passengers')
plt.xticks(rotation=0)
plt.legend(['Not Survived', 'Survived'])
pclass_filename = f"{output_dir}/{str(uuid.uuid4())}_survival_by_pclass.png"
try:
    plt.savefig(pclass_filename)
    plt.close()
    print(f"Chart saved as '{pclass_filename}'")
except Exception as e:
    print(f"Error saving survival by pclass chart: {e}")