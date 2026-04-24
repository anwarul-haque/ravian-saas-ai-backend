# filename: plot_survival.py
import pandas as pd
import matplotlib.pyplot as plt
import uuid
import os

# Load the data
url = "https://ravian.s3.ap-south-1.amazonaws.com/users/66c5b3578e65bc7247493197/1728033199869-titanic.csv"
data = pd.read_csv(url)

# Calculate survival rates
survival_counts = data.groupby('Sex')['Survived'].value_counts().unstack().fillna(0)

# Create a bar plot
plt.figure(figsize=(8, 5))
survival_counts.plot(kind='bar', stacked=True)
plt.title('Titanic Survival by Gender')
plt.xlabel('Gender')
plt.ylabel('Number of Passengers')
plt.xticks(rotation=0)
plt.legend(['Not Survived', 'Survived'])
plt.tight_layout()

# Save the plot with a unique filename
unique_filename = str(uuid.uuid4())
file_path = f'../static/{unique_filename}_chart.png'
try:
    plt.savefig(file_path)
    print(f"Chart saved as '{unique_filename}_chart.png'")
except Exception as e:
    print(f"Error saving chart: {e}")