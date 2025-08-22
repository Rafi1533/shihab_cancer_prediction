import pandas as pd
import pickle
from model import SimpleNaiveBayes

# Load dataset
df = pd.read_csv('The_Cancer_data_1500_V2.csv')

# Drop 'Diagnosis' as it's the target
X = df.drop(['Diagnosis'], axis=1)
y = df['Diagnosis']

# Train the model
model = SimpleNaiveBayes()
model.fit(X, y)

# Save the model
with open('naive_bayes_model.pkl', 'wb') as f:
    pickle.dump(model, f)