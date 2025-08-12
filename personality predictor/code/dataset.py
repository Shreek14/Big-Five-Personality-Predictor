import pandas as pd
import numpy as np

def generate_response():
    return np.random.randint(1, 6)

def label_trait(avg_score):
    if avg_score <= 2.5:
        return 'Low'
    elif avg_score <= 3.5:
        return 'Medium'
    else:
        return 'High'

data = []

for _ in range(500):  # generate 500 samples
    person = []
    trait_scores = []
    
    for i in range(5):  # 5 traits
        trait_answers = [generate_response() for _ in range(5)]
        avg = np.mean(trait_answers)
        label = label_trait(avg)
        person.extend(trait_answers)
        trait_scores.append(label)
    
    data.append(person + trait_scores)

columns = [f"Q{i+1}" for i in range(25)] + ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]
df = pd.DataFrame(data, columns=columns)
df.to_csv("synthetic_personality_data.csv", index=False)
