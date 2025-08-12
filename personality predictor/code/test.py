import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib


# Load models and encoders
traits = ['Openness', 'Conscientiousness', 'Extraversion', 'Agreeableness', 'Neuroticism']
models = {}
encoders = {}

for trait in traits:
    models[trait] = joblib.load(f'saved_models/{trait}_logistic_model.joblib')
    encoders[trait] = joblib.load(f'saved_encoders/{trait}_label_encoder.joblib')


st.title("Personality Trait Predictor")
# List of 25 questions (just the first few for brevity; replace with all your questions)
questions = [
    # Openness
    "I enjoy trying out new activities or hobbies, even if they seem unusual.",
    "I have a vivid imagination and often think about abstract ideas.",
    "I am eager to learn about different cultures, philosophies, or lifestyles.",
    "I often find beauty in art, music, or poetry that others might overlook.",
    "I enjoy reflecting on the deeper meaning of life or exploring complex ideas.",
    # Conscientiousness
    "I plan my tasks carefully and stick to schedules.",
    "I always double-check my work for errors.",
    "People can rely on me to follow through on commitments.",
    "I like keeping my space clean and organized.",
    "I strive to complete every task to the best of my ability.",
    # Extraversion
    "I feel energized when I’m around a lot of people.",
    "I enjoy being the center of attention.",
    "I often start conversations with new people.",
    "I feel comfortable in group settings and social events.",
    "I am outgoing and talkative in most situations.",
    # Agreeableness
    "I go out of my way to help others, even when it's inconvenient.",
    "I find it easy to empathize with people’s problems.",
    "I avoid arguing and prefer to keep peace in social situations.",
    "I often put others' needs ahead of my own.",
    "I trust people and generally believe in their good intentions.",
    # Neuroticism
    "I often feel anxious, even when there's no clear reason.",
    "I get easily upset or irritated by minor issues.",
    "I frequently worry about things that might go wrong.",
    "I tend to dwell on negative thoughts or past mistakes.",
    "My mood can change quickly and unpredictably."
]

def predict_traits(responses):
    # responses is a list of 25 integers (answers)
    input_df = pd.DataFrame([responses], columns=[f'Q{i+1}' for i in range(25)])
    
    predictions = {}
    for trait in traits:
        model = models[trait]
        encoder = encoders[trait]

        pred_encoded = model.predict(input_df)[0]
        pred_label = encoder.inverse_transform([pred_encoded])[0]

        predictions[trait] = pred_label
    
    return predictions


def main():
    st.title("Personality Test - Big Five Traits")
    st.write("Please answer the following questions on a scale from 1 (Strongly Disagree) to 5 (Strongly Agree).")

    responses = []
    for q in questions:
        val = st.slider(q, 1, 5, 3)
        responses.append(val)
    
    if st.button("Get Results"):
        results = predict_traits(responses)
        st.subheader("🎯 Your Predicted Personality Traits:")
        for trait, level in results.items():
            st.markdown(f"**{trait}:** {level}")

if __name__ == "__main__":
    main()
