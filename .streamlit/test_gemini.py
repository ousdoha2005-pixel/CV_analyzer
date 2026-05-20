import streamlit as st
from google import generativeai as genai

genai.configure(api_key=st.secrets["GEMINI_API_KEY"])

model = genai.GenerativeModel("gemini-2.5-flash")

response = model.generate_content(
    "Say only: Gemini works"
)

print(response.text)