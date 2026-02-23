import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Resume Screening System")

resume_text = st.text_area("Paste Resume Text Here")
job_text = st.text_area("Paste Job Description Here")

if st.button("Match Resume"):
    if resume_text.strip() == "" or job_text.strip() == "":
        st.warning("Please enter both Resume and Job Description")
    else:
        documents = [resume_text, job_text]
        vectorizer = TfidfVectorizer()
        tfidf = vectorizer.fit_transform(documents)
        score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        st.success(f"Matching Score: {round(score*100, 2)}%")