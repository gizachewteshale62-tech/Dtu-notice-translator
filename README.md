DTU Notice Translator AI (Amharic ↔ English)

An AI-powered bilingual university notice translation web and Android mobile application built for Debre Tabor University (DTU) (Project #22). It assists university offices, staff, and students in drafting, post-editing, and translating official university notices between Amharic and English using Camera OCR, Voice Input, and Text Input, complete with Human Approval and Text-to-Speech audio playback.

Live Application

• Web App URL: https://dtu-notice-translator.streamlit.app
• Mobile App: Dtu_Notice_Translator.apk (Android)

Key Features

1. Camera & Image OCR (EasyOCR): Extracts printed Amharic (Ge'ez) and English text from photos of physical notice boards.
2. Neural Machine Translation (Meta NLLB-200): Provides bidirectional draft translation (amh_Ethi ↔ eng_Latn).
3. Human-in-the-Loop Post-Editing & Approval: Staff can review, edit, and formally approve every translation before publishing (nothing is published automatically).
4. Multimodal Voice Accessibility: Supports voice input (SpeechRecognition) and spoken audio output (gTTS).

How to Run Locally

1. Clone the repository:bash
git clone https://github.com/gizachewteshale62-tech/Dtu-notice-translator.git
cd Dtu-notice-translator
Use code with caution.
2. Install the required dependencies:bash
pip install -r requirements.txt
Use code with caution.
3. Run the Streamlit application:bash
streamlit run app.py
Use code with caution.

Project Team

• Group 7 — Debre Tabor University (DTU)
