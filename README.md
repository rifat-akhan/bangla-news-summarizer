# Bangla News Summarizer 📰

This project scrapes Bangla news articles (from Prothom Alo), cleans the text, and generates short summaries using **Sumy (LSA Summarizer)**.

## Features
- Scrapes Bangla news from Prothom Alo
- Cleans text & removes stop words
- Generates extractive summaries
- Outputs to summaries.csv 
- Displays results on a simple Flask web page

## Installation
`
git clone https://github.com/<your-username>/bangla-news-summarizer.git
cd bangla-news-summarizer
python -m venv venv
venv\Scripts\activate   # (Windows)
pip install -r requirements.txt
` 

## Usage
`
python app.py
` 
- Visit [http://127.0.0.1:5000](http://127.0.0.1:5000) to view summaries.
- A summaries.csv file will be generated automatically.

## Output
- **summaries.csv** file with title, link, and summary.
- **Web page** displaying summaries.
