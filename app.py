import requests
from bs4 import BeautifulSoup
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer as SumyTokenizer
from sumy.summarizers.lsa import LsaSummarizer
import nltk
import pandas as pd
from flask import Flask, render_template
import re
import time
from fake_useragent import UserAgent
import logging
from urllib.parse import urljoin, urlparse, urlunparse

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


try:
    nltk.download('punkt', quiet=True)
except Exception:
    pass

app = Flask(__name__)

# Bangla stop words list 
BANGLA_STOP_WORDS = set([
    "অতএব","অথচ","অথবা","অনুযায়ী","অনেক","অনেকে","অনেকেই","অন্তত","অন্য","অবধি",
    "অবশ্য","অর্থাত","আই","আগামী","আগে","আগেই","আছে","আজ","আদ্যভাগে","আপনার","আপনি",
    "আবার","আমরা","আমাকে","আমাদের","আমার","আমি","আর","আরও","ই","ইত্যাদি","ইহা","উचित",
    "উত্তর","উনি","উপর","উপরে","এ","এঁদের","এঁরা","এই","একই","একটি","একবার","একে","এক্",
    "এখন","এখনও","এখানে","এখানেই","এটা","এটাই","এটি","এত","এতটাই","এতে","এদের","এব",
    "এবং","এবার","এমন","এমনকী","এমনি","এর","এরা","এল","এস","এসে","ঐ","ও","ওঁদের","ওঁর",
    "ওঁরা","ওই","ওকে","ওখানে","ওদের","ওর","ওরা","কখনও","কত","কবে","কমনে","কয়েক","কয়েকটি",
    "করছে","করছেন","করতে","করবে","করবেন","করলে","করলেন","করা","করাই","করায়","করার","করি",
    "করিতে","করিয়া","করিয়ে","করে","করেই","করেছিলেন","করেছে","করেছেন","করেন","কাউকে","কাছ",
    "কাছে","কাজ","কাজে","কারও","কারণ","কি","কিংবা","কিছু","কিছুই","কিন্তু","কী","কে","কেউ",
    "কেউই","কেখা","কেন","কোটি","কোন","কোনও","কোনো","ক্ষেত্রে","কয়েক","খুব","গিয়ে","গিয়েছে",
    "গিয়ে","গুলি","গেছে","গেল","গেলে","গোটা","চলে","চান","চায়","চার","চালু","চেয়ে","চেষ্টা",
    "ছাড়া","ছাড়াও","ছিল","ছিলেন","জন","জনকে","জনের","জন্য","জন্যওজে","জানতে","জানা","জানানো",
    "জানায়","জানিয়ে","জানিয়েছে","জে","জ্নজন","টি","ঠিক","তখন","তত","তথা","তবু","তবে","তা",
    "তাঁকে","তাঁদের","তাঁর","তাঁরা","তাঁাহারা","তাই","তাও","তাকে","তাতে","তাদের","তার","তারপর",
    "তারা","তারৈ","তাহলে","তাহা","তাহাতে","তাহার","তিনঐ","তিনি","তিনিও","তুমি","তুলে","তেমন",
    "তো","তোমার","থাকবে","থাকবেন","থাকা","থাকায়","থাকে","থাকেন","থেকে","থেকেই","থেকেও","দিকে",
    "দিতে","দিন","দিয়ে","দিয়েছে","দিয়েছেন","দিলেন","দু","দুই","দুটি","দুটো","দেওয়া","দেওয়ার",
    "দেওয়া","দেখতে","দেখা","দেখে","দেন","দেয়","দ্বারা","ধরা","ধরে","ধামার","নতুন","নয়","না",
    "নাই","নাকি","নাগাদ","নানা","নিজে","নিজেই","নিজেদের","নিজের","নিতে","নিয়ে","নিয়ে","নেই",
    "নেওয়া","নেওয়ার","নেওয়া","নয়","পক্ষে","পর","পরে","পরেই","পরেও","পর্যন্ত","পাওয়া","পাচ",
    "পারি","পারে","পারেন","পি","পেয়ে","পেয়্র্","প্রতি","প্রথম","প্রভৃতি","প্রযন্ত","প্রাথমিক",
    "প্রায়","প্রায়","ফলে","ফিরে","ফের","বক্তব্য","বদলে","বন","বরং","বলতে","বলল","বললেন","বলা",
    "বলে","বলেছেন","বলেন","বসে","বহু","বা","বাদে","বার","বি","বিনা","বিভিন্ন","বিশেষ","বিষয়টি",
    "বেশ","বেশি","ব্যবহার","ব্যাপারে","ভাবে","ভাবেই","মতো","মতোই","মধ্যভাগে","মধ্যে","মধ্যেই",
    "মধ্যেও","মনে","মাত্র","মাধ্যমে","মোট","মোটেই","যখন","যত","যতটা","যথেষ্ট","যদি","যদিও","যা",
    "যাঁর","যাঁরা","যাওয়া","যাওয়ার","যাওয়া","যাকে","যাচ্ছে","যাতে","যাদের","যান","যাবে","যায়",
    "যার","যারা","যিনি","যে","যেখানে","যেতে","যেন","যেমন","র","রকম","রয়েছে","রাখা","রেখে","লক্ষ",
    "শুধু","শুরু","সঙ্গে","সঙ্গেও","সব","সবার","সমস্ত","সম্প্রতি","সহ","সহিত","সাধারণ","সামনে","সি",
    "সুতরাং","সে","সেই","সেখান","সেখানে","সেটা","সেটাই","সেটাও","সেটি","স্পষ্ট","স্বয়ং","হইতে",
    "হইবে","হইয়া","হওয়া","হওয়ায়","হওয়ার","হচ্ছে","হত","হতে","হতেই","হন","হবে","হবেন","হয়",
    "হয়তো","হয়নি","হয়ে","হয়েই","হয়েছিল","হয়েছে","হয়েছেন","হল","হলে","হলেই","হলেও","হলো",
    "হাজার","হিসাবে","হৈলে","হোক","হয়"
])

class BanglaNewsScraper:
    def __init__(self):
        self.session = requests.Session()
        # safe fake-useragent usage with fallback
        try:
            self.ua = UserAgent()
            ua_string = self.ua.random
        except Exception:
            ua_string = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0 Safari/537.36'
            self.ua = None
        self.session.headers.update({
            'User-Agent': ua_string,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Cache-Control': 'max-age=0'
        })

    def scrape_prothom_alo(self):
        """Scrape news from Prothom Alo with URL normalization + deduplication."""
        url = "https://www.prothomalo.com/"
        try:
            logger.info(f"Scraping Prothom Alo: {url}")
            response = self.session.get(url, timeout=15)
            logger.info(f"Response status: {response.status_code}")
            soup = BeautifulSoup(response.content, 'html.parser')
            articles = []

            selectors = [
                'a[href*="/article/"]',
                '.headline a',
                '.title a',
                'h1 a', 'h2 a', 'h3 a',
                'a.news-headline'
            ]

            seen = set()  

            def normalize_link(link):
                
                link = urljoin('https://www.prothomalo.com', link)
                p = urlparse(link)
                norm = urlunparse((p.scheme, p.netloc, p.path.rstrip('/'), '', '', ''))
                return norm

            for selector in selectors:
                headlines = soup.select(selector)
                logger.info(f"Selector '{selector}' found {len(headlines)} elements")
                for headline in headlines:
                    link = headline.get('href') or headline.get('data-href') or headline.get('data-url')
                    title = headline.get_text(strip=True)

                    if not link or not title:
                        continue

                    try:
                        norm_link = normalize_link(link)
                    except Exception:
                        norm_link = urljoin('https://www.prothomalo.com', link)

                    # skip duplicates
                    if norm_link in seen:
                        continue
                    seen.add(norm_link)

                    # sanity check
                    if len(title) > 10 and 'prothomalo' in norm_link:
                        articles.append({
                            'title': title,
                            'link': norm_link,
                            'source': 'Prothom Alo'
                        })

            logger.info(f"Found {len(articles)} unique articles from Prothom Alo")
            return articles[:20]
        except Exception as e:
            logger.error(f"Error scraping Prothom Alo: {e}")
            return []

    def scrape_article_text(self, url):
        """Scrape the full text of an article from its URL"""
        try:
            # rotate UA if possible
            if self.ua:
                try:
                    self.session.headers['User-Agent'] = self.ua.random
                except Exception:
                    pass

            logger.info(f"Scraping article: {url}")
            time.sleep(1)  # polite delay
            response = self.session.get(url, timeout=15)
            logger.info(f"Article response status: {response.status_code}")

            soup = BeautifulSoup(response.content, 'html.parser')

            # Remove unwanted elements
            for element in soup(['script', 'style', 'nav', 'footer', 'aside', 'form', 'iframe']):
                element.decompose()

            # Trying to find article content
            article_text = ""
            selectors = [
                'article',
                '.story-details',
                '.details',
                '.article-content',
                '.story-content',
                '.content-area',
                '.main-content',
                '[class*="content"]',
                '[class*="article"]',
                '[class*="story"]',
                '.entry-content',
                '.post-content'
            ]

            for selector in selectors:
                elements = soup.select(selector)
                for element in elements:
                    text = element.get_text(separator=' ', strip=True)
                    if len(text) > 200:
                        article_text = text
                        break
                if article_text:
                    break

            # Fallback to main/body text if needed
            if not article_text:
                for element in soup.select('header, nav, footer, aside, .menu, .navigation, .sidebar'):
                    element.decompose()
                main_content = soup.select_one('main, .main, #main, .content, #content')
                if main_content:
                    article_text = main_content.get_text(separator=' ', strip=True)
                else:
                    article_text = soup.get_text(separator=' ', strip=True)

            # Normalize whitespace
            article_text = re.sub(r'\s+', ' ', article_text).strip()
            logger.info(f"Article text length: {len(article_text)} characters")
            return article_text
        except Exception as e:
            logger.error(f"Error scraping article text from {url}: {e}")
            return ""

class BanglaTextProcessor:
    def __init__(self):
        self.stop_words = BANGLA_STOP_WORDS

    def clean_text(self, text):
        """Clean and preprocess Bangla text (token-level cleaning)"""
        if not text:
            return ""

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove punctuation except Bangla characters and spaces (for token filtering)
        text = re.sub(r'[^\w\s\u0980-\u09FF]', ' ', text)

        # Remove English characters and numbers
        text = re.sub(r'[a-zA-Z0-9]', '', text)

        # Tokenize and remove stop words
        words = text.split()
        filtered_words = [word for word in words if word not in self.stop_words]

        return ' '.join(filtered_words)

# Custom simple Bangla tokenizer for Sumy (avoids NLTK punkt)
class BanglaTokenizer(SumyTokenizer):
    def __init__(self, language='bangla'):
        # Sumy passes language, but we don't use it
        self.language = language

    def to_sentences(self, text):
        # split on Bangla danda (।), newline, or common punctuation
        parts = re.split(r'।|\n|[.!?]', text)
        sentences = [p.strip() for p in parts if p and p.strip()]
        return sentences

    def to_words(self, sentence):
        # simple whitespace-based tokenization for Bangla
        return [w for w in re.findall(r'[\u0980-\u09FF]+', sentence)]

class BanglaSummarizer:
    def __init__(self):
        self.summarizer = LsaSummarizer()

    def summarize(self, text, sentences_count=3):
        """Generate summary of Bangla text using the simple BanglaTokenizer"""
        if not text or len(text) < 50:
            return "Text too short for summarization"
        try:
            parser = PlaintextParser.from_string(text, BanglaTokenizer('bangla'))
            summary = self.summarizer(parser.document, sentences_count)
            return ' '.join(str(sentence) for sentence in summary)
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return text[:500] + "..." if len(text) > 500 else text

@app.route('/')
def index():
    scraper = BanglaNewsScraper()
    processor = BanglaTextProcessor()
    summarizer = BanglaSummarizer()

    # For Prothom Alo 
    articles = scraper.scrape_prothom_alo()
    logger.info(f"Total articles found: {len(articles)}")

    for i, article in enumerate(articles):
        logger.info(f"Processing article {i+1}/{len(articles)}: {article['title']}")
        # Getting article text
        article_text = scraper.scrape_article_text(article['link'])
        cleaned_text = processor.clean_text(article_text)
        if article_text:
            article['summary'] = summarizer.summarize(article_text, sentences_count=3)
        else:
            article['summary'] = "Summary not available"

        logger.info(f"Summary: {article['summary'][:120]}...")

    # Save CSV
    if articles:
        df = pd.DataFrame(articles)
        df.to_csv('summaries.csv', index=False, encoding='utf-8-sig')
        logger.info("CSV file created successfully")
    else:
        df = pd.DataFrame(columns=['title', 'link', 'source', 'summary'])
        df.to_csv('summaries.csv', index=False, encoding='utf-8-sig')
        logger.info("No articles found, created empty CSV")

    return render_template('index.html', articles=articles)

if __name__ == '__main__':
    app.run(debug=True)
