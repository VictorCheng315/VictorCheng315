
import re
import math
import numpy as np
import pandas as pd
import streamlit as st
from collections import Counter, defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

try:
    from gensim.models import Word2Vec
    HAS_GENSIM = True
except Exception:
    HAS_GENSIM = False

st.set_page_config(page_title='News Search App', layout='wide')
st.title('News Search App: TF-IDF vs BM25 vs Word2Vec')

@st.cache_data
def load_data(path='news_dataset.csv'):
    df = pd.read_csv(path)
    df['main_text'] = df['main_text'].fillna('')
    df['headline'] = df['headline'].fillna('')
    return df

def tokenize(text):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", (text or '').lower())

def mean_word2vec_vector(tokens, model):
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    if not vecs:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vecs, axis=0)

class BM25:
    def __init__(self, tokenized_corpus, k1=1.5, b=0.75):
        self.corpus = tokenized_corpus
        self.k1 = k1
        self.b = b
        self.N = len(tokenized_corpus)
        self.doc_lens = [len(doc) for doc in tokenized_corpus]
        self.avgdl = sum(self.doc_lens) / max(self.N, 1)
        self.df = defaultdict(int)
        for doc in tokenized_corpus:
            for t in set(doc):
                self.df[t] += 1
        self.idf = {t: math.log(1 + (self.N - df_t + 0.5) / (df_t + 0.5)) for t, df_t in self.df.items()}
        self.tfs = [Counter(doc) for doc in tokenized_corpus]

    def score(self, query_tokens, doc_idx):
        score = 0.0
        tf = self.tfs[doc_idx]
        dl = self.doc_lens[doc_idx]
        for q in query_tokens:
            if q not in tf:
                continue
            idf = self.idf.get(q, 0.0)
            f = tf[q]
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * (f * (self.k1 + 1)) / denom
        return score

    def rank(self, query, top_k=5):
        q_toks = tokenize(query)
        scores = [(self.score(q_toks, i), i) for i in range(self.N)]
        scores.sort(reverse=True)
        return scores[:top_k]

# --- Load ---
df = load_data()
texts = df['main_text'].tolist()
tokenized_texts = [tokenize(t) for t in texts]

# --- Fit models ---
vec = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1,2))
X = vec.fit_transform(texts)

bm25 = BM25(tokenized_texts)

word2vec_model = None
doc_w2v = None
svd = None
if HAS_GENSIM:
    word2vec_model = Word2Vec(
        sentences=tokenized_texts,
        vector_size=100,
        window=5,
        min_count=1,
        workers=1,
        epochs=20
    )
    doc_w2v = np.vstack([mean_word2vec_vector(toks, word2vec_model) for toks in tokenized_texts])
else:
    # Fallback embedding backend when gensim is unavailable.
    max_components = min(100, X.shape[0] - 1, X.shape[1] - 1)
    if max_components >= 2:
        svd = TruncatedSVD(n_components=max_components, random_state=42)
        doc_w2v = svd.fit_transform(X)

method = st.selectbox('Search algorithm', ['TF-IDF', 'BM25', 'Word2Vec'])
query = st.text_input('Enter query', value='climate change')
top_k = st.slider('Top results', 3, 15, 5)

if st.button('Search'):
    if method == 'TF-IDF':
        qv = vec.transform([query])
        sims = cosine_similarity(qv, X).ravel()
        idxs = np.argsort(sims)[::-1][:top_k]
        scores = sims[idxs]
    elif method == 'BM25':
        ranked = bm25.rank(query, top_k=top_k)
        idxs = [i for _, i in ranked]
        scores = [s for s, _ in ranked]
    else:
        if HAS_GENSIM and word2vec_model is not None:
            qvec = mean_word2vec_vector(tokenize(query), word2vec_model).reshape(1, -1)
        elif svd is not None:
            qvec = svd.transform(vec.transform([query]))
        else:
            st.error('Word2Vec mode unavailable: install gensim (`pip install gensim`) or use TF-IDF/BM25.')
            st.stop()
        sims = cosine_similarity(qvec, doc_w2v).ravel()
        idxs = np.argsort(sims)[::-1][:top_k]
        scores = sims[idxs]

    out = pd.DataFrame({
        'score': scores,
        'headline': df.iloc[idxs]['headline'].values,
        'article_url': df.iloc[idxs]['article_url'].values,
        'snippet': df.iloc[idxs]['main_text'].str.slice(0, 250).values
    })
    st.dataframe(out, use_container_width=True)
