# Selected projects

## Group work at UChicago

These five projects were team efforts. The results reflect our collective work.

- [When does a lane map need an update?](https://github.com/VictorCheng315/VictorCheng315/tree/main/projects/map-change-detection) (University of Chicago × HERE Technologies)

- [Retail coupons and incremental spending](https://github.com/VictorCheng315/VictorCheng315/blob/main/projects/coupon-causality/README.md)
- [Chicago 311 resolution times](https://github.com/VictorCheng315/VictorCheng315/blob/main/projects/chicago-311/README.md)
- [107-class image classification](https://github.com/VictorCheng315/VictorCheng315/blob/main/projects/image-classification/README.md)
- [Street-level geolocation and synthetic image detection](https://github.com/VictorCheng315/VictorCheng315/blob/main/projects/streetview-geolocation/README.md)

## News search, retrieval and question answering

Selected original Python files from my UChicago NLP coursework. This index was prepared with AI assistance. The source files are unchanged. Course prompts, notebooks, article datasets and model weights are excluded. Supply your own licensed data. Run commands from the corresponding subdirectory in a separate Python environment.

### [Comparing search methods](news-search/news_search_app.py)

Compare TF-IDF, a custom BM25 implementation and Word2Vec on the same query. Provide news_dataset.csv with headline, main_text and article_url. Install streamlit, pandas, numpy, scikit-learn and gensim. Run `streamlit run news_search_app.py`.

### [Semantic news search](semantic-search/streamlit_search_app.py)

Explore BGE embeddings and Qdrant vector retrieval. Supply train.csv and test.csv with Class Index, Title and Description in AG News format. Install streamlit, pandas, numpy, sentence-transformers and qdrant-client. Run `streamlit run streamlit_search_app.py`. The first run downloads embedding weights.

### [Retrieval and answer evaluation](news-rag/rag_pipeline.py)

This module exposes retrieval, generation, citation checks and faithfulness evaluation. Compare generate_without_rag with rag_answer using the same question. Supply data/scraped_news.csv with article_id, title and text. Install numpy, pandas, langchain-text-splitters, qdrant-client and sentence-transformers. Start local Ollama with phi3:mini available. Import rag_pipeline from Python. This is a library, not the original notebook or a hosted service.

