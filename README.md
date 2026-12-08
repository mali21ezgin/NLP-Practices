# 🗣️ Natural Language Processing (NLP) Practices

<p align="center">
  <a href="#english">English</a> | <a href="#türkçe">Türkçe</a>
</p>

---

## <a id="english"></a>🇬🇧 English

This repository contains structured Natural Language Processing (NLP) exercises, text vectorization pipelines, static/contextual word embedding experiments, and clustering visualizations built with Python.

### 📂 Repository Structure

- **[`text_representation/`](./text_representation/)**: Comprehensive text representation and word embedding pipeline covering Bag-of-Words (`CountVectorizer` with unigram, bigram, and trigram configurations), `TfidfVectorizer` with mean-score term ranking, static word embeddings (`Word2Vec` and `FastText`) with 2D/3D `PCA` and `KMeans` (`K=2, 4, 5`) clustering visualizations, and contextual token embeddings via pretrained `bert-base-uncased` (`[CLS]` vector extraction with PyTorch), evaluated across custom Turkish animal/habitat sentences, the SMS Spam Collection (`spam.csv`), and IMDb 50K Movie Reviews (`IMDB Dataset.csv`).
- **[`probabilistic_language_models/`](./probabilistic_language_models/)**: Probabilistic language modeling and sequence classification exercises in NLTK, covering unigram/bigram/trigram frequency and conditional probability estimation on cleaned IMDb reviews, part-of-speech tagging via `HiddenMarkovModelTrainer` on the `conll2000` corpus, and sentiment classification experiments with `MaxentClassifier` on a 2,000-review IMDb subset.

### 🛠 Tech Stack & Tools
- **Programming Language:** Python 3
- **NLP & Vectorization:** Scikit-Learn (`CountVectorizer`, `TfidfVectorizer`, `PCA`, `KMeans`), Gensim (`Word2Vec`, `FastText`, `simple_preprocess`), NLTK (`stopwords`, `word_tokenize`, `ngrams`, `HiddenMarkovModelTrainer`, `MaxentClassifier`, `conll2000`), HuggingFace Transformers (`AutoTokenizer`, `AutoModel` - `bert-base-uncased`)
- **Deep Learning & Tensor Operations:** PyTorch (`torch`)
- **Data Processing & Datasets:** Pandas, NumPy, Regular Expressions (`re`), KaggleHub (`kagglehub`)
- **Data Visualization:** Matplotlib (`matplotlib.pyplot` - 2D & 3D scatter projections)
- **Version Control:** Git, GitHub, GitHub Desktop

---

## <a id="türkçe"></a>🇹🇷 Türkçe

Bu repo, Python kullanılarak geliştirilmiş yapılandırılmış Doğal Dil İşleme (NLP) egzersizlerini, metin vektörleştirme boru hatlarını, statik/bağlamsal kelime gömme (word embedding) deneylerini ve kümeleme görselleştirmelerini içermektedir.

### 📂 Depo Yapısı

- **[`text_representation/`](./text_representation/)**: Bag-of-Words (`CountVectorizer` ile unigram, bigram ve trigram yapıları), ortalama skor sıralamalı `TfidfVectorizer`, statik kelime gömme modelleri (`Word2Vec` ve `FastText`) üzerinde 2B/3B `PCA` ve `KMeans` (`K=2, 4, 5`) kümeleme görselleştirmeleri ile önceden eğitilmiş `bert-base-uncased` modeli üzerinden bağlamsal token temsillerini (PyTorch ile `[CLS]` vektör çıkarımı) kapsayan metin temsili boru hattı; özel Türkçe hayvan/ortam cümleleri, SMS Spam Collection (`spam.csv`) ve IMDb 50K Film Yorumları (`IMDB Dataset.csv`) veri setleri üzerinde uygulanmıştır.
- **[`probabilistic_language_models/`](./probabilistic_language_models/)**: NLTK ile olasılıksal dil modelleme ve sıralı sınıflandırma alıştırmaları; temizlenmiş IMDb yorumları üzerinde unigram/bigram/trigram frekans ve koşullu olasılık hesapları, `conll2000` veri seti üzerinde `HiddenMarkovModelTrainer` ile tür (POS) etiketleme ve 2.000 yorumluk IMDb alt kümesinde `MaxentClassifier` duygu analizi denemelerini kapsar.

### 🛠 Teknoloji Yığını ve Araçlar
- **Programlama Dili:** Python 3
- **NLP ve Vektörleştirme:** Scikit-Learn (`CountVectorizer`, `TfidfVectorizer`, `PCA`, `KMeans`), Gensim (`Word2Vec`, `FastText`, `simple_preprocess`), NLTK (`stopwords`, `word_tokenize`, `ngrams`, `HiddenMarkovModelTrainer`, `MaxentClassifier`, `conll2000`), HuggingFace Transformers (`AutoTokenizer`, `AutoModel` - `bert-base-uncased`)
- **Derin Öğrenme ve Tensör İşlemleri:** PyTorch (`torch`)
- **Veri İşleme ve Veri Setleri:** Pandas, NumPy, Düzenli İfadeler (`re`), KaggleHub (`kagglehub`)
- **Veri Görselleştirme:** Matplotlib (`matplotlib.pyplot` - 2B ve 3B dağılım grafikleri)
- **Versiyon Kontrolü:** Git, GitHub, GitHub Desktop