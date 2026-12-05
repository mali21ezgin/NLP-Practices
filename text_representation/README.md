# 📝 NLP Text Representation: Bag-of-Words, TF-IDF, Word2Vec, FastText & BERT

<p align="center">
  <a href="#english">English</a> | <a href="#türkçe">Türkçe</a>
</p>

---

## <a id="english"></a>🇬🇧 English

A Natural Language Processing (NLP) text representation and word embedding pipeline built with **Python**, **Scikit-Learn**, **Gensim**, **NLTK**, and **HuggingFace Transformers (`torch`)**. The script covers Bag-of-Words (`CountVectorizer` with unigram, bigram, and trigram configurations), `TfidfVectorizer` with mean-score term ranking, static word embeddings (`Word2Vec` and `FastText`) with 2D/3D `PCA` and `KMeans` clustering visualizations, and contextual token embeddings via pretrained `bert-base-uncased`.

### 🔬 Pipeline Steps
1. **Bag-of-Words (Custom Turkish Corpus):** Vectorizes 101 short Turkish animal-habitat pairs using `CountVectorizer()`, extracts the vocabulary (`get_feature_names_out()`), and converts the sparse matrix into a dense BoW array (`toarray()`).
2. **Bag-of-Words (SMS Spam Collection):** Downloads `uciml/sms-spam-collection-dataset`, cleans `v2` messages (lowercasing, digit/punctuation removal, length `> 2`, English stopword removal), and builds a document-term `DataFrame` on the first 100 cleaned rows via `CountVectorizer()`.
3. **TF-IDF Vectorization (Turkish Descriptive Sentences):** Computes TF-IDF weights across 10 Turkish animal sentences using `TfidfVectorizer()`, constructs a feature `DataFrame`, and calculates mean TF-IDF scores per term (`mean(axis=0)`).
4. **TF-IDF Term Ranking (IMDb 50K Reviews):** Loads `lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`, applies text cleaning, fits `TfidfVectorizer(max_features=5000)`, and ranks the top 5,000 features by descending mean TF-IDF score.
5. **N-Gram Extraction (Unigram, Bigram & Trigram):** Extracts the top 100 features on cleaned IMDb reviews across three `CountVectorizer` configurations: `ngram_range=(1,1)` (unigrams), `ngram_range=(2,2)` (bigrams), and `ngram_range=(3,3)` (trigrams).
6. **Static Word Embeddings & 2D PCA (`Word2Vec` & `FastText`):** Tokenizes 100 Turkish animal/nature sentences with `simple_preprocess`, trains CBOW (`sg=0`) `Word2Vec` and `FastText` models (`vector_size=50`, `window=5`, `min_count=1`), and projects word vectors into 2D space using `PCA(n_components=2)`.
7. **FastText Clustering & 3D PCA (IMDb Reviews):** Trains a `FastText` model on cleaned IMDb reviews, clusters the top 500 most frequent word vectors with `KMeans(n_clusters=2)`, projects both vectors and cluster centroids via `PCA(n_components=3)`, and plots a 3D scatter visualization.
8. **Contextual Embeddings (`bert-base-uncased`):** Tokenizes an English sentence with `AutoTokenizer.from_pretrained("bert-base-uncased")` (`return_tensors="pt"`), runs inference under `torch.no_grad()` via `AutoModel`, and extracts the `[CLS]` token vector (`last_hidden_state[0,0,:].numpy()`).

### 🖼 Visualizations

#### 3D PCA & KMeans Clustering (FastText - IMDb Reviews)
![FastText 3D PCA + KMeans](./images/FastText_3D_PCA+KMeans.png)

#### 2D KMeans Clustering Comparisons (K=2, K=4, K=5)
![KMeans K=2 2D PCA](./images/k_means =2_n_components=2.png)
![KMeans K=4 2D PCA](./images/k_means =4_n_components=2.png)
![KMeans K=5 2D PCA](./images/k_means =5_n_components=2.png)

#### Word2Vec & FastText 2D PCA Embeddings (Turkish Sentences)
![Word2Vec 50d 2D PCA](./images/Word2Vec_vector_size=50_.png)
![FastText 50d 2D PCA](./images/FastText_vector_size=50_.png)
![Word2Vec 100d 2D PCA](./images/Word2Vec_vector_size=100_.png)
![FastText 100d 2D PCA](./images/FastText_vector_size=100_.png)
![Word2Vec 2d 2D PCA](./images/Word2Vec_vector_size=2_.png)
![FastText 2d 2D PCA](./images/FastText_vector_size=2_.png)

### 💻 Sample Output Structure
```text
kelime kumesi : [...]
vector kumesi : [...]
unigram features = [...]
bigram features = [...]
trigram features = [...]
Metin temsili : [-0.14506094 -0.34342238 -0.57433999 ... -0.33405849  0.5098533 ]
```

### 🛠 Tech Stack & Configuration
- **Libraries & Tools:** Python, `scikit-learn` (`CountVectorizer`, `TfidfVectorizer`, `PCA`, `KMeans`), `gensim` (`Word2Vec`, `FastText`, `simple_preprocess`), `transformers` (`AutoTokenizer`, `AutoModel`), `torch`, `nltk` (`stopwords`), `pandas`, `matplotlib`, `kagglehub`, `re`, `os`
- **Datasets & Corpora:** Custom Turkish animal/habitat sentences (100 short documents & 100 descriptive sentences), SMS Spam Collection (`uciml/sms-spam-collection-dataset`, `spam.csv`, `latin1`, `v2`, first 100 cleaned rows), and IMDb 50K Movie Reviews (`lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`, `IMDB Dataset.csv`, `review`)
- **Text Preprocessing:** Lowercasing, regex digit (`\d+`) and punctuation/non-word (`[^\w\s]`) removal, token length filter (`> 2`), English stopword filtering, and `simple_preprocess` tokenization
- **Vectorization & Embeddings:**
  - `CountVectorizer` (unigram `(1,1)`, bigram `(2,2)`, trigram `(3,3)`, `max_features=100`)
  - `TfidfVectorizer` (`max_features=5000`, sorted descending by mean TF-IDF score)
  - `Word2Vec` & `FastText` (`vector_size=50` in active script; `vector_size=2` and `100` also evaluated in visual experiments, `window=5`, `min_count=1`, `sg=0`)
  - `KMeans` & `PCA` (`n_clusters=2` in active script; `K=2, 4, 5` evaluated in 2D PCA plots, top `500` words projected via `PCA(n_components=3)`)
  - `bert-base-uncased` (`return_tensors="pt"`, `torch.no_grad()`, `[CLS]` token representation via `last_hidden_state[0,0,:].numpy()`)

---

## <a id="türkçe"></a>🇹🇷 Türkçe

**Python**, **Scikit-Learn**, **Gensim**, **NLTK** ve **HuggingFace Transformers (`torch`)** kullanılarak hazırlanmış Doğal Dil İşleme (NLP) metin temsili ve kelime gömme (word embedding) çalışması. Kod; Bag-of-Words (`CountVectorizer` ile unigram, bigram ve trigram yapıları), ortalama skor sıralamalı `TfidfVectorizer`, statik kelime vektörleri (`Word2Vec` ve `FastText`) üzerinde 2B/3B `PCA` ve `KMeans` kümeleme görselleştirmeleri ile önceden eğitilmiş `bert-base-uncased` modeli üzerinden bağlamsal token temsillerini kapsar.

### 🔬 İşlem Adımları
1. **Bag-of-Words (Özel Türkçe Veri Seti):** 101 kısa Türkçe hayvan-ortam ifadesi `CountVectorizer()` ile vektörleştirilir, kelime dağarcığı (`get_feature_names_out()`) çıkarılır ve matris yoğun BoW dizisine (`toarray()`) dönüştürülür.
2. **Bag-of-Words (SMS Spam Collection):** `uciml/sms-spam-collection-dataset` veri seti indirilir, `v2` mesajları temizlenir (küçük harfe çevirme, rakam/noktalama temizliği, uzunluk `> 2`, İngilizce stopword filtreleme) ve ilk 100 temizlenmiş satır üzerinde `CountVectorizer()` ile doküman-terim `DataFrame`'i oluşturulur.
3. **TF-IDF Vektörleştirme (Türkçe Açıklayıcı Cümleler):** 10 Türkçe hayvan cümlesi üzerinde `TfidfVectorizer()` ile TF-IDF ağırlıkları hesaplanır, özellik tablosu (`DataFrame`) kurulur ve her terimin ortalama TF-IDF değeri (`mean(axis=0)`) çıkarılır.
4. **TF-IDF Terim Sıralaması (IMDb 50K Yorumları):** `lakshmi25npathi/imdb-dataset-of-50k-movie-reviews` veri seti yüklenir, metin temizliği uygulanır, `TfidfVectorizer(max_features=5000)` eğitilir ve en yüksek ortalama TF-IDF skoruna sahip 5.000 terim azalan sırada listelenir.
5. **N-Gram Çıkarımı (Unigram, Bigram ve Trigram):** Temizlenmiş IMDb yorumları üzerinde üç ayrı `CountVectorizer` yapılandırmasıyla en sık geçen 100 özellik çıkarılır: `ngram_range=(1,1)` (unigram), `ngram_range=(2,2)` (bigram) ve `ngram_range=(3,3)` (trigram).
6. **Statik Kelime Gömmeleri ve 2B PCA (`Word2Vec` & `FastText`):** 100 Türkçe hayvan/doğa cümlesi `simple_preprocess` ile tokenize edilir, CBOW (`sg=0`) mimarisiyle `Word2Vec` ve `FastText` modelleri (`vector_size=50`, `window=5`, `min_count=1`) eğitilir ve kelime vektörleri `PCA(n_components=2)` ile 2 boyutlu uzaya indirgenir.
7. **FastText Kümeleme ve 3B PCA (IMDb Yorumları):** Temizlenmiş IMDb yorumları üzerinde `FastText` modeli eğitilir, en sık geçen 500 kelimenin vektörleri `KMeans(n_clusters=2)` ile kümelenir, vektörler ve küme merkezleri `PCA(n_components=3)` ile 3 boyutlu uzayda görselleştirilir.
8. **Bağlamsal Gömmeler (`bert-base-uncased`):** Örnek İngilizce cümle `AutoTokenizer.from_pretrained("bert-base-uncased")` (`return_tensors="pt"`) ile tokenize edilir, `torch.no_grad()` altında `AutoModel` ile çalıştırılır ve `[CLS]` token temsili (`last_hidden_state[0,0,:].numpy()`) elde edilir.

### 🖼 Görseller

#### 3B PCA ve KMeans Kümeleme (FastText - IMDb Yorumları)
![FastText 3D PCA + KMeans](./images/FastText_3D_PCA+KMeans.png)

#### 2B KMeans Kümeleme Karşılaştırmaları (K=2, K=4, K=5)
![KMeans K=2 2D PCA](./images/k_means =2_n_components=2.png)
![KMeans K=4 2D PCA](./images/k_means =4_n_components=2.png)
![KMeans K=5 2D PCA](./images/k_means =5_n_components=2.png)

#### Word2Vec ve FastText 2B PCA Gömme Grafikleri (Türkçe Cümleler)
![Word2Vec 50d 2D PCA](./images/Word2Vec_vector_size=50_.png)
![FastText 50d 2D PCA](./images/FastText_vector_size=50_.png)
![Word2Vec 100d 2D PCA](./images/Word2Vec_vector_size=100_.png)
![FastText 100d 2D PCA](./images/FastText_vector_size=100_.png)
![Word2Vec 2d 2D PCA](./images/Word2Vec_vector_size=2_.png)
![FastText 2d 2D PCA](./images/FastText_vector_size=2_.png)

### 💻 Örnek Çıktı Yapısı
```text
kelime kumesi : [...]
vector kumesi : [...]
unigram features = [...]
bigram features = [...]
trigram features = [...]
Metin temsili : [-0.14506094 -0.34342238 -0.57433999 ... -0.33405849  0.5098533 ]
```

### 🛠 Teknoloji Yığını ve Yapılandırma
- **Kütüphaneler ve Araçlar:** Python, `scikit-learn` (`CountVectorizer`, `TfidfVectorizer`, `PCA`, `KMeans`), `gensim` (`Word2Vec`, `FastText`, `simple_preprocess`), `transformers` (`AutoTokenizer`, `AutoModel`), `torch`, `nltk` (`stopwords`), `pandas`, `matplotlib`, `kagglehub`, `re`, `os`
- **Veri Setleri ve Metinler:** Özel Türkçe hayvan/ortam cümleleri (100 kısa doküman ve 100 açıklayıcı cümle), SMS Spam Collection (`uciml/sms-spam-collection-dataset`, `spam.csv`, `latin1`, `v2`, ilk 100 temizlenmiş satır) ve IMDb 50K Film Yorumları (`lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`, `IMDB Dataset.csv`, `review`)
- **Metin Ön İşleme:** Küçük harfe çevirme, regex ile rakam (`\d+`) ve noktalama/özel karakter (`[^\w\s]`) temizliği, 2 karakterden uzun kelime seçimi, İngilizce stopword filtreleme ve `simple_preprocess` tokenizasyonu
- **Vektörleştirme ve Embedding:**
  - `CountVectorizer` (unigram `(1,1)`, bigram `(2,2)`, trigram `(3,3)`, `max_features=100`)
  - `TfidfVectorizer` (`max_features=5000`, ortalama TF-IDF skoruna göre azalan sıralama)
  - `Word2Vec` ve `FastText` (aktif kodda `vector_size=50`; görsel deneylerde `vector_size=2` ve `100` boyutları da test edilmiştir, `window=5`, `min_count=1`, `sg=0`)
  - `KMeans` ve `PCA` (aktif kodda `n_clusters=2`; 2B PCA grafiklerinde `K=2, 4, 5` küme sayıları karşılaştırılmış, en sık geçen `500` kelime `PCA(n_components=3)` ile 3B uzaya indirgenmiştir)
  - `bert-base-uncased` (`return_tensors="pt"`, `torch.no_grad()`, `last_hidden_state[0,0,:].numpy()` ile `[CLS]` token temsili)