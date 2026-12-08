# 🎲 Probabilistic Language Models: N-Gram, Hidden Markov Model & Maximum Entropy

<p align="center">
  <a href="#english">English</a> | <a href="#türkçe">Türkçe</a>
</p>

---

## <a id="english"></a>🇬🇧 English

A Natural Language Processing (NLP) probabilistic language modeling and sequence/text classification pipeline built with **Python**, **NLTK**, **Pandas**, and **KaggleHub**. The script covers N-Gram conditional next-word probability estimation on IMDb movie reviews, Part-of-Speech (POS) tagging with a Hidden Markov Model (`HiddenMarkovModelTrainer`) on the `conll2000` corpus, and binary sentiment classification using a Maximum Entropy classifier (`MaxentClassifier`).

### 🔬 Pipeline Steps
1. **Text Preprocessing & Cleaning (IMDb 50K Reviews):** Downloads `lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`, extracts the `review` column, and applies regex-based normalization (lowercasing, HTML tag removal `<.*?>`, digit removal `\d+`, punctuation/special character stripping `[^\w\s]`, token length filter `> 2`, and English stopword removal via `nltk.corpus.stopwords`).
2. **N-Gram Language Modeling & Conditional Probability Estimation:** Tokenizes the first 500 cleaned IMDb reviews with `word_tokenize`, constructs unigram, bigram, and trigram frequency distributions using `nltk.util.ngrams` and `collections.Counter`, and computes conditional trigram probabilities $P(w_3 \mid w_1, w_2) = \frac{C(w_1, w_2, w_3)}{C(w_1, w_2)}$ for target queries such as `("i", "love", "you")` and `("one", "reviewers", "mentioned")`.
3. **Hidden Markov Model (HMM) POS Tagging (`conll2000`):** Downloads the `conll2000` tagged corpus (`train.txt`), trains a sequence tagger via `nltk.tag.hmm.HiddenMarkovModelTrainer`, and performs POS tagging on the sample sentence `"I like going to school"`.
4. **Maximum Entropy Sentiment Classification (`MaxentClassifier`):** Cleans the first 2,000 IMDb reviews (`review`) paired with `sentiment` labels, selects the top 1,000 most frequent tokens via `Counter.most_common(1000)`, encodes each review into boolean membership features (`has_<word>`), trains `MaxentClassifier` for `max_iter=10`, and predicts the sentiment of `"This movie was entertaining and well acted."`.

### 💻 Sample Output Structure
```text
('i', 'love') bigram'ı bulunamadı, olasılık hesaplanamıyor.
mentioned kelimesinin olma olasılığı : 1.0
train_data: [[('Confidence', 'NN'), ('in', 'IN'), ('the', 'DT'), ('pound', 'NN'), ('is', 'VBZ'), ('widely', 'RB'), ('expected', 'VBN'), ('to', 'TO'), ('take', 'VB'), ('another', 'DT'), ('sharp', 'JJ'), ('dive', 'NN'), ('if', 'IN'), ('trade', 'NN'), ('figures', 'NNS'), ('for', 'IN'), ('September', 'NNP'), (',', ','), ('due', 'JJ'), ('for', 'IN'), ('release', 'NN'), ('tomorrow', 'NN'), (',', ','), ('fail', 'VB'), ('to', 'TO'), ('show', 'VB'), ('a', 'DT'), ('substantial', 'JJ'), ('improvement', 'NN'), ('from', 'IN'), ('July', 'NNP'), ('and', 'CC'), ('August', 'NNP'), ("'s", 'POS'), ('near-record', 'JJ'), ('deficits', 'NNS'), ('.', '.')]]
  ==> Training (10 iterations)

      Iteration    Log Likelihood    Accuracy
      ---------------------------------------
             1          -0.69315        0.502
             2          -0.69315        0.502
             3          -0.69315        0.502
             4          -0.69315        0.502
             5          -0.69315        0.502
             6          -0.69315        0.502
             7          -0.69315        0.502
             8          -0.69315        0.502
             9          -0.69315        0.502
         Final          -0.69315        0.502
Tahmin: positive
```

### 🛠 Tech Stack & Configuration
- **Libraries & Tools:** Python, `nltk` (`word_tokenize`, `stopwords`, `ngrams`, `hmm.HiddenMarkovModelTrainer`, `MaxentClassifier`, `conll2000`), `pandas`, `kagglehub`, `collections` (`Counter`), `re`, `os`
- **Datasets & Corpora:**
  - IMDb 50K Movie Reviews (`lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`, `IMDB Dataset.csv`, `review` & `sentiment`; first 500 cleaned rows used for N-Gram frequencies, first 2,000 rows used for `MaxentClassifier`)
  - CoNLL-2000 Chunking/POS Corpus (`nltk.corpus.conll2000`, `train.txt`)
- **Text Preprocessing:** Lowercasing, HTML tag stripping (`<.*?>`), regex digit (`\d+`) and punctuation/non-word (`[^\w\s]`) removal, token length filter (`> 2`), and English stopword removal
- **Models & Parameters:**
  - **N-Gram Model:** Unigram (`n=1`), Bigram (`n=2`), and Trigram (`n=3`) counts with maximum likelihood conditional probability estimation
  - **HMM Tagger:** `HiddenMarkovModelTrainer().train(train_data)` on `conll2000` tagged sentences
  - **Maxent Classifier:** Boolean bag-of-words features (`has_<word>`) over top `1000` frequent tokens, trained with `MaxentClassifier.train(train_set, max_iter=10)`

---

## <a id="türkçe"></a>🇹🇷 Türkçe

**Python**, **NLTK**, **Pandas** ve **KaggleHub** kullanılarak hazırlanmış Doğal Dil İşleme (NLP) olasılıksal dil modelleme ve metin/dizi sınıflandırma çalışması. Kod; IMDb film yorumları üzerinde N-Gram koşullu kelime olasılığı hesaplamayı, `conll2000` derlemi üzerinde Gizli Markov Modeli (`HiddenMarkovModelTrainer`) ile sözcük türü etiketlemeyi (POS Tagging) ve Maksimum Entropi sınıflandırıcısı (`MaxentClassifier`) ile ikili duygu analizini kapsar.

### 🔬 İşlem Adımları
1. **Metin Ön İşleme ve Temizleme (IMDb 50K Yorumları):** `lakshmi25npathi/imdb-dataset-of-50k-movie-reviews` veri seti indirilir, `review` sütunu alınır ve regex tabanlı temizleme uygulanır (küçük harfe çevirme, HTML etiket temizliği `<.*?>`, rakam temizliği `\d+`, noktalama/özel karakter kaldırma `[^\w\s]`, 2 karakterden uzun kelime seçimi ve `nltk.corpus.stopwords` ile İngilizce stopword filtreleme).
2. **N-Gram Dil Modelleme ve Koşullu Olasılık Hesabı:** Temizlenmiş ilk 500 IMDb yorumu `word_tokenize` ile kelimelere ayrılır; `nltk.util.ngrams` ve `collections.Counter` kullanılarak unigram, bigram ve trigram frekans dağılımları çıkarılır ve `("i", "love", "you")` ile `("one", "reviewers", "mentioned")` gibi diziler için koşullu olasılık $P(w_3 \mid w_1, w_2) = \frac{C(w_1, w_2, w_3)}{C(w_1, w_2)}$ hesaplanır.
3. **Gizli Markov Modeli (HMM) ile POS Etiketleme (`conll2000`):** Etiketli `conll2000` veri seti (`train.txt`) indirilir, `nltk.tag.hmm.HiddenMarkovModelTrainer` ile HMM etiketleyici eğitilir ve örnek `"I like going to school"` cümlesi üzerinde sözcük türü etiketlemesi yapılır.
4. **Maksimum Entropi ile Duygu Sınıflandırması (`MaxentClassifier`):** İlk 2.000 IMDb yorumu (`review`) temizlenip `sentiment` etiketleriyle eşleştirilir, `Counter.most_common(1000)` ile en sık geçen 1.000 kelime seçilir, her yorum ikili özellik sözlüğüne (`has_<word>`) dönüştürülür, `MaxentClassifier` `max_iter=10` ile eğitilir ve `"This movie was entertaining and well acted."` cümlesi için duygu tahmini üretilir.

### 💻 Örnek Çıktı Yapısı
```text
('i', 'love') bigram'ı bulunamadı, olasılık hesaplanamıyor.
mentioned kelimesinin olma olasılığı : 1.0
train_data: [[('Confidence', 'NN'), ('in', 'IN'), ('the', 'DT'), ('pound', 'NN'), ('is', 'VBZ'), ('widely', 'RB'), ('expected', 'VBN'), ('to', 'TO'), ('take', 'VB'), ('another', 'DT'), ('sharp', 'JJ'), ('dive', 'NN'), ('if', 'IN'), ('trade', 'NN'), ('figures', 'NNS'), ('for', 'IN'), ('September', 'NNP'), (',', ','), ('due', 'JJ'), ('for', 'IN'), ('release', 'NN'), ('tomorrow', 'NN'), (',', ','), ('fail', 'VB'), ('to', 'TO'), ('show', 'VB'), ('a', 'DT'), ('substantial', 'JJ'), ('improvement', 'NN'), ('from', 'IN'), ('July', 'NNP'), ('and', 'CC'), ('August', 'NNP'), ("'s", 'POS'), ('near-record', 'JJ'), ('deficits', 'NNS'), ('.', '.')]]
  ==> Training (10 iterations)

      Iteration    Log Likelihood    Accuracy
      ---------------------------------------
             1          -0.69315        0.502
             2          -0.69315        0.502
             3          -0.69315        0.502
             4          -0.69315        0.502
             5          -0.69315        0.502
             6          -0.69315        0.502
             7          -0.69315        0.502
             8          -0.69315        0.502
             9          -0.69315        0.502
         Final          -0.69315        0.502
Tahmin: positive
```

### 🛠 Teknoloji Yığını ve Yapılandırma
- **Kütüphaneler ve Araçlar:** Python, `nltk` (`word_tokenize`, `stopwords`, `ngrams`, `hmm.HiddenMarkovModelTrainer`, `MaxentClassifier`, `conll2000`), `pandas`, `kagglehub`, `collections` (`Counter`), `re`, `os`
- **Veri Setleri ve Derlemler:**
  - IMDb 50K Film Yorumları (`lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`, `IMDB Dataset.csv`, `review` ve `sentiment`; N-Gram frekansları için ilk 500 temizlenmiş satır, `MaxentClassifier` için ilk 2.000 satır)
  - CoNLL-2000 Sözcük Türü (POS) Derlemi (`nltk.corpus.conll2000`, `train.txt`)
- **Metin Ön İşleme:** Küçük harfe çevirme, HTML etiket temizliği (`<.*?>`), regex ile rakam (`\d+`) ve noktalama/özel karakter (`[^\w\s]`) temizliği, 2 karakterden uzun kelime seçimi ve İngilizce stopword filtreleme
- **Modeller ve Parametreler:**
  - **N-Gram Modeli:** Unigram (`n=1`), Bigram (`n=2`) ve Trigram (`n=3`) sayımları ile en çok olabilirlik (MLE) koşullu olasılık hesabı
  - **HMM Etiketleyici:** `conll2000` etiketli cümleleri üzerinde `HiddenMarkovModelTrainer().train(train_data)`
  - **Maxent Sınıflandırıcı:** En sık geçen `1000` kelime üzerinden ikili kelime varlığı özellikleri (`has_<word>`), `MaxentClassifier.train(train_set, max_iter=10)` ile eğitim