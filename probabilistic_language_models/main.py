##ngram imbd

import pandas as pd
import os 
import matplotlib.pyplot as plt
import kagglehub
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.util import ngrams
import nltk 
from collections import Counter


# Download latest version
path = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")

print("Path to dataset files:", path)

file_path = os.path.join(path, "IMDB Dataset.csv")

df = pd.read_csv(file_path)

documents = df["review"]

nltk.download("stopwords")
stop_words_eng = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\d+","",text)
    text = re.sub(r"[^\w\s]", "",text)



    filtered = []    
    for word in text.split():
        if len(word) > 2 and word not in stop_words_eng:
            filtered.append(word)
    text = " ".join(filtered)
    return text

cleaned_doc =[]
for row in documents:
    cleaned_doc.append(clean_text(row))




tokens = []
for sentence in cleaned_doc[:500]:
    tokens.append(word_tokenize(sentence))
    
    
unigrams = []
for token in tokens:
    unigrams.extend(ngrams(token,1))
unigrams_freq = Counter(unigrams)
    
bigrams = []
for token in tokens:
    bigrams.extend(ngrams(token,2))
bigrams_freq = Counter(bigrams)
    
trigrams = []
for token in tokens:
    trigrams.extend(ngrams(token,3))
trigrams_freq = Counter(trigrams)


bigram = ("i","love")
trigram = ("i","love","you")
if bigrams_freq[bigram]:
    prob_you = trigrams_freq[trigram]/ bigrams_freq[bigram]
    print(f"you kelimesinin olma olasılığı : {prob_you}")
else:
    print(f"{bigram} bigram'ı bulunamadı, olasılık hesaplanamıyor.")
    
    
trigram2 = ("one","reviewers","mentioned")
bigram2 = ("one","reviewers")
if bigrams_freq[bigram2]:
    prob_you2 = trigrams_freq[trigram2]/ bigrams_freq[bigram2]
    print(f"mentioned kelimesinin olma olasılığı : {prob_you2}")
else:
    print(f"{bigram2} bigram'ı bulunamadı, olasılık hesaplanamıyor.")
    
    
# %% hidden markov model
import nltk
from nltk.tag import hmm
from nltk.corpus import conll2000

nltk.download("conll2000")

train_data = conll2000.tagged_sents("train.txt")
test_data = conll2000.tagged_sents("train.txt")

print(f"train_data: {train_data[:1]}")

trainer = hmm.HiddenMarkovModelTrainer()
hmm_tagger = trainer.train(train_data)

test_sentence = "I like going to school".split()
tags = hmm_tagger.tag(test_sentence)

# %%
import os
import re
import nltk
import pandas as pd

from nltk.classify import MaxentClassifier
import kagglehub
from collections import Counter
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download latest version
path = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")

print("Path to dataset files:", path)

file_path = os.path.join(path, "IMDB Dataset.csv")

df = pd.read_csv(file_path)

stop_words_eng = set(stopwords.words("english"))

X= df["review"][:2000]
y = df["sentiment"][:2000]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\d+","",text)
    text = re.sub(r"[^\w\s]", "",text)



    filtered = []    
    for word in text.split():
        if len(word) > 2 and word not in stop_words_eng:
            filtered.append(word)
    text = " ".join(filtered)
    return text

cleaned_doc_X =[]
for row in X:
    cleaned_doc_X.append(clean_text(row))
    
    




words = []
for word in cleaned_doc_X:
    words.extend(word_tokenize(word))

word_counts = Counter(words)
word_features = []
for word,_ in word_counts.most_common(1000):
    word_features.append(word)


train_set = []
for review, sentiment in zip(cleaned_doc_X,y):
    tokens = set(word_tokenize(review))
    features = {}
    for word in word_features:
        features[f"has_{word}"] = word in tokens
    train_set.append((features, sentiment))

classifier = MaxentClassifier.train(train_set, max_iter = 10)

test_review = clean_text("This movie was entertaining and well acted.")
test_tokens = set(word_tokenize(test_review))
test_features = {}
for word in word_features:
    test_features[f"has_{word}"] = (word in test_tokens)
print("Tahmin:", classifier.classify(test_features))
    
