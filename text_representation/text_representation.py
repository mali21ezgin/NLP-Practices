from sklearn.feature_extraction.text import CountVectorizer

documents = [
    "kedi bahçede",
    "kedi evde",
    "köpek parkta",
    "kuş ağaçta",
    "balık akvaryumda",
    "tavşan kafeste",
    "at ahırda",
    "inek çayırda",
    "koyun merada",
    "keçi kayalıkta",
    "tavuk kümeste",
    "horoz çitlerde",
    "ördek gölette",
    "kaz su kenarında",
    "sincap dalda",
    "kirpi çalıda",
    "kaplumbağa taşta",
    "kurbağa sazlıkta",
    "arı çiçekte",
    "kelebek bahçede",
    "karınca toprakta",
    "arı kovanında",
    "baykuş ormanda",
    "kartal kayalıkta",
    "güvercin çatıda",
    "martı sahilde",
    "karga duvarda",
    "serçe pencere önünde",
    "leylek bacada",
    "yılan kayada",
    "kertenkele duvarda",
    "ayı mağarada",
    "kurt ormanda",
    "tilki çalılıkta",
    "geyik ormanda",
    "deve çölde",
    "fil savanda",
    "aslan kayalıkta",
    "maymun ağaçta",
    "penguen buzda",
    "yunus denizde",
    "balina okyanusta",
    "ahtapot kayalıkta",
    "yengeç kumsalda",
    "deniz yıldızı kıyıda",
    "kedi balkonda",
    "köpek kapı önünde",
    "kuş telde",
    "tavşan bahçede",
    "sincap parkta",
    "ördek havuzda",
    "kedi koltukta",
    "köpek halıda",
    "kuş kafeste",
    "kedi masada",
    "köpek yatakta",
    "kedi pencere kenarında",
    "köpek bahçede",
    "kuş bahçede",
    "kedi gölgede",
    "köpek güneş altında",
    "arı papatyada",
    "kelebek yaprakta",
    "karınca yolda",
    "kedi çimende",
    "köpek çimende",
    "kuş dalda",
    "kedi duvar üstünde",
    "köpek patikada",
    "tavşan çimende",
    "sincap çam ağacında",
    "kurbağa yaprakta",
    "ördek çayda",
    "martı dalgada",
    "balık derede",
    "yengeç kayada",
    "kedi merdivende",
    "köpek veranda da",
    "kuş çatı kenarında",
    "kedi saksı yanında",
    "köpek top başında",
    "tavşan havuç başında",
    "arı kovanda",
    "kelebek çiçekte",
    "kedi kapıda",
    "köpek kulübede",
    "kuş yuvasında",
    "at çayırda",
    "inek ahırda",
    "koyun tepede",
    "keçi yamaçta",
    "tavuk bahçede",
    "horoz avlu da",
    "kaz çayırda",
    "kedi halıda",
    "köpek koltukta",
    "kuş ağaç başında",
    "sincap duvar üstünde",
    "kurbağa gölette",
    "kedi sandalyede",
    "köpek kumda",
]

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(documents)

features_names = vectorizer.get_feature_names_out()

print(f"kelime kumesi : {features_names}")

vector_temsili = X.toarray()
print(f"vector kumesi : {vector_temsili}")



# %%

import kagglehub
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import os 
import re
import nltk 
from nltk.corpus import stopwords

nltk.download("stopwords")
stop_words_eng = set(stopwords.words("english"))

# Download latest version
path = kagglehub.dataset_download("uciml/sms-spam-collection-dataset")

print("Path to dataset files:", path)

file_path = os.path.join(path, "spam.csv")

df = pd.read_csv(file_path, encoding="latin1")

X = df["v2"]



def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+","",text)
    text = re.sub(r"[^\w\s]", "",text)


    filtered = []    
    for word in text.split():
        if len(word) > 2 and word not in stop_words_eng:
            filtered.append(word)
    text = " ".join(filtered)
    return text

cleaned_doc =[]
for row in X:
    cleaned_doc.append(clean_text(row))
    
    
vectorizer = CountVectorizer()

X_vect = vectorizer.fit_transform(cleaned_doc[:100])

features_names = vectorizer.get_feature_names_out()

vector_temsil = X_vect.toarray()
print(f"vector temsil : {vector_temsil}")

db_row = pd.DataFrame(data = vector_temsil,columns = features_names)

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd 

documents = [
    "Kedi çok sevimli bir hayvandır.",
    "Kedi ve köpekler çok sevimli hayvanlardır.",
    "Kuşlar gökyüzünde hızlı uçarlar.",
    "Balıklar suda sessizce yüzerler.",
    "Atlar hızlı koşan güçlü hayvanlardır.",
    "Koyunlar ve keçiler otlakta gezerler.",
    "Arılar çiçeklerden bal toplarlar.",
    "Tavuklar ve horozlar bahçede dolaşırlar.",
    "Tavşanlar havuç yemeyi çok severler.",
    "Yunuslar denizde yaşayan zeki hayvanlardır.",
]
#vektorleri tanimla

vectorizer = TfidfVectorizer()



# metinleri sayisal hale getir

X = vectorizer.fit_transform(documents)
#kelime kumesini incele
features_names = vectorizer.get_feature_names_out()
print(f"features  names : {features_names} ")
#vektor temsilini incele
vector_temsil = X.toarray()
print(vector_temsil)
db_row = pd.DataFrame(data = vector_temsil, columns=features_names)


# tf idf mean value
tf_idf = db_row.mean(axis=0)

# %%
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd 
import kagglehub
from nltk.corpus import stopwords

# Download latest version
path = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")

print("Path to dataset files:", path)

file_path = os.path.join(path, "IMDB Dataset.csv")

df = pd.read_csv(file_path)
X = df.review

stop_words_eng = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+","",text)
    text = re.sub(r"[^\w\s]", "",text)


    filtered = []    
    for word in text.split():
        if len(word) > 2 and word not in stop_words_eng:
            filtered.append(word)
    text = " ".join(filtered)
    return text

cleaned_doc =[]
for row in X:
    cleaned_doc.append(clean_text(row))

vectorizer = TfidfVectorizer(max_features=5000)
X_vect = vectorizer.fit_transform(df.review)

features_names = vectorizer.get_feature_names_out()
print(features_names)

tfidf_score = X_vect.mean(axis=0).A1

df_tfidf = pd.DataFrame({"word": features_names, "tfidf_score":tfidf_score})
df_tfidf_sorted = df_tfidf.sort_values(by= "tfidf_score", ascending=False)
print(df_tfidf_sorted)

# %%
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd 
import kagglehub
from nltk.corpus import stopwords
import os 

# Download latest version
path = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")

print("Path to dataset files:", path)

file_path = os.path.join(path, "IMDB Dataset.csv")

df = pd.read_csv(file_path)
X = df.review

stop_words_eng = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+","",text)
    text = re.sub(r"[^\w\s]", "",text)


    filtered = []    
    for word in text.split():
        if len(word) > 2 and word not in stop_words_eng:
            filtered.append(word)
    text = " ".join(filtered)
    return text

cleaned_doc =[]
for row in X:
    cleaned_doc.append(clean_text(row))
    
vectorizer_unigram = CountVectorizer(max_features=100, ngram_range=(1,1))
X_unigram = vectorizer_unigram.fit_transform(cleaned_doc)
unigram_features = vectorizer_unigram.get_feature_names_out()
print(f"unigram features = {unigram_features}")


vectorizer_bigram = CountVectorizer(max_features=100, ngram_range=(2,2))
X_bigram = vectorizer_bigram.fit_transform(cleaned_doc)
bigram_features = vectorizer_bigram.get_feature_names_out()
print(f"bigram features = {bigram_features}")

vectorizer_trigram = CountVectorizer(max_features=100, ngram_range=(3,3))
X_trigram = vectorizer_trigram.fit_transform(cleaned_doc)
trigram_features = vectorizer_trigram.get_feature_names_out()
print(f"trigram features = {trigram_features}")


# %%
from gensim.models import FastText, Word2Vec
from gensim.utils import simple_preprocess
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os 

#db
sentences = [
    "Köpek çok tatlı bir hayvandır.",
    "Köpekler evcil hayvanlardır.",
    "Kediler genellikle bağımsız hareket etmeyi severler.",
    "Köpekler sadık ve dost canlısı hayvanlardır.",
    "Hayvanlar insanlar için iyi arkadaşlardır.",
    "Kediler yumuşak patileriyle sessizce yürürler.",
    "Köpekler sahiplerini görünce kuyruklarını sallarlar.",
    "Kediler güneşli pencerelerde uyumayı severler.",
    "Köpekler açık havada koşmaktan büyük keyif alırlar.",
    "Kediler yüksek yerlere kolayca tırmanabilirler.",
    "Kuşlar gökyüzünde özgürce süzülürler.",
    "Küçük kuşlar sabahları ağaç dallarında öterler.",
    "Güvercinler şehir meydanlarında yem ararlar.",
    "Kartallar yüksek kayalıklarda yuva yaparlar.",
    "Baykuşlar geceleri avlanmak için uyanırlar.",
    "Martılar deniz kıyısında dalgaların üzerinde uçarlar.",
    "Kargalar zeki kuşlar olarak bilinirler.",
    "Leylekler sıcak bölgelere göç ederler.",
    "Papağanlar duydukları bazı sesleri taklit edebilirler.",
    "Serçeler küçük gruplar halinde çalıların arasında dolaşırlar.",
    "Balıklar su altında solungaçlarıyla nefes alırlar.",
    "Akvaryum balıkları renkli görünümleriyle dikkat çekerler.",
    "Yunuslar denizlerde oyuncu ve zeki canlılardır.",
    "Balinalar okyanuslarda uzun mesafeler kat ederler.",
    "Köpekbalıkları derin sularda güçlü yüzücülerdir.",
    "Deniz kaplumbağaları kumsallara yumurta bırakırlar.",
    "Ahtapotlar tehlike anında renk değiştirebilirler.",
    "Yengeçler sahilde yan yan yürürler.",
    "Deniz yıldızları kayalık zeminlerde bulunur.",
    "Kurbağalar hem suda hem karada yaşayabilirler.",
    "Atlar geniş bozkırlarda hızla koşarlar.",
    "Atlar insanlarla güçlü bağlar kurabilen hayvanlardır.",
    "İnekler çayırlarda otlayarak süt üretirler.",
    "Koyunlar sürü halinde meralarda gezerler.",
    "Keçiler sarp kayalıklara rahatça çıkarlar.",
    "Tavuklar kümeslerde yem toplarlar.",
    "Horozlar sabah erken saatlerde öterler.",
    "Ördekler göletlerde ve nehirlerde yüzerler.",
    "Kazlar soğuk havalarda toplu halde uçarlar.",
    "Eşekler yük taşımada dayanıklı hayvanlardır.",
    "Arılar çiçeklerden nektar toplayarak bal yaparlar.",
    "Arılar doğadaki bitkilerin tozlaşmasına yardımcı olurlar.",
    "Kelebekler çiçeklerin üzerinde hafifçe kanat çırparlar.",
    "Karıncalar koloniler halinde düzenli çalışırlar.",
    "Karıncalar taşıdıkları yiyecekleri yuvalarına götürürler.",
    "Uğur böcekleri bahçelerdeki bitkileri korurlar.",
    "Örümcekler ince ipliklerle ağ örerler.",
    "Çekirgeler çimenlerin arasında sıçrayarak ilerlerler.",
    "Yusufçuklar su kenarlarında hızla uçarlar.",
    "Tırtıllar bir süre sonra kelebeğe dönüşürler.",
    "Aslanlar savanada gruplar halinde yaşarlar.",
    "Kaplanlar sık ormanlarda tek başına avlanırlar.",
    "Filler güçlü hortumlarıyla su ve yiyecek taşırlar.",
    "Zürafalar uzun boyunlarıyla yüksek dallardaki yaprakları yerler.",
    "Maymunlar ağaç dalları arasında çevikçe atlarlar.",
    "Ayılar kış uykusuna yatmadan önce bol beslenirler.",
    "Kurtlar ormanlarda sürü halinde hareket ederler.",
    "Tilkiler kurnaz ve çevik avcılardır.",
    "Geyikler sakin ormanlık alanlarda dolaşırlar.",
    "Tavşanlar hızlı koşan utangaç hayvanlardır.",
    "Tavşanlar havuç ve yeşillik yemeyi severler.",
    "Sincaplar meşe palamudu toplayıp saklarlar.",
    "Kirpiler kendilerini korumak için dikenlerini kullanırlar.",
    "Kaplumbağalar ağır hareket eden dayanıklı canlılardır.",
    "Yılanlar sürünerek ilerleyen etobur hayvanlardır.",
    "Kertenkeleler sıcak taşların üzerinde güneşlenirler.",
    "Develer çöl koşullarına kolayca uyum sağlarlar.",
    "Penguenler buzlu bölgelerde yaşamaya alışkındırlar.",
    "Kunduzlar derelere dallardan baraj yaparlar.",
    "Bizonlar geniş otlaklarda sürüler oluştururlar.",
    "Evcil hayvanlar sahiplerine güven ve huzur verirler.",
    "Sokak hayvanları için su ve mama bırakmak önemlidir.",
    "Veteriner hekimler hayvanların sağlığını korurlar.",
    "Yavru kediler meraklı oldukları için her şeyi keşfederler.",
    "Yavru köpekler oyun oynamaya çok düşkündürler.",
    "Yaşlı hayvanlar daha sakin bir tempoda yaşarlar.",
    "Eğitilmiş köpekler arama kurtarma görevlerinde çalışırlar.",
    "Çoban köpekleri sürüleri korumaya yardım ederler.",
    "Rehber köpekler görme engelli bireylere destek olurlar.",
    "Yarış atları özel antrenmanlarla hazırlanırlar.",
    "Çiftlik hayvanları kırsal yaşamın önemli bir parçasıdır.",
    "Yaban hayatı doğal dengenin korunması için gereklidir.",
    "Göçmen kuşlar mevsim değiştikçe yön bulurlar.",
    "Gece kuşları karanlıkta avlanmaya uyum sağlamıştır.",
    "Kuşlar tüylerini gagalarıyla temizlerler.",
    "Kediler kendilerini yalayarak temiz tutarlar.",
    "Köpekler koku alma duyularını çok güçlü kullanırlar.",
    "Yırtıcı kuşlar keskin gözleriyle uzaktaki avı görürler.",
    "Su kuşları perdeli ayaklarıyla kolay yüzerler.",
    "Orman hayvanları ağaçların arasında barınak bulurlar.",
    "Çöl hayvanları susuzluğa dayanıklı özelliklere sahiptir.",
    "Kutup hayvanları kalın kürkleri sayesinde üşümezler.",
    "Böcekler doğadaki en kalabalık canlı grubudur.",
    "Karıncalar yer altında karmaşık tüneller kurarlar.",
    "Arılar kovan içinde birlikte çalışarak bal üretirler.",
    "Kelebeklerin kanatlarında renkli desenler bulunur.",
    "Balıklar sürü halinde hareket ederek korunurlar.",
    "Yunuslar birbirleriyle seslerle iletişim kurarlar.",
    "Hayvanları sevmek ve korumak doğaya saygının göstergesidir.",
    "Farklı hayvan türleri ekosistemde farklı görevler üstlenir.",
]

tokenized_sentences = []
for sentence in sentences:
    tokenized_sentences.append(simple_preprocess(sentence))
    

# word2vec

word2_vec_model = Word2Vec(
    sentences=tokenized_sentences, vector_size=50, window=5, min_count=1, sg=0
)

# fasttext
fasttext_model = FastText(
    sentences=tokenized_sentences, vector_size=50, window=5, min_count=1, sg=0
)


# gorsellestirme: PCA
def plot_word_embedding(model, title):
  word_vectors = model.wv

  words = list(word_vectors.index_to_key)[:1000]
  vectors = [word_vectors[word] for word in words]

  # PCA
  pca = PCA(n_components=2)
  reduced_vectors = pca.fit_transform(vectors)

  # 3d gorsellestirme
  fig = plt.figure(figsize=(8, 6))
  ax = fig.add_subplot(111)

  # vektorleri ciz
  ax.scatter(reduced_vectors[:, 0], reduced_vectors[:, 1])

  # kelimeleri etiketle
  for i, word in enumerate(words):
    ax.text(
        reduced_vectors[i, 0],
        reduced_vectors[i, 1],
        word,
        fontsize=12,
    )

  ax.set_title(title)
  ax.set_xlabel("Component 1")
  ax.set_ylabel("Component 2")

  plt.show()


plot_word_embedding(word2_vec_model, "Word2Vec")
plot_word_embedding(fasttext_model, "FastText")

# %%

import pandas as pd
import os 
import matplotlib.pyplot as plt
import re
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from gensim.models import FastText
from gensim.utils import simple_preprocess
import kagglehub
from nltk.corpus import stopwords

# Download latest version
path = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")

print("Path to dataset files:", path)

file_path = os.path.join(path, "IMDB Dataset.csv")

df = pd.read_csv(file_path)

X = df["review"]

stopwords_eng = set(stopwords.words("english"))
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = " ".join([word for word in text.split() if len(word) > 2 and  word not in stopwords_eng])
    return text



cleaned_doc =[]
for row in X:
    cleaned_doc.append(clean_text(row))

tokanized_documents = [simple_preprocess(doc) for doc in cleaned_doc]

model = FastText(sentences=tokanized_documents, vector_size=50, window=5, min_count=1, sg=0)
word_vectors = model.wv

words = list(word_vectors.index_to_key)[:500]
vectors = [word_vectors[word] for word in words]

#clustering KMeans K =2
kmeans = KMeans(n_clusters = 2)
kmeans.fit(vectors)
clusters = kmeans.labels_

pca = PCA(n_components=3)
reduced_vectors = pca.fit_transform(vectors)
centers = pca.transform(kmeans.cluster_centers_)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    reduced_vectors[:, 0],
    reduced_vectors[:, 1],
    reduced_vectors[:, 2],
    c=clusters,
    cmap="viridis",
    alpha=0.7,
)

ax.scatter(
    centers[:, 0],
    centers[:, 1],
    centers[:, 2],
    c="red",
    marker="x",
    s=150,
    label="Center",
)

for i, word in enumerate(words):
  ax.text(
      reduced_vectors[i, 0],
      reduced_vectors[i, 1],
      reduced_vectors[i, 2],
      word,
      fontsize=7,
  )

ax.set_title("FastText 3D PCA + KMeans")
ax.set_xlabel("PC 1")
ax.set_ylabel("PC 2")
ax.set_zlabel("PC 3")
ax.legend()
plt.tight_layout()
plt.show()




# %%
import torch
from transformers import AutoTokenizer, AutoModel

model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

text = "Deep learning models are widely used in modern artificial intelligence."

inputs = tokenizer(text, return_tensors = "pt")

with torch.no_grad():
    outputs = model(**inputs)
    
last_hidden_state = outputs.last_hidden_state

first_token_embedding = last_hidden_state[0,0,:].numpy()

print(f"Metin temsili : {first_token_embedding}")



