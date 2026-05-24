# ============================================================
# PROIECT WEB MINING
# Tema: Identificarea principalelor teme asociate feminismului
#       in presa online folosind Web Mining si Machine Learning
#
# Intrebare de cercetare:
# Care sunt principalele teme asociate feminismului in articolele
# publicate in presa online?
#
# Sursa datelor:
# Google News RSS
# https://news.google.com/rss/search
#
# Ideea proiectului:
# 1. Colectam articole de pe internet despre feminism, women rights si gender equality.
# 2. Construim un dataset cu titlu, descriere, sursa, data si link.
# 3. Curatam textul.
# 4. Folosim TF-IDF ca sa transformam textul in date numerice.
# 5. Folosim KMeans ca sa grupam automat articolele in clustere tematice.
# 6. Pentru fiecare cluster afisam:
#    - cate articole contine
#    - procentul din total
#    - cele mai importante cuvinte
# 7. Facem grafice si salvam rezultatele in CSV.


import requests
import pandas as pd
import matplotlib.pyplot as plt
import re
import html
import xml.etree.ElementTree as ET

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans



# 1. CURATAREA TEXTULUI

def clean_text(text):
    """
    Curata textul:
    - decodeaza entitati HTML
    - elimina taguri HTML
    - transforma in litere mici
    - elimina linkuri
    - elimina caractere speciale
    - elimina cuvinte inutile din RSS
    """

    if text is None:
        return ""

    text = html.unescape(str(text))
    text = re.sub(r"<.*?>", " ", text)
    text = text.lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    useless_words = {
        "nbsp", "font", "href", "target", "blank", "rel", "noopener",
        "noreferrer", "img", "src", "alt", "width", "height",
        "article", "read", "news", "said", "says", "amp"
    }

    words = text.split()
    words = [word for word in words if word not in useless_words and len(word) > 2]

    return " ".join(words).strip()


# 2. COLECTARE DATE DIN GOOGLE NEWS RSS


def get_news_from_google_rss(query, max_articles=80):
    """
    Colecteaza articole din Google News RSS.

    Sursa:
    https://news.google.com/rss/search

    """

    print("Colectez articole de pe Google News RSS...")

    url = "https://news.google.com/rss/search"

    params = {
        "q": query,
        "hl": "en-US",
        "gl": "US",
        "ceid": "US:en"
    }

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(url, params=params, headers=headers, timeout=15)

    if response.status_code != 200:
        raise Exception(f"Request esuat. Status code: {response.status_code}")

    root = ET.fromstring(response.content)
    items = root.findall(".//item")

    articles = []

    for item in items[:max_articles]:
        title = item.findtext("title")
        link = item.findtext("link")
        pub_date = item.findtext("pubDate")
        description = item.findtext("description")

        source = "Unknown"
        clean_title = title

        # In Google News RSS, sursa apare de obicei in titlu dupa " - "
        if title and " - " in title:
            parts = title.rsplit(" - ", 1)
            clean_title = parts[0]
            source = parts[1]

        articles.append({
            "title": clean_title,
            "description": description,
            "source": source,
            "date": pub_date,
            "url": link
        })

    return articles


# 3. COLECTAM DATELE

query = "feminism OR women rights OR gender equality OR women's rights"

articles = get_news_from_google_rss(query, max_articles=80)

df = pd.DataFrame(articles)

print("\nPrimele randuri din dataset:")
print(df.head())

print("\nDimensiunea datasetului initial:")
print(df.shape)


# 4. CURATAREA DATASETULUI

df = df.dropna(subset=["title"])
df = df[df["title"].astype(str).str.strip() != ""]
df = df.drop_duplicates(subset=["title"])

df["description"] = df["description"].fillna("")
df["text"] = df["title"].astype(str) + " " + df["description"].astype(str)
df["clean_text"] = df["text"].apply(clean_text)

df = df[df["clean_text"].str.len() > 0]

print("\nNumar articole dupa curatare:")
print(len(df))

if len(df) < 4:
    raise Exception("Nu sunt suficiente articole pentru clustering. Incearca sa rulezi din nou.")


# 5. MACHINE LEARNING: TF-IDF + KMEANS

# TF-IDF transforma fiecare text intr-un vector numeric.
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=1000,
    min_df=1
)

X = vectorizer.fit_transform(df["clean_text"])

# Alegem 4 clustere pentru a identifica 4 directii tematice principale.
num_clusters = 4

model = KMeans(
    n_clusters=num_clusters,
    random_state=42,
    n_init=10
)

df["cluster"] = model.fit_predict(X)

print("\nDistributia articolelor pe clustere:")
print(df["cluster"].value_counts().sort_index())


# 6. CUVINTE IMPORTANTE PENTRU FIECARE CLUSTER

terms = vectorizer.get_feature_names_out()

cluster_summary = []

print("\nCuvinte importante pentru fiecare cluster:")

for cluster_id in range(num_clusters):
    center = model.cluster_centers_[cluster_id]

    # Cele mai importante 10 cuvinte pentru cluster.
    top_indices = center.argsort()[-10:][::-1]
    top_words = [terms[i] for i in top_indices]

    num_articles = len(df[df["cluster"] == cluster_id])
    percent = round((num_articles / len(df)) * 100, 2)

    cluster_summary.append({
        "cluster": cluster_id,
        "numar_articole": num_articles,
        "procent": percent,
        "cuvinte_cheie": ", ".join(top_words)
    })

    print("\nCluster", cluster_id)
    print("Numar articole:", num_articles)
    print("Procent:", str(percent) + "%")
    print("Cuvinte cheie:", top_words)


summary_df = pd.DataFrame(cluster_summary)
summary_df = summary_df.sort_values(by="numar_articole", ascending=False)

print("SUMARUL CLUSTERELOR / TEMELOR IDENTIFICATE")
print(summary_df)


# 7. IDENTIFICAM TEMA PREDOMINANTA

dominant_cluster = summary_df.iloc[0]["cluster"]
dominant_count = summary_df.iloc[0]["numar_articole"]
dominant_percent = summary_df.iloc[0]["procent"]
dominant_keywords = summary_df.iloc[0]["cuvinte_cheie"]

print("\nTema predominanta este clusterul:", dominant_cluster)
print("Numar articole:", dominant_count)
print("Procent:", str(dominant_percent) + "%")
print("Cuvinte cheie dominante:", dominant_keywords)


# 8. EXEMPLE DE ARTICOLE DIN FIECARE CLUSTER

print("\nExemple de articole pentru fiecare cluster:")

for cluster_id in range(num_clusters):
    print("\n==============================")
    print("Cluster", cluster_id)
    print("==============================")

    examples = df[df["cluster"] == cluster_id][["title", "source"]].head(5)

    for index, row in examples.iterrows():
        print("-", row["title"], "| Sursa:", row["source"])


# 9. GRAFIC 1 - FRECVENTA CLUSTERELOR

plt.figure(figsize=(9, 6))

plt.bar(
    summary_df["cluster"].astype(str),
    summary_df["numar_articole"]
)

plt.title("Frecventa temelor identificate prin KMeans")
plt.xlabel("Cluster tematic")
plt.ylabel("Numar de articole")
plt.tight_layout()
plt.show()


# 10. GRAFIC 2 - PROCENTE

plt.figure(figsize=(8, 8))

plt.pie(
    summary_df["numar_articole"],
    labels=["Cluster " + str(c) for c in summary_df["cluster"]],
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Ponderea temelor identificate in articole")
plt.tight_layout()
plt.show()

# 11. SALVARE CSV

# CSV 1: articolele extrase + clusterul atribuit
df.to_csv("dataset_feminism_web_mining.csv", index=False, encoding="utf-8")

# CSV 2: sumarul temelor/clusterele identificate
summary_df.to_csv("sumar_teme_feminism.csv", index=False, encoding="utf-8")

print("\nFisiere salvate:")
print("1. dataset_feminism_web_mining.csv")
print("   - contine articolele extrase si clusterul fiecaruia")
print("2. sumar_teme_feminism.csv")
print("   - contine clusterele, numarul de articole, procentul si cuvintele-cheie")


# 12. CONCLUZII CU SENS PENTRU PREZENTARE

print("\nCONCLUZII PENTRU PREZENTARE:")
print(f"""
In acest proiect am analizat articole online despre feminism, drepturile femeilor
si egalitate de gen. Datele au fost colectate prin Web Mining din Google News RSS,
o sursa online care ofera rezultate de presa in format XML/RSS.

Intrebarea de cercetare a fost:
Care sunt principalele teme asociate feminismului in articolele publicate in presa online?

Pentru a raspunde la aceasta intrebare, am folosit TF-IDF pentru transformarea textelor
in vectori numerici si algoritmul KMeans pentru clustering nesupravegheat. Acest lucru
inseamna ca articolele nu au fost etichetate manual, ci au fost grupate automat pe baza
similaritatii dintre titluri si descrieri.

Algoritmul a identificat {num_clusters} clustere tematice. Fiecare cluster poate fi interpretat
prin cuvintele-cheie dominante extrase automat.

Clusterul cel mai frecvent este Cluster {dominant_cluster}, cu {dominant_count} articole,
adica {dominant_percent}% din totalul articolelor analizate.

Cuvintele-cheie dominante pentru acest cluster sunt:
{dominant_keywords}

Pe baza acestor cuvinte, clusterul dominant sugereaza directia tematica principala
din articolele analizate. Celelalte clustere reprezinta teme secundare, fiecare fiind
descris prin propriile cuvinte-cheie si prin exemplele de articole afisate in consola.

Concluzia principala este ca discursul online despre feminism nu este uniform, ci se
imparte in mai multe directii tematice. KMeans a permis identificarea acestor teme
fara etichetare manuala, iar graficul arata care dintre ele apare cel mai frecvent
in articolele colectate.
""")
