import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.svm import LinearSVC
import nltk
from nltk.corpus import stopwords
import warnings
import os

warnings.filterwarnings('ignore')

# ====================== CONFIGURAÇÕES ======================
MAX_SAMPLES = 200000
RANDOM_STATE = 42

nltk.download('stopwords', quiet=True)
pt_stopwords = stopwords.words('portuguese')

# ========================= CARREGAR DATASETS =========================
print("Iniciando experimento de Análise de Sentimento em Português...\n")

files = ['buscape.csv', 'olist.csv', 'b2w.csv']
dfs = []

for file in files:
    df = pd.read_csv(file, low_memory=False)

    df = df[['review_text_processed', 'polarity']].dropna()
    df = df[df['polarity'].isin([0.0, 1.0])]
    df['polarity'] = df['polarity'].astype(int)
    df['source'] = file.replace('.csv', '')

    dfs.append(df)

    print(f"{file}: {df.shape[0]:,} reviews")

df_combined = pd.concat(dfs, ignore_index=True)

print(f"\nTotal antes do sampling: {df_combined.shape[0]:,} reviews")

# ====================== SAMPLING ALEATÓRIO ======================
if len(df_combined) > MAX_SAMPLES:

    df_combined, _ = train_test_split(
        df_combined,
        train_size=MAX_SAMPLES,
        stratify=df_combined['polarity'],
        random_state=RANDOM_STATE
    )

    print(
        f"→ Sampling aplicado: {MAX_SAMPLES} reviews selecionadas (balanceado por classe)"
    )

# ========================= PRÉ-PROCESSAMENTO =========================
X = df_combined['review_text_processed']
y = df_combined['polarity']

print("\nVetorizando texto com TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=6000,
    stop_words=pt_stopwords,
    ngram_range=(1, 2),
    min_df=2
)

X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec,
    y,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"Conjunto de Treino: {X_train.shape[0]:,} amostras")
print(f"Conjunto de Teste:  {X_test.shape[0]:,} amostras")

# ========================= MODELOS =========================
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=120,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),
    "Linear SVM": LinearSVC(
        random_state=RANDOM_STATE,
        max_iter=800
    )
}

# Ensemble
voting = VotingClassifier(
    estimators=[
        ('nb', models["Naive Bayes"]),
        ('lr', models["Logistic Regression"]),
        ('rf', models["Random Forest"])
    ],
    voting='soft'
)

models["Voting Ensemble"] = voting

# ========================= TREINAMENTO + AVALIAÇÃO =========================
results = {}

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

print("\n" + "=" * 80)
print("TREINANDO MODELOS COM VALIDAÇÃO CRUZADA")
print("=" * 80)

for name, model in models.items():

    print(f"\n→ {name}")

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=skf,
        scoring='accuracy'
    )

    print("\nResultados dos Folds:")
    for i, score in enumerate(cv_scores, start=1):
        print(f"  Fold {i}: {score:.4f}")

    print(f"Média K-Fold: {cv_scores.mean():.4f}")
    print(f"Desvio Padrão: {cv_scores.std():.4f}")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        y_pred
    ).ravel()

    specificity = tn / (tn + fp)

    results[name] = {
    'Acurácia': acc,
    'Precisão': prec,
    'Sensibilidade': rec,
    'Especificidade': specificity,
    'F1-Score': f1,
    'Fold 1': cv_scores[0],
    'Fold 2': cv_scores[1],
    'Fold 3': cv_scores[2],
    'Fold 4': cv_scores[3],
    'Fold 5': cv_scores[4],
    'CV Acurácia (média)': cv_scores.mean(),
    'CV Desvio Padrão': cv_scores.std()
}

    print(
        f"Acurácia: {acc:.4f} | "
        f"Sensibilidade: {rec:.4f} | "
        f"Especificidade: {specificity:.4f}"
    )

# ========================= RESULTADOS FINAIS =========================
results_df = pd.DataFrame(results).T.round(4)

results_df = results_df.sort_values(
    'Acurácia',
    ascending=False
)

print("\n" + "=" * 80)
print("RESULTADOS FINAIS")
print("=" * 80)

print(results_df)

# ========================= MELHOR MODELO =========================
best_model_name = results_df.index[0]
best_model = models[best_model_name]

y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    y_pred_best
)

tn, fp, fn, tp = cm.ravel()

print("\n" + "=" * 80)
print("MATRIZ DE CONFUSÃO")
print("=" * 80)

print(f"\nMelhor Modelo: {best_model_name}\n")

print("                Predito")
print("             Neg    Pos")
print(f"Real Neg    {tn:4d}   {fp:4d}")
print(f"Real Pos    {fn:4d}   {tp:4d}")

print("\nDetalhamento:")
print(f"TN (Verdadeiros Negativos): {tn}")
print(f"FP (Falsos Positivos):      {fp}")
print(f"FN (Falsos Negativos):      {fn}")
print(f"TP (Verdadeiros Positivos): {tp}")

print("\n" + "=" * 80)
print("RELATÓRIO DE CLASSIFICAÇÃO")
print("=" * 80)

print(classification_report(
    y_test,
    y_pred_best,
    target_names=['Negativo', 'Positivo']
))

print(
    f"Melhor modelo: {best_model_name} "
    f"com Acurácia de {results[best_model_name]['Acurácia']:.4f}"
)

# ========================= TESTE INTERATIVO =========================
#os.system('cls' if os.name == 'nt' else 'clear')
print("\n" + "=" * 80)
print("CLASSIFICAÇÃO DE NOVAS REVIEWS")
print("=" * 80)

while True:

    review = input(
        "\nDigite uma review: "
    ).strip()

    if review.lower() == "sair":
        print("Encerrando...")
        break

    review_vec = vectorizer.transform([review])

    prediction = best_model.predict(review_vec)[0]

    print("\nResultado da classificação:")

    if prediction == 1:
        print("COMENTÁRIO POSITIVO")
    else:
        print("COMENTÁRIO NEGATIVO")