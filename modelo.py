import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

def carregar_dados(treino_path, teste_path):
    """Carrega os dados de treino e teste dos arquivos CSV."""
    treino = pd.read_csv(treino_path)
    teste = pd.read_csv(teste_path)
    return treino, teste

def analisar_dados(treino):
    """Exibe as primeiras linhas, informações gerais e estatísticas descritivas dos dados de treino."""
    print(treino.head())
    print(treino.info())
    print(treino.describe())

def preprocessar_dados(treino):
    """Pré-processa os dados de treino, separando features e target, tratando valores ausentes e padronizando os dados."""
    X = treino.drop(['id', 'target'], axis=1)
    y = treino['target']
    X = X.fillna(X.mean())
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, scaler

def dividir_dados(X, y):
    """Divide os dados em conjuntos de treino e validação."""
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

def treinar_modelo(X_train, y_train):
    """Cria e treina um modelo de Random Forest com os dados de treino."""
    modelo = RandomForestClassifier(n_estimators=100, random_state=42)
    modelo.fit(X_train, y_train)
    return modelo

def avaliar_modelo(modelo, X_val, y_val):
    """Faz previsões usando os dados de validação e calcula o F1 Score para avaliar o desempenho do modelo."""
    y_pred = modelo.predict(X_val)
    f1 = f1_score(y_val, y_pred, average='macro')
    print("F1 Score no conjunto de validação:", f1)

def fazer_predicoes(modelo, teste, scaler):
    """Remove a coluna 'id' dos dados de teste, padroniza os dados e faz previsões usando o modelo treinado."""
    X_teste = teste.drop('id', axis=1)
    X_teste_scaled = scaler.transform(X_teste)
    predicoes = modelo.predict(X_teste_scaled)
    return predicoes

def salvar_resultados(teste, predicoes, output_path):
    """Cria um DataFrame com as predições e salva em um arquivo CSV."""
    resultado = pd.DataFrame({'id': teste['id'], 'target': predicoes})
    resultado.to_csv(output_path, index=False)
    print("Arquivo 'predicoes.csv' criado com sucesso!")

def main():
    # Carregar os dados
    treino, teste = carregar_dados('treino.csv', 'teste.csv')

    # Analisar os dados
    analisar_dados(treino)

    # Pré-processar os dados
    X_scaled, y, scaler = preprocessar_dados(treino)

    # Dividir os dados
    X_train, X_val, y_train, y_val = dividir_dados(X_scaled, y)

    # Treinar o modelo
    modelo = treinar_modelo(X_train, y_train)

    # Avaliar o modelo
    avaliar_modelo(modelo, X_val, y_val)

    # Fazer predições no conjunto de teste
    predicoes = fazer_predicoes(modelo, teste, scaler)

    # Salvar os resultados
    salvar_resultados(teste, predicoes, 'predicoes.csv')

if __name__ == "__main__":
    main()