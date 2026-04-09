import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

treino = pd.read_csv('treino.csv')
teste = pd.read_csv('teste.csv')

X = treino.drop(['id', 'target'], axis=1)
y = treino['target']

# Escalar os dados
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dividir os dados
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Treinar o modelo
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)
X_teste = teste.drop('id', axis=1)
X_teste_scaled = scaler.transform(X_teste)

# Fazer previsões
y_pred = modelo.predict(X_val)

# Calcular F1 Score
f1 = f1_score(y_val, y_pred, average='macro')
print("F1 Score:", f1)

predicoes = modelo.predict(X_teste_scaled)
resultado = pd.DataFrame({'id': teste['id'], 'target': predicoes})
resultado.to_csv('predicoes.csv', index=False)
