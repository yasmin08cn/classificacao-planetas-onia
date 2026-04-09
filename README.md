# 🪐 Classificação de Planetas — Olimpíada de IA

Projeto desenvolvido para a Olimpíada de IA, com o objetivo de classificar planetas desconhecidos em 5 categorias com base em dados coletados por sensores espaciais.

---

## 🎯 Problema

No cenário fictício da competição, cadetes da Academia Espacial coletaram dados de planetas desconhecidos. A missão era treinar um modelo de Machine Learning capaz de classificar corretamente cada planeta em uma das 5 classes:

| Classe | Tipo | Descrição |
|--------|------|-----------|
| 0 | Planeta Deserto | Muito quente ou frio, sem água, poucas chances de vida |
| 1 | Planeta Vulcânico | Alta atividade geotérmica, atmosfera hostil |
| 2 | Planeta Oceânico | Coberto por vastos oceanos, possibilidade de vida aquática |
| 3 | Planeta Florestal | Rico em vegetação, similar à Terra |
| 4 | Planeta Gelado | Extremamente frio, possibilidade de vida subterrânea |

---

## 📊 Dados

- **Treino:** 10.500 instâncias com 13 features + target
- **Teste:** 4.500 instâncias sem target (para predição)
- **Features:** TempMédia, Gravidade, PressãoAtm, Radiação, ComposiçãoAr, Hidratação, Vegetação, Fauna, SoloFértil, Ventos, Luas, Magnetismo, ClimaEstável
- **Sem valores nulos** nos dados de treino

### Distribuição das classes (treino)

| Classe | Quantidade |
|--------|-----------|
| 0 - Deserto | 5.096 |
| 1 - Vulcânico | 1.593 |
| 2 - Oceânico | 1.389 |
| 3 - Florestal | 813 |
| 4 - Gelado | 1.609 |

> O dataset é **desbalanceado** — a Classe 0 representa ~49% dos dados, o que foi considerado na escolha da métrica de avaliação.

---

## 🤖 Modelo

Foram utilizados dois scripts:

- `class.py` — versão inicial e direta do pipeline
- `modelo.py` — versão refatorada com funções bem definidas e docstrings

### Pipeline

1. Carregamento dos dados (`treino.csv` e `teste.csv`)
2. Separação de features e target
3. Tratamento de valores ausentes com média das colunas
4. Normalização com `StandardScaler`
5. Divisão treino/validação (80/20) com `stratify` para manter proporção das classes
6. Treinamento com `RandomForestClassifier` (100 árvores)
7. Avaliação com **F1 Score macro**
8. Geração do arquivo `predicoes.csv`

### Por que Random Forest?

Random Forest é robusto para datasets tabulares, lida bem com features de escalas diferentes e não é muito sensível a outliers — características importantes dado o contexto dos dados planetários.

### Métrica de avaliação

Foi utilizado o **F1 Score macro**, que trata todas as classes igualmente independente do tamanho — adequado para o dataset desbalanceado deste problema.

---

## 🛠️ Tecnologias

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit (dashboard de visualização)

---

## 📁 Estrutura do projeto

```
.
├── treino.csv          # Dados de treino
├── teste.csv           # Dados de teste
├── class.py            # Pipeline direto
├── modelo.py           # Pipeline refatorado com funções
├── predicoes.csv       # Arquivo de submissão gerado
└── README.md
```

---

## ▶️ Como executar

```bash
# Instalar dependências
pip install pandas numpy scikit-learn

# Executar o modelo
python modelo.py
```

O arquivo `predicoes.csv` será gerado automaticamente com as predições para o conjunto de teste.
