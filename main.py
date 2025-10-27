import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error


# -------------------------------------------------------------------
# --- SEÇÃO 4.1: DESCRIÇÃO DO PROBLEMA ---
# -------------------------------------------------------------------
# Nosso objetivo é aproximar uma função não-linear complexa.
# Vamos usar y = sin(x) + cos(2x) como a "função verdadeira".

def f_verdadeira(x):
    """Define a função não-linear que queremos aprender."""
    return np.sin(x) + np.cos(2 * x)


# 1. Geração dos Dados de Treinamento (com ruído)
N_treino = 100  # Número de amostras de treinamento
x_treino = np.linspace(0, 10, N_treino)
# Adicionamos ruído Gaussiano para simular dados do mundo real
ruido = np.random.normal(0, 0.2, N_treino)
y_treino = f_verdadeira(x_treino) + ruido

# 2. Geração dos Dados de Teste (limpos, para visualização)
# Usamos mais pontos no teste para gerar uma curva suave e bonita
N_teste = 300
x_teste = np.linspace(0, 10, N_teste)
y_teste_verdadeiro = f_verdadeira(x_teste)  # A curva real, sem ruído

# -------------------------------------------------------------------
# --- SEÇÃO 4.2: DETALHES DA IMPLEMENTAÇÃO ---
# -------------------------------------------------------------------
# Vamos implementar a rede RBF seguindo o método híbrido.

# ----- ETAPA 1: Treinamento Não Supervisionado (Camada Oculta) -----

# 1a. Escolha do Hiperparâmetro K (número de centros)
# Esta é a parte mais importante da "seleção de modelo"
K = 25  # Número de neurônios RBF (centros)

# 1b. Encontrar os Centros (K-Means)
# O K-Means do Scikit-learn espera dados 2D [n_amostras, n_features]
# Nosso x_treino é (100,), precisamos formatar para (100, 1)
x_treino_kmeans = x_treino.reshape(-1, 1)

kmeans = KMeans(n_clusters=K, random_state=0, n_init=10)
kmeans.fit(x_treino_kmeans)
centros = kmeans.cluster_centers_  # Encontramos os centros!
centros = centros.flatten()  # Voltamos para 1D

# 1c. Calcular a Largura (Sigma)
# Usamos a heurística de Lowe (Eq. 3.x do seu TCC)
dmax = 0
for i in range(K):
    for j in range(i + 1, K):
        dist = np.abs(centros[i] - centros[j])
        if dist > dmax:
            dmax = dist

sigma = dmax / np.sqrt(2 * K)


# ----- ETAPA 2: Treinamento Supervisionado (Camada de Saída) -----

# 2a. Calcular a Matriz de Ativação (Phi)
# Esta é a implementação da sua Equação 3.x (Gaussiana)
def calcular_phi(X, centros, sigma):
    """Calcula a matriz de ativação Gaussiana Phi."""
    N = X.shape[0]  # Número de amostras
    K = centros.shape[0]  # Número de centros
    Phi = np.zeros((N, K))

    for i in range(N):
        for j in range(K):
            # Usamos np.linalg.norm (norma Euclidiana) que em 1D é só a diferença absoluta
            dist = np.linalg.norm(X[i] - centros[j])
            Phi[i, j] = np.exp(-(dist ** 2) / (2 * sigma ** 2))
    return Phi


# Calcula a matriz Phi para os dados de TREINO
Phi_treino = calcular_phi(x_treino, centros, sigma)

# 2b. Calcular os Pesos (W) com a Pseudoinversa
# Esta é a implementação da sua Equação 3.x (W = Phi+ * D)
# np.linalg.pinv(A) calcula a pseudoinversa (A+)
# A.dot(B) ou A @ B faz a multiplicação de matrizes
W = np.linalg.pinv(Phi_treino).dot(y_treino)

print("--- Implementação Concluída ---")
print(f"Número de centros (K): {K}")
print(f"Largura (sigma) calculada: {sigma:.4f}")
print(f"Shape da Matriz de Pesos (W): {W.shape}")

# -------------------------------------------------------------------
# --- SEÇÃO 4.3: RESULTADOS E DISCUSSÃO ---
# -------------------------------------------------------------------

# 1. Gerar as Predições
# Agora usamos a rede treinada (Centros, Sigma, W) para prever os dados de TESTE
Phi_teste = calcular_phi(x_teste, centros, sigma)
y_pred = Phi_teste.dot(W)  # y_predito = Phi_teste * W

# 2. Apresentar Métricas (Discussão)
# Calculamos o Erro Quadrático Médio (MSE)
mse = mean_squared_error(y_teste_verdadeiro, y_pred)
print(f"\n--- Resultados ---")
print(f"Erro Quadrático Médio (MSE) nos dados de teste: {mse:.6f}")

# 3. Apresentar Gráfico (Visualização)
# Este é o gráfico principal para o seu TCC!
plt.figure(figsize=(12, 7))

# Plotar os dados de treinamento (pontos com ruído)
plt.scatter(x_treino, y_treino, label='Dados de Treinamento (com ruído)', alpha=0.6, s=30)

# Plotar a função verdadeira (a curva que queremos aprender)
plt.plot(x_teste, y_teste_verdadeiro, 'g-', label='Função Verdadeira (sin(x) + cos(2x))', linewidth=4)

# Plotar a função aprendida pela RBF
plt.plot(x_teste, y_pred, 'r--', label='Função Aprendida pela RBF', linewidth=4)

# Plotar os centros (neurônios RBF)
# Colocamos eles no eixo y=-3 para visualização
plt.scatter(centros, np.full_like(centros, -3), c='black', s=100, label=f'Centros RBF (K={K})', marker='X')

plt.title(f'Aproximação de Função com Rede RBF (K={K}, MSE={mse:.4f})')
plt.xlabel('Entrada (x)')
plt.ylabel('Saída (y)')
plt.legend(loc='lower left')
plt.grid(True)
plt.ylim(-3.5, 2.5)  # Ajuste do eixo y para ver os centros
plt.show()