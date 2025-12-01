from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

#Transforma os dados em uma matriz de float
def mapFloat(X):
    return [float(i) for i in X]
#Numero de features e de coletas    
F, N = map(int, input().split())

#Define o modelo polinomial e linear
model = Pipeline([('Poly', PolynomialFeatures(degree=3)),
('Linear', LinearRegression(fit_intercept=False))])

#Define os dados de treinamento do Modelo
inputData = [mapFloat(input().split()) for i in range(N)]

#Todos os elementos menos o último da linha
X = [row[:-1] for row in inputData]
#Só o último elemento da linha
Y = [row[-1:] for row in inputData]

#Fita o modelo aos dados de treinamento
model.fit(X,Y)

#Número de dados sem preço
T = int(input())
#Mapeia os dados
Xprevis = [mapFloat(input().split()) for i in range(T)]

#Retorna os valores previstos do vetor coluna de tamanho T gerado com a previsão
for p in model.predict(Xprevis):
    print(p[0])
