Projeto 2 - Hot Jupyter | READ.ME 

Este trabalho foi realizado por Gonçalo Tavares Chaves (up202406940) no ambito da cadeira de Astronomia Computacional da licenciatura em Física. 

Nesta pasta .zip constam:
- Relatorio; 
- Declaração do uso de IA; 
- Subpasta 'Codigos' : Códigos utilizados e respetivos outputs (uma copia deste read.me também consta junto com eles)
- Artigo de descoberta (1104.2823v1.pdf)

Apenas os ficheiros do TESS (tess...) e do WASP é que não podem ser gerados pelo código. Todos os restantes ficheiros e figuras podem ser obtidas executando os ficheiros .py . Notar, contudo, NÃO se realizou uma pipeline (codigo que gere todos esses ficheiros de uma vez) e como tal, caso se execute o código sem os presentes ficheiros .csv, deve-se fazer seguindo  a ordem indicada pelos nº que acompanham cada ficheiro. 

Os ficheiros principais desenvolvidos são:

- data_visualization.py : Aula 1 -  Dá o phase fold e os ficheiros com os transitos e velocidades radiais => lc_clean; rv_Clean dados filtrados

- vrad_model.py : Dá o modelo e gráficos para a velocidade radial => rv_fit_params [ Parametros de ajuste das vel. radial ]

- transit_models : gera o resultado_transitos.csv => valores de ajuste do transito ; Gráfico do ajuste

- comb_model.py: Ajustes combinados dos dois modelos combinados (Aula 5) [Valores e Gráficos ]

- mcmc_model.py : MCMC das velocidades radias

- sigmas.py : Algoritmo para calcular automaticamente as diferenças relativas, segundo a formula vista na teorica

(..)



