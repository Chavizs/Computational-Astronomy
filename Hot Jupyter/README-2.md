Projeto 2 - Hot Jupiter (WASP-43 b) | READ.ME

Este trabalho foi realizado por Gonçalo Tavares Chaves (up202406940) no âmbito da cadeira de Astronomia Computacional da Licenciatura em Física.

Nesta pasta .zip constam:

Relatório;
Declaração do uso de IA;
Subpasta 'Codigos': códigos utilizados e respetivos outputs (uma cópia deste read.me também consta junto deles);
Artigo de descoberta (1104.2823v1.pdf).

Apenas os ficheiros do TESS (tess..., setor 35) e do WASP (WASP-43_CORALIE_1.rdb, velocidades radiais do DACE) não podem ser gerados pelo código. Todos os restantes ficheiros e figuras podem ser obtidos executando os ficheiros .py. Notar, contudo, que NÃO se realizou uma pipeline (código que gere todos esses ficheiros de uma vez) e, como tal, caso se execute o código sem os presentes ficheiros .csv, deve seguir-se a ordem indicada pelos n.º que acompanham cada ficheiro.

Os ficheiros principais desenvolvidos são:

- data_visualization.py : Aulas 1 - Phase fold e ficheiros com os trânsitos e velocidades radiais filtrados => lc_clean ; rv_clean
- vrad_model.py : Modelo e gráficos da velocidade radial => rv_fit_params [parâmetros do ajuste das vel. radiais]
- transit_model.py : Ajuste dos trânsitos (batman + lmfit) => resultado_transitos.csv [parâmetros do ajuste] ; gráfico do ajuste
- comb_models.py : Ajuste conjunto dos trânsitos e das velocidades radiais (Aula 4) => valores e gráficos
- mcmc_model.py : MCMC (emcee) das velocidades radiais (Aula 5) => mcmc_rv_results.csv ; fig_mcmc.pdf
- sigmas.py : Calcula automaticamente as diferenças em sigmas face à literatura, |A-B| / sqrt(σA² + σB²), segundo a fórmula vista na teórica

Dependências: numpy, pandas, matplotlib, astropy, lmfit, batman-package, emcee, corner, uncertainties.
