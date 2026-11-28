# Portfolio scientifique

## Description GitHub

NumPy/SciPy implementations of accelerated, proximal, splitting,
quasi-Newton and stochastic optimization methods, with controlled
conditioning and reproducible machine-learning benchmarks.

## Texte LinkedIn proposé

Dans le cadre de mon Master 2 ACSYON à l’Université de Limoges, j’ai
développé une bibliothèque Python pour étudier des algorithmes
d’optimisation numérique. J’ai comparé l’accélération sur des quadratiques
à spectre contrôlé, validé des méthodes LASSO contre une référence CVXPY
et mesuré leur comportement sur des applications de classification et
d’imagerie. Les tests à 100 000 variables s’appuient sur une représentation
matrix-free et les résultats sont accompagnés de leurs scripts et
hypothèses.

## Quatre points pour le CV

- Implémenté en NumPy/SciPy des méthodes accélérées, proximales, de splitting, quasi-Newton et stochastiques.
- Vérifié les solutions avec des références analytiques et numériques, des gradients par différences finies et des résidus KKT.
- Comparé quatre optimiseurs stochastiques sous un budget mesuré de gradients individuels sur les données Breast Cancer Wisconsin.
- Exécuté des expériences quadratiques matrix-free jusqu’à 100 000 variables et généré des rapports et figures reproductibles.

## Résumé scientifique et résultats vérifiés

Le projet étudie le rôle de la courbure, de la parcimonie et de
l’échantillonnage sur la performance de méthodes numériques. Pour
$\kappa=1000$, le gradient simple laisse un écart médian de 0,132 après
1 200 gradients, tandis que les méthodes accélérées ou à inertie de
l’expérience approchent la précision numérique. Sur le fantôme
synthétique, les reconstructions proximales atteignent un PSNR moyen
de 22,26 dB, contre 12,50 dB pour les pixels manquants remplis par zéro.

Compétences mobilisées en analyse de convergence, dualité convexe,
calcul creux et matrix-free, validation de solveurs, apprentissage
statistique, visualisation scientifique, tests et documentation.
