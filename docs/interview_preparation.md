# Préparation aux entretiens techniques

1. **Qu’est-ce que la convexité ?** La valeur au mélange de deux points est au plus le mélange des valeurs. Pour une fonction différentiable, chaque plan tangent est une borne inférieure globale.
2. **Que renforce $\mu$-convexe ?** Elle ajoute un minorant quadratique local uniforme à la convexité et entraîne l’unicité d’un minimiseur lorsqu’il existe.
3. **Pourquoi la norme spectrale donne-t-elle $L$ ?** Pour une quadratique, la différence des gradients vaut $Q(x-y)$. La plus grande valeur propre positive donne la norme d’opérateur.
4. **Que signifie un mauvais conditionnement ?** Les modes de faible et forte courbure évoluent à des échelles différentes. Un pas sûr sur les modes raides peut ralentir les autres.
5. **Comment contrôler le spectre sans matrice dense ?** Conjuguer une diagonale positive par un réflecteur de Householder. L’opérateur a une représentation linéaire en dimension.
6. **Comment dériver le lemme de descente ?** Intégrer le gradient sur le segment et majorer la variation du gradient par $Lt$ fois la longueur de ce segment.
7. **Pourquoi le taux GD fortement convexe est-il linéaire ?** Le lemme de descente et l’inégalité gradient–écart donnent un facteur d’objectif au plus $1-\mu/L$ au pas $1/L$.
8. **Différence entre taux itérés et objectif ?** Le premier borne une distance. Pour un gradient Lipschitz, la valeur au-dessus de l’optimum se borne en fonction de la distance au carré.
9. **Pourquoi Armijo ?** On peut accepter un pas vérifiant une baisse suffisante lorsque $L$ est inconnu. Chaque essai ajoute une évaluation d’objectif.
10. **Différence Heavy Ball et Nesterov ?** Le premier calcule au point courant puis ajoute de l’inertie. Le second calcule le gradient au point extrapolé.
11. **Que sépare Triple Momentum ?** L’état interne, le point d’interrogation du gradient et l’itéré rapporté ont des extrapolations distinctes.
12. **Pourquoi les paramètres de Triple Momentum dépendent-ils de $\mu/L$ ?** Ils ciblent une classe fortement convexe et lisse avec courbures connues. Le paramètre de taux est $1-\sqrt{\mu/L}$.
13. **Une courbe empirique prouve-t-elle un taux ?** Elle caractérise les instances mesurées. Les constantes, les transitoires et la précision numérique affectent ses pentes.
14. **Comment représenter un sous-gradient ?** Une pente appartient au sous-différentiel si sa fonction affine soutient la fonction en tous points.
15. **Quelle est la condition d’optimalité LASSO ?** Le gradient doit annuler un sous-gradient de L1. À zéro sa valeur absolue ne doit pas dépasser le poids L1.
16. **Pourquoi seuillage doux ?** La pénalité L1 décale les coefficients hors de la zone morte et permet une solution exactement nulle quand le sous-gradient l’autorise.
17. **Projection et proximal ont-ils un lien ?** Projeter revient à appliquer le proximal de l’indicatrice convexe de l’ensemble.
18. **Pourquoi FISTA accélère-t-il ISTA ?** L’extrapolation et la suite des paramètres permettent de contrôler une quantité d’énergie pondérée en $t_k^2$. Le taux d’objectif passe de $O(1/k)$ à $O(1/k^2)$.
19. **Que signifie opérateur monotone ?** Deux paires du graphe satisfont $\langle x-y,a-b\rangle\ge0$. Le sous-différentiel d’une fonction convexe vérifie cette propriété.
20. **Que mesure la dualité ?** Le dual fournit des bornes et des prix associés aux contraintes. Sous qualification, son optimum coïncide avec celui du primal convexe.
21. **Que contrôle-t-on dans ADMM ?** Le résidu primal mesure le défaut de consensus et le résidu dual mesure la variation de la copie auxiliaire multipliée par $\rho$.
22. **Pourquoi des résolvantes dans Douglas–Rachford ?** Une résolvante calcule une étape implicite d’un opérateur monotone. Les deux résolvantes permettent de traiter séparément les deux termes.
23. **Quel est le coût du splitting ici ?** La factorisation dense initiale utilise une mémoire quadratique. Un système déjà factorisé demande des résolutions triangulaires à chaque étape.
24. **Comment BFGS approxime-t-il la courbure ?** La mise à jour inverse rang deux impose la relation sécante et préserve la positivité si la courbure est positive.
25. **Quel intérêt a L-BFGS ?** Il garde quelques couples, ce qui ramène la mémoire de $O(d^2)$ à $O(md)$ et évite une Hessienne inverse dense.
26. **Comment éviter les débordements logistiques ?** Écrire la perte avec logaddexp et le gradient avec une sigmoïde stable sur la marge signée.
27. **Quelle variance pour un mini-lot ?** La covariance d’une moyenne de $B$ gradients échantillonnés indépendamment vaut la covariance d’un gradient divisée par $B$.
28. **Pourquoi SVRG est-il non biaisé ?** L’espérance du gradient individuel au snapshot annule sa moyenne complète, laissant le gradient courant.
29. **Que fait Adam ?** Il maintient des moyennes exponentielles du gradient et de son carré, corrige leur biais initial et met à l’échelle chaque coordonnée.
30. **Comment rendre la comparaison stochastique équitable ?** Utiliser mêmes données, initialisation et budget de gradients individuels, compter les rafraîchissements SVRG et séparer le coût de monitoring.
31. **Comment exploiter SciPy creux ?** Construire des CSR et appliquer $A$ et $A^\top$ sans densifier. Une référence Ridge peut résoudre le problème régularisé via LSQR.
32. **Pourquoi PSNR et SSIM ?** Ils capturent respectivement une erreur d’intensité et des similarités structurelles. Une seule métrique serait réductrice.
33. **Comment éviter le biais lié au test ?** Normaliser à partir du train, figer la grille, présenter tous les résultats et évaluer le choix final sur des données réservées.
34. **Que mesure tracemalloc ?** Les allocations tracées pendant l’expérience. Cela n’englobe pas toute la mémoire native du processus ni les entrées déjà allouées.
35. **Quelles limites expliquez-vous en entretien ?** Le spectre structuré, les tailles des références, le nombre de graines et les paramètres fixes limitent les extrapolations.

## Pitch français

Je suis en Master 2 Mathématiques et Applications, parcours ACSYON à
l’Université de Limoges. J’ai développé une bibliothèque Python pour
comparer des méthodes d’optimisation numérique utilisées en apprentissage.
J’ai commencé par des problèmes quadratiques construits avec un spectre
contrôlé. Cette approche donne un optimum analytique et permet de séparer
les erreurs numériques de l’effet du conditionnement.

J’ai ensuite implémenté des schémas accélérés, des méthodes proximales
et de splitting, des méthodes quasi-Newton et des méthodes stochastiques.
Pour les comparer, je fixe les initialisations et je compte les gradients,
y compris les rafraîchissements utilisés par SVRG. Je vérifie l’optimalité
avec des conditions mathématiques et des solveurs de référence sur de
petites instances. Une représentation matrix-free m’a permis d’exécuter
les expériences jusqu’à 100 000 variables.

Enfin, j’ai relié ces méthodes à une classification publique et à la
reconstruction d’images. Le projet met l’accent sur les hypothèses des
algorithmes, la reproductibilité et la différence entre un taux démontré
et une performance observée.

## English pitch

I am a second-year master's student in Mathematics and Applications in the
ACSYON track at the University of Limoges. I built a Python research library
to compare numerical optimization methods used in machine learning.
Controlled-spectrum quadratics provide analytical solutions and let me
study conditioning independently of the application.

I implemented accelerated gradient, proximal splitting, quasi-Newton
and stochastic methods. The experiments use shared starting points and
count gradient work, including the full-gradient refreshes in SVRG.
Small problems are cross-checked against analytical or numerical
references. A matrix-free representation lets the structured benchmark
reach 100,000 variables.

I also tested the methods on public binary classification data and on
synthetic image reconstruction. The project emphasizes reproducible
comparisons, the mathematical scope of convergence guarantees and the
difference between predictive performance and optimization accuracy.
