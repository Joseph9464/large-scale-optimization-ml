# Guide de maîtrise personnelle

## Courbure, gradient et échelles

Une quadratique de Hessienne $Q$ est une cuvette elliptique. La borne
$\mu I\preceq Q\preceq LI$ signifie qu’aucune direction n’est plus
plate que $\mu$ ni plus raide que $L$. Le conditionnement $L/\mu$
contrôle l’écart des échelles. Pour $Q=\operatorname{diag}(1,100)$,
le pas $1/100$ annule l’erreur le long du second axe dès la première
itération et multiplie la première coordonnée par 0,99. Dans
`quadratic.py`, remplacer la base canonique par une réflexion ne
change ni les valeurs propres ni le coût linéaire de l’opérateur.

Le [lemme de descente et sa preuve](mathematical_foundations.md)
proviennent de l’intégration du gradient sur le segment. Pour
reproduire la preuve convexe, comparez au minimiseur, développez
le carré du nouveau point puis sommez. Pour la preuve fortement
convexe, minimisez la borne quadratique inférieure afin de comparer
la norme du gradient à l’écart d’objectif.

## Accélération et méthodes quasi-Newton

Heavy Ball ajoute de l’inertie et ses paramètres spectraux proviennent
des racines d’une récurrence scalaire dans chaque direction propre.
Nesterov interroge le gradient en un point extrapolé. Triple Momentum
sépare l’état, le point interrogé et la sortie. En lisant
`first_order.py`, identifiez ces trois vecteurs et vérifiez que chaque
mise à jour emploie un seul gradient. La courbe d’écart d’objectif
n’est pas une courbe de distance. Si la distance est bornée par
$C\rho^k$, la régularité majore l’erreur d’objectif par
$LC^2\rho^{2k}/2$.

BFGS apprend une approximation de la Hessienne inverse à partir des
différences $s=x^+-x$ et $y=g^+-g$. L-BFGS ne garde que les derniers
couples et réapplique leurs corrections avec deux boucles. Le garde-fou
$s^\top y>0$ maintient la courbure positive de la mise à jour.

## Non-lisse et splitting

La norme L1 possède un sous-différentiel intervalle à zéro. Le
seuillage doux dérive du signe du minimum scalaire de
$\lambda|x|+(x-u)^2/(2\tau)$. À zéro le minimum est valide quand
$u/\tau\in[-\lambda,\lambda]$. Ailleurs, résoudre la dérivée
donne les deux branches. Dans ISTA, la partie lisse fournit une
approximation locale majorante. FISTA conserve la même carte
proximale en changeant le point interrogé.

ADMM duplique la variable, ajoute la pénalité de consensus et fait
évoluer un multiplicateur. Douglas–Rachford compose des résolvantes
réfléchies et garde un état auxiliaire dont l’image par un proximal
donne une solution. Suivez les sorties `primal_residual` et
`dual_residual` dans les historiques ADMM, puis vérifiez les conditions
KKT sur les coefficients rendus.

## Stochastique, imagerie et expérimentation

Un mini-lot i.i.d. réduit la covariance du gradient moyen par la
taille du lot. SVRG emploie une variable de contrôle formée au
point de référence. En calculant l’espérance du terme corrigé,
on retrouve le gradient courant. Quand les deux points coïncident,
le terme aléatoire s’annule exactement. Adam maintient des moments
normalisés par coordonnée. Les expériences comparent un budget de
gradients individuels, puis mesurent la précision et le F1 sur une
partition séparée.

En imagerie, le masque retire des lignes de l’opérateur, et la DCT
orthonormale encode une hypothèse de parcimonie. Pour le gradient,
appliquez l’inverse DCT, multipliez le résidu par le masque et
revenez par la DCT. La norme de cet opérateur est au plus un. Le
PSNR pondère l’erreur quadratique. Le SSIM compare des statistiques
locales, d’où des classements qui peuvent diverger.

## Exercices corrigés

1. **Pas stable.** Pour $\lambda=4$, quel facteur donne $\alpha=0.4$ ? **Correction.** $1-4\alpha=-0.6$. L’erreur change de signe et décroît en norme.
2. **Réflexion.** Pourquoi $H^2=I$ pour $H=I-2vv^\top$ ? **Correction.** Développer et utiliser $v^\top v=1$. Les deux termes en $vv^\top$ s’annulent.
3. **Taux.** Si $\|x_k-x^*\|\le2(0.9)^k$ et $L=4$, quelle borne obtient-on ? **Correction.** $8(0.9)^{2k}$ par le lemme de descente à l’optimum.
4. **Proximal.** Seuiller $(2,-0.4,-3)$ au seuil $0.5$. **Correction.** $(1.5,0,-2.5)$.
5. **KKT.** Pour $x_j=0$, $\lambda=0.1$ et gradient $-0.13$, quel résidu ? **Correction.** Le plus petit sous-gradient en valeur absolue donne $0.03$.
6. **ADMM.** Pour $x=4$, $z=3$, $z_{\rm old}=2$ et $\rho=2$, quels résidus ? **Correction.** Consensus de norme 1 et résidu dual de norme 2.
7. **Budget.** Compter un rafraîchissement SVRG avec 400 observations, puis 10 mises à jour de taille 8. **Correction.** $400+2\cdot10\cdot8=560$ gradients individuels.
8. **Rigueur.** Un FISTA a augmenté l’objectif à l’itération 30. Est-ce une divergence ? **Correction.** Vérifier le résidu et la tendance. Le taux théorique est une borne sur l’écart, sans monotonie requise par itération.
9. **Passage à l’échelle.** Combien pèse une Hessienne float64 de taille $10^5$ ? **Correction.** $8\cdot10^{10}$ octets. Les deux facteurs structurés du projet occupent $16\cdot10^5$ octets.
