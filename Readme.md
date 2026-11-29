Projet : scoring de risque de crédit
En une phrase

Un outil qui estime, pour chaque demande de prêt, la probabilité que l'emprunteur ne rembourse pas (« défaut »), afin d'aider un agent de crédit à décider : accorder, analyser de plus près, ou refuser.

Les données
Source : le jeu de données public Kaggle « Credit Risk Dataset » (credit_risk_dataset.csv).
32 581 prêts, 12 colonnes.
Pour chaque prêt, on t :
L'emprunteuconnaîr : âge, revenu, logement, ancienneté dans l'emploi, historique de crédit, défaut antérieur.
Le prêt : montant, objet, grade, taux d'intérêt, part du revenu que représente le prêt.
La colonne à prédire est loan_status : 1 = défaut, 0 = remboursé. Environ 22 % des prêts sont en défaut.
credit_risk_50.csv est un petit échantillon de 50 dossiers pour tester l'application.
Ce que fait le projet, étape par étape
Explorer : regarder chaque variable, les valeurs manquantes (taux d'intérêt : 9,6 %, ancienneté : 2,8 %) et les liens avec le défaut.
Nettoyer : retirer les doublons et les valeurs impossibles (par exemple un âge de 144 ans ou 123 ans d'ancienneté). Il reste 28 495 prêts.
Préparer : séparer 80 % des dossiers pour apprendre et 20 % pour tester.
Entraîner trois modèles : régression logistique (simple), Random Forest et XGBoost.
Comparer et choisir : le meilleur est XGBoost. Il est sauvegardé dans meilleur_modele.joblib.
Utiliser : une application Streamlit (app_credit.py) charge ce modèle pour scorer des dossiers.
Résultats (sur les 20 % de dossiers mis de côté)
Modèle	AUC	Défauts détectés (rappel)
Régression logistique	0,880	80 %
Random Forest	0,937	77 %
XGBoost	0,954	82 %

L'AUC mesure la capacité à distinguer les bons des mauvais payeurs : 0,5 = hasard, 1 = parfait. XGBoost est le meilleur. Sur 100 emprunteurs qui font défaut, il en repère environ 82. Sur 100 dossiers qu'il signale comme risqués, environ 81 le sont vraiment.

Les probabilités sont ensuite regroupées en trois classes de risque, qui se vérifient bien dans les données :

Classe	Probabilité estimée	Défauts réellement observés
Faible	moins de 20 %	1,9 %
Moyen	20 à 50 %	12,5 %
Élevé	plus de 50 %	81 %
L'application

Elle a trois onglets :

Dossier individuel : on saisit les informations d'un client, et l'application affiche la probabilité de défaut, la classe de risque, une recommandation (accord probable, analyse approfondie, refus ou garanties) et ce qui pèse dans le score.
Scoring par lot : on charge un fichier CSV de dossiers, l'application les score tous, les trie du plus risqué au moins risqué et permet de télécharger le résultat.
À propos : description du modèle et de ses limites.

Les seuils entre les classes (20 % et 50 % par défaut) se règlent dans la barre latérale.

Points d'attention
Valeurs manquantes : le texte du notebook annonce que les valeurs manquantes seront remplacées par la médiane dans le pipeline. Mais une cellule df = df.dropna() les supprime avant, donc environ 3 900 dossiers (12 %) sont écartés. Le modèle n'a donc jamais vu de dossier avec un taux ou une ancienneté inconnus. Pourtant, l'application propose de cocher « Ancienneté connue » et « Taux connu » : dans ce cas, c'est le pipeline sauvegardé qui comble le trou. Il faudrait choisir l'une des deux approches et la décrire correctement.
Probabilités un peu trop pessimistes : la classe « Moyen » (20 à 50 %) n'a que 12,5 % de défauts réels. C'est probablement dû au rééquilibrage des classes pendant l'entraînement, et l'application le signale. Pour un usage réel, il faudrait recalibrer les probabilités.
Données publiques : le modèle n'a pas été entraîné sur un vrai portefeuille de prêts. Il doit être réentraîné et validé sur les données de l'institution avant tout usage opérationnel.
Outil d'aide, pas de décision automatique : le score ne remplace pas l'analyse de l'agent.
Petit détail : le texte de app_credit.py indique « streamlit run app.py », mais le fichier s'appelle app_credit.py.

