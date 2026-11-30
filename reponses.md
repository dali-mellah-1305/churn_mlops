# TP3 MLOps – Réponses aux questions

## Résultats obtenus (`python train_mlflow.py`)

| Essai | Accuracy | Recall | F1 |
|---|---|---|---|
| logreg_C1 | 0.808 | 0.187 | 0.284 |
| logreg_C0.1 | 0.809 | 0.184 | 0.282 |
| rf_100_depth5 | 0.847 | 0.278 | 0.424 |
| rf_200_depth10 | 0.868 | 0.437 | 0.573 |
| **gb_100_depth3** (GradientBoosting, essai ajouté) | **0.869** | **0.494** | **0.605** |

Jeu de test : 2000 clients, dont 407 partis (20,4 %).

---

## Question 1 – Meilleur rappel, meilleure accuracy, accuracy trompeuse

- **Meilleur rappel :** `gb_100_depth3` (0,494).
- **Meilleure accuracy :** `gb_100_depth3` aussi (0,869). Ici c'est le même essai, mais de justesse : `rf_200_depth10` a presque la même accuracy (0,868, soit 0,001 de moins) alors que son rappel est nettement plus bas (0,437). Une accuracy quasi identique peut donc cacher une grande différence sur les départs détectés.
- **Pourquoi l'accuracy est trompeuse :** environ 80 % des clients restent. Un modèle qui répond toujours « reste » (0) obtient déjà **0,7965** d'accuracy sur notre jeu de test, sans détecter un seul départ (rappel = 0). La régression logistique (accuracy 0,808) ne fait presque pas mieux que ce modèle trivial : elle rate plus de 80 % des clients qui partent. L'accuracy est dominée par la classe majoritaire et ne dit pas si l'on trouve les clients qui nous intéressent (classe 1).

## Question 2 – Ce que MLflow apporte par rapport à `results_comparison.csv`

- **Enregistrement automatique :** chaque essai est tracé par le script lui-même, sans recopie manuelle, donc sans oubli ni faute de frappe.
- **Tout est centralisé et relié :** paramètres, métriques et modèle sont rattachés au même essai. Avec le CSV, on avait des scores, mais pas le modèle correspondant.
- **Interface de comparaison :** tri par F1, ajout de colonnes, comparaison côte à côte de plusieurs essais.
- **Modèle rechargeable :** on peut recharger n'importe quel essai (`runs:/<run_id>/model`) sans réentraîner.
- **Informations enregistrées automatiquement pour chaque essai :**
  1. un identifiant unique (`run_id`) et le nom de l'essai ;
  2. la date et l'heure de début et de fin, donc la durée ;
  3. tous les hyperparamètres du classifieur (`get_params()`) et le type de modèle ;
  4. les métriques (accuracy, precision, recall, F1) ;
  5. l'artefact `model` : le pipeline complet, avec son fichier `MLmodel` et la liste des dépendances (`requirements.txt`, `conda.yaml`, version de Python) ;
  6. l'utilisateur et le script source (et le commit Git si Git est disponible).

## Question 3 – Sélection par F1 plutôt que par accuracy

- Le **F1** de la classe 1 combine la précision (les départs prédits sont-ils vrais ?) et le rappel (trouve-t-on les départs ?). Contrairement à l'accuracy, il n'est pas gonflé par les 80 % de clients qui restent. Un modèle qui ne détecte aucun départ a un F1 de 0, quelle que soit son accuracy.
- **Si la banque veut manquer le moins de départs possible,** il faut privilégier le **rappel** :
  - trier les essais par `metrics.recall DESC` (ou utiliser un F-bêta avec β > 1, par exemple F2, qui donne plus de poids au rappel) ;
  - abaisser le seuil de décision (par exemple prédire « part » dès que `predict_proba` > 0,3 au lieu de 0,5) ;
  - rééquilibrer les classes à l'entraînement (`class_weight="balanced"`) ;
  - garder malgré tout une précision minimale, sinon on contacte trop de clients qui n'allaient pas partir.

## Question 4 – Essai (run) et version du registre ; pourquoi l'alias `champion`

- **Un essai** est une trace d'entraînement : on en crée beaucoup (un par test d'hyperparamètres), la plupart sont abandonnés.
- **Une version du registre** est un modèle qu'on a décidé de garder. Elle appartient à un modèle nommé (`churn-model`), porte un numéro (1, 2, 3…), reste reliée à son essai d'origine et peut recevoir des étiquettes et des alias. Le registre sert de catalogue des modèles candidats à la production.
- **Pourquoi l'alias plutôt qu'un numéro :** le code charge `models:/churn-model@champion` et ne change jamais. Pour mettre en production une nouvelle version ou revenir en arrière, on déplace l'alias dans le registre, sans modifier ni redéployer le code. Avec un numéro de version écrit en dur, chaque changement de modèle obligerait à modifier le code.

## Question 5 – La version 2 se comporte mal ; rôle de la porte de qualité

- **Que faire :** un retour arrière, en remettant l'alias `champion` sur la version 1 :
  ```python
  MlflowClient().set_registered_model_alias("churn-model", "champion", 1)
  ```
  Cela prend **quelques secondes** (une seule ligne), sans réentraîner et sans toucher au code. Le service reprend la version 1 au prochain chargement du modèle. On garde ensuite la version 2 dans le registre pour analyser le problème.
- **Porte de qualité (TODO 1) :** `register_model.py` refuse d'enregistrer et de promouvoir un modèle dont le F1 est inférieur à 0,40 (`SystemExit`). C'est un contrôle automatique qui empêche qu'un mauvais modèle devienne `champion` par erreur.

## Question 6 – Pourquoi 422 et non 400 ou 500 ; rôle de `test_predict_deterministe`

- **422 (Unprocessable Entity)** : FastAPI valide automatiquement le corps de la requête avec le modèle Pydantic `CustomerData` **avant** d'appeler la fonction `predict`. La requête est un JSON bien formé, mais son contenu ne respecte pas le schéma : âge hors de [18, 100], champ obligatoire manquant, pays absent de la liste `Literal`. FastAPI répond alors 422 avec le détail du champ fautif, et la fonction `predict` n'est jamais exécutée.
  - **400** est une erreur client générique. Dans `api.py`, nous l'utilisons pour les erreurs levées *pendant* la prédiction.
  - **500** signifierait une panne côté serveur (un bug de notre part), alors qu'ici c'est le client qui a envoyé des données invalides.
- **`test_predict_deterministe`** vérifie que le même client reçoit toujours exactement la même réponse. L'inférence ne doit dépendre d'aucun hasard ni d'aucun état caché. C'est indispensable pour la confiance des utilisateurs, la reproductibilité, l'audit d'une décision et le débogage.

## Question 7 – Rôle de `test_model.py`

- **À quoi il sert :** c'est une porte de qualité automatique. Il vérifie que le modèle exporté (`model.joblib`) atteint les seuils minimaux de l'équipe sur le jeu de test (accuracy ≥ 0,80, F1 ≥ 0,40), qu'il ne renvoie que des 0 et des 1, et que le registre contient bien une version `champion` dont le F1 respecte le seuil.
- **Avec un modèle moins bon :** si l'on remplaçait `model.joblib` par, par exemple, la régression logistique (F1 = 0,28), `test_f1_minimal` échouerait et `pytest` sortirait en erreur. Nous l'avons constaté en passant `MIN_F1` à 0,95 : `test_f1_minimal` et `test_champion_dans_le_registre` échouent (2 échecs, 9 réussites).
- **Pourquoi tester avant le déploiement :** les tests prennent quelques secondes et détectent une régression avant qu'elle atteigne les clients. En production, un mauvais modèle coûte beaucoup plus cher : mauvaises décisions, clients perdus, retour arrière dans l'urgence. Intégrés à une chaîne CI/CD, ces tests bloquent automatiquement le déploiement s'ils échouent.
