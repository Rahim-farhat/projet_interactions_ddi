# Prédiction des interactions médicamenteuses

> Prédire la **gravité** d'une association de deux médicaments (aucune · mineure · modérée · majeure) à partir de
> données **françaises** (thésaurus ANSM) et **internationales** (DDInter 2.0, ATC de l'OMS, DrugBank), et
> mesurer honnêtement ce que le modèle sait faire sur des **médicaments qu'il n'a jamais vus**.

Projet universitaire en deux phases (CRISP-DM) : préparation des données, puis modélisation et évaluation.
Une interface web permet d'essayer le modèle sur n'importe quelle paire.

| | |
|---|---|
| **Données** | 158 451 paires, 1 233 médicaments, 4 niveaux de gravité |
| **Modèle proposé** | SymDDI-Net, un réseau siamois symétrique (≈ 0,9 de macro-F1 en découpage aléatoire) |
| **Résultat clé** | sur des médicaments **inédits**, macro-F1 ≈ 0,61 (0,63 avec l'ensemble LightGBM + SymDDI-Net) |
| **Interface** | `streamlit run app.py` |

---

## Démo

L'interface prend deux médicaments (nom **anglais ou français**), affiche les quatre probabilités, puis deux verdicts
côte à côte : la classe la plus probable (argmax) et le verdict au **seuil de sécurité** (P(majeure) ≥ 0,005).
Elle indique aussi si un médicament fait partie des 184 mis de côté au découpage « nouveaux médicaments »,
donc **jamais vu à l'entraînement**, et vérifie la symétrie : A + B et B + A donnent exactement le même résultat.

<table>
<tr>
<td width="33%"><img src="docs/app_majeure.png" alt="clarithromycin + simvastatin : majeure"></td>
<td width="33%"><img src="docs/app_francais.png" alt="saisie française : acide acetylsalicylique + paracetamol"></td>
<td width="33%"><img src="docs/app_pharmacodynamique.png" alt="sildenafil + nitroglycerin : interaction manquée"></td>
</tr>
<tr>
<td align="center"><b>Interaction détectée</b><br>clarithromycin + simvastatin<br>majeure, P = 1,00</td>
<td align="center"><b>Saisie en français</b><br>« acide acetylsalicylique » est résolu en <code>acetylsalicylic acid</code>, « paracetamol » en <code>acetaminophen</code></td>
<td align="center"><b>Limite du modèle</b><br>sildenafil + nitroglycerin : interaction pharmacodynamique, argmax « aucune »</td>
</tr>
</table>

### Lancer l'interface

```bash
pip install -r requirements.txt
streamlit run app.py --server.headless true      # puis ouvrir http://localhost:8501
```

L'interface utilise **le réseau siamois seul** (`resultats/siamese_cold.pt`), pas l'ensemble LightGBM + SymDDI-Net.
Elle est en lecture seule : elle n'entraîne rien et n'écrit ni dans `resultats/`, ni dans `tables/`, ni dans `data/`.
Un nom inconnu est signalé avec les suggestions de `resolve_drug`, jamais ignoré.

En ligne de commande, sans interface :

```bash
python modelisation/predict.py "clarithromycin+simvastatin" "warfarin+fluconazole"
```

> **Avertissement.** Projet pédagogique : le modèle est un outil d'alerte, pas un substitut à la validation
> pharmaceutique, et ses résultats ne remplacent pas l'avis d'un médecin ou d'un pharmacien. Au seuil de sécurité,
> sur des médicaments inédits, environ **6 alertes « majeure » sur 10 sont fausses** avec l'ensemble, et environ
> **7 sur 10** avec le réseau seul utilisé par l'interface.

---

## Résultats

### Macro-F1 sur le jeu de test

Deux découpages : **aléatoire** (par paire) et **nouveaux médicaments** (aucune paire de test ne figure à
l'entraînement avec un de ses médicaments mis de côté). Les résultats sont ceux de l'exécution du 13/12/2026,
conservés dans `tables/04_comparaison_modeles_20261213.csv`.

| Modèle | Découpage aléatoire | Nouveaux médicaments |
| --- | --- | --- |
| Classe majoritaire | 0,164 | 0,163 |
| Sonde d'identité (voir ci-dessous) | 0,590 | 0,442 |
| LightGBM | 0,811 | 0,621 |
| SymDDI-Net | 0,910 | 0,606 ± 0,008 (3 graines) |
| **Ensemble LightGBM + SymDDI-Net** | 0,908 | **0,634** |

Trois ablations du réseau sont citées dans le rapport et restent lançables à la main (voir plus bas) : un MLP plat
(0,881 / 0,591), un SymDDI-Net à tête ordinale (0,909 / 0,585) et une variante fortement régularisée sur nouveaux
médicaments (0,602). La régression logistique et la forêt aléatoire ont été écartées des tableaux.

Au seuil de sécurité (le seuil le plus élevé qui donne un rappel « majeure » ≥ 0,80 sur la validation), l'ensemble
atteint un rappel de 0,898 pour une précision de 0,905 en découpage aléatoire, mais seulement 0,774 de rappel pour
0,385 de précision sur nouveaux médicaments : **la cible de 0,80 n'est pas tenue sur des médicaments inédits.**

### La sonde d'identité : que vaut la simple mémorisation ?

La sonde est une régression logistique dont les **seules entrées sont l'identité des deux médicaments** (somme de
deux vecteurs one-hot, 1 233 dimensions, aucune information chimique). Elle mesure ce qu'on obtient en retenant
quels médicaments sont dangereux. En découpage aléatoire, elle atteint déjà 0,590 : une grande part du score vient de
la mémorisation, pas de la chimie.

Sur le découpage nouveaux médicaments, 92 % des paires de test (40 895 sur 44 530) mêlent un médicament connu et
un médicament nouveau. Seules **3 635 paires ont leurs deux médicaments inédits** ; c'est la mesure la plus stricte
de généralisation :

| Sous-ensemble du test « nouveaux médicaments » | Paires | Sonde d'identité | SymDDI-Net (graine 42) | Classe majoritaire |
| --- | --- | --- | --- | --- |
| Un seul médicament nouveau | 40 895 | 0,454 | 0,624 | 0,163 |
| **Deux médicaments nouveaux** | 3 635 | **0,160** | **0,427** | 0,160 |

La sonde s'effondre au niveau de la classe majoritaire, comme attendu : aucune fuite. Le réseau, lui, garde un vrai
signal sur des médicaments entièrement inédits, mais nettement dégradé. Détail et reproduction :
`modelisation/subset_cold.py`.

> Le rapport cite 0,59 et 0,47 pour la sonde, issus d'une étude pilote non reproductible. La version scriptée
> (`classic.py identity`) retrouve 0,590 en aléatoire mais **0,442** sur nouveaux médicaments.

---

## Données

### Sources (4)

| Source | Rôle | Fichier(s) brut(s) |
| --- | --- | --- |
| Thésaurus des interactions médicamenteuses, ANSM (sept. 2023) | Étiquettes de gravité, France | `ansm_thesaurus_2023-09.pdf` |
| DDInter 2.0 | Étiquettes de gravité, international | `ddinter_downloads_code_{A,B,D,H,L,P,R,V}.csv`, `ddinter_xrefs.json` |
| Classification ATC de l'OMS | Familles thérapeutiques, DCI anglaises | `who_atc_ddd.csv` |
| DrugBank (structures) | Structures chimiques (SMILES) | `drugbank_smiles.csv` |

`data/processed/name_lookup.csv` relie 3 364 dénominations (dont 1 108 françaises) aux médicaments du référentiel :
c'est ce qui permet la saisie en français dans l'interface.

### Jeu de modélisation

- 158 451 paires (1 233 médicaments), décrites par 3 402 variables de paire construites de façon symétrique à partir
  de 1 134 variables par médicament : empreintes ECFP4, 10 descripteurs physico-chimiques, classes ATC.
- Étiquette à 4 niveaux ; la classe 0 (aucune) représente 48,7 % des paires.
- Les colonnes `in_ansm`, `in_ddinter`, `ansm_direct` et `source` décrivent l'origine de l'étiquette et sont
  **exclues** des entrées de tous les modèles.

### Provenance des données brutes

Lors de l'exécution qui a produit ce dossier, les serveurs de l'ANSM et de DDInter n'étaient pas joignables : des
copies publiques identiques ont été utilisées après vérification (empreinte SHA-256 du fichier DDInter A identique à
celle publiée, tailles des fichiers B et H identiques à l'octet, même nombre d'interactions extraites du thésaurus
qu'une extraction indépendante). La colonne `note` de `data/raw/manifest_collecte.csv` l'indique pour chaque fichier.
Pour repartir des serveurs officiels, vider `data/raw/` puis relancer le notebook 01.

## Protocole d'évaluation

Chaque découpage est scindé en trois ; tous les modèles partagent le même entraînement interne, la même validation et
le même test (`modelisation/common.py`, fonction `splits()`).

| Découpage | Entraînement interne | Validation | Test | Construction de la validation |
| --- | --- | --- | --- | --- |
| Aléatoire | 114 279 | 12 481 | 31 691 | 10 % des paires d'entraînement tirées au hasard |
| Nouveaux médicaments | 83 885 | 30 036 | 44 530 | toutes les paires touchant 15 % des médicaments d'entraînement |

Le test n'est jamais utilisé pour choisir un hyperparamètre, un seuil ou un modèle : tout choix se fait sur la
validation. Dans le découpage nouveaux médicaments, 184 médicaments (15 %) sont mis de côté pour le test, et une paire
est placée en test dès que **l'un** de ses deux médicaments en fait partie.

---

## Reproduire

```bash
pip install -r requirements.txt
```

**Phase 1** : exécuter les notebooks dans l'ordre `01` → `02` → `03`. Sur des données déjà collectées, l'ensemble
s'exécute en moins d'une minute.

**Phase 2**, les cinq modèles rapportés (classe majoritaire, sonde d'identité, LightGBM, SymDDI-Net sur 3 graines,
ensemble), sur les deux découpages :

```bash
bash run_modelisation.sh
```

Attention : ce script réécrit `tables/04_comparaison_modeles.csv`. La sauvegarde du 13/12 est conservée dans
`tables/04_comparaison_modeles_20261213.csv`.

Un modèle isolé, y compris les ablations (non incluses dans le script) :

```bash
python modelisation/classic.py identity cold         # majority | identity | logreg | rf | lgbm
python modelisation/dl_models.py siamese cold 42     # siamese | siamese_ord | siamese_reg | flatmlp, graine
python modelisation/subset_cold.py                   # évaluation sur les paires à deux médicaments nouveaux
python modelisation/explain_dl.py                    # symétrie (écart 0), attributions, paires de référence
```

Les scripts se repèrent seuls et peuvent être lancés depuis n'importe quel répertoire. Pour travailler sur une copie
des données, définir `DDI_PROJECT=/chemin/vers/le/dossier`. Graine aléatoire : 42.

## Arborescence

```
README.md
app.py                          interface Streamlit (réseau siamois seul, lecture seule)
requirements.txt
run_modelisation.sh             comparaison de la phase 2 (5 modèles x 2 découpages)
docs/                           captures d'écran de l'interface

ddi_utils.py                    fonctions de la phase 1 (lecture du PDF ANSM, nettoyage, noms, caractéristiques)
01_collecte_donnees.ipynb       téléchargement des données brutes + manifeste (taille, SHA-256, date, licence)
02_comprehension_donnees.ipynb  description, exploration, qualité
03_preparation_donnees.ipynb    nettoyage, transformation, enrichissement, jeu final, découpages

modelisation/
  common.py                     données et protocole commun : découpages, seuil de sécurité, métriques
  classic.py                    classe majoritaire, sonde d'identité, régression logistique, forêt, LightGBM
  dl_models.py                  SymDDI-Net, variante ordinale, variante régularisée, MLP plat
  compare.py                    métriques des cinq modèles rapportés -> tables/04_comparaison_modeles.csv
  figure.py                     figure de comparaison -> figures/04_modelisation/
  explain_dl.py                 symétrie, attributions gradient x entrée, paires de référence
  predict.py                    load_net() / predict_pair() et ligne de commande
  subset_cold.py                évaluation sur les paires à un ou deux médicaments nouveaux

data/raw/  data/interim/  data/processed/   données brutes, intermédiaires et jeu final
figures/                        graphiques des phases 1 et 2
tables/                         tableaux de la phase 1 + comparaison des modèles (et sa sauvegarde datée)
resultats/                      poids des réseaux (siamese_cold.pt, siamese_random.pt), probabilités (.npy, ignorées par git)
```

`data/processed/X_pairs.npz` (39 Mo) n'est pas inclus : il est recréé au premier appel de `common.load_X()`.

## Licences des données

- Thésaurus ANSM : document public de l'ANSM, à citer avec sa date de version.
- DDInter 2.0 : CC BY-NC-SA 4.0 (citation, usage non commercial, partage à l'identique).
- Classification ATC : citation du WHO Collaborating Centre for Drug Statistics Methodology obligatoire, diffusion
  commerciale interdite.
- DrugBank : usage académique non commercial, avec citation.

Usage académique non commercial uniquement.
