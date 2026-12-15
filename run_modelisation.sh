#!/usr/bin/env bash
# Phase 2 — comparaison des 5 modèles rapportés (majority, identity, lgbm, siamese x3 graines, ensemble) x 2 découpages.
# Les ablations (logreg, rf, flatmlp, siamese_ord, siamese_reg) restent lançables à la main :
#   python3 modelisation/classic.py <logreg|rf> <random|cold>
#   python3 modelisation/dl_models.py <flatmlp|siamese_ord|siamese_reg> <random|cold> <graine>
# Usage : bash run_modelisation.sh      (depuis n'importe quel répertoire)
# Sorties : tables/04_comparaison_modeles.csv, figures/04_modelisation/, resultats/
set -e
R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
M="$R/modelisation"

for s in cold random; do
  for m in majority identity lgbm; do python3 -W ignore "$M/classic.py" $m $s; done
  for seed in 42 7 2026; do python3 "$M/dl_models.py" siamese $s $seed; done
done

python3 "$M/compare.py"      # -> tables/04_comparaison_modeles.csv
python3 "$M/figure.py"       # -> figures/04_modelisation/fig_comparaison_modeles.png
python3 "$M/explain_dl.py"   # symétrie, attributions, paires de référence
