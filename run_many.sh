#!/bin/bash

python -u 01_classification.py --estimator lda --preprocessing pca --classes_to_predict 2_cancer_all_nohyper
python -u 01_classification.py --estimator xgb --preprocessing none --classes_to_predict 2_cancer_all_nohyper
python -u 01_classification.py --estimator xgb --preprocessing pca --classes_to_predict 2_cancer_all_nohyper
python -u 01_classification.py --estimator lda --preprocessing pca --classes_to_predict 2_normal_all_nohyper
python -u 01_classification.py --estimator xgb --preprocessing none --classes_to_predict 2_normal_all_nohyper
python -u 01_classification.py --estimator xgb --preprocessing pca --classes_to_predict 2_normal_all_nohyper