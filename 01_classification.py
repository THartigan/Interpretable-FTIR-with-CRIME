import argparse
import json
import logging
import os
import sys

import numpy as np
import shap
import xgboost as xgb
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.feature_selection import f_classif
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from CRIME.Processing.misc import calculate_performance_stats_by_class
from CRIME.Processing.Trainer import Trainer
from CRIME.Processing.model_handling import get_fold_numbers

try:
    from mlp_model import MainMLPClassifier
except ImportError:
    logging.basicConfig(level=logging.INFO)
    logging.warning('MLP Module cannot work, probably because torch is not installed.')


# Adapted from https://github.com/scikit-learn/scikit-learn/issues/7050
def vip_efficient(model):
    t = model.x_scores_
    w = model.x_rotations_
    q = model.y_loadings_
    features_, _ = w.shape
    inner_sum = np.diag(t.T @ t @ q.T @ q)
    ss_total = np.sum(inner_sum)
    vip = np.sqrt(features_ * (w ** 2 @ inner_sum) / ss_total)
    return vip


def calculate_sensitivity_specificity(confusion_mat: np.ndarray) -> [dict[int, float], dict[int, float]]:
    sensitivity = {}
    specificity = {}

    # Total number of classes
    num_classes = len(confusion_mat)

    for class_idx in range(num_classes):
        # True Positives: Diagonal element of the confusion matrix
        tp = confusion_mat[class_idx, class_idx]

        # False Negatives: Sum of the row for the class, minus tp
        fn = np.sum(confusion_mat[class_idx, :]) - tp

        # True Negatives: Sum of all elements, minus the sum of the row and the column for the class, plus tp
        tn = np.sum(confusion_mat) - np.sum(confusion_mat[class_idx, :]) - np.sum(
            confusion_mat[:, class_idx]) + tp

        # False Positives: Sum of the column for the class, minus tp
        fp = np.sum(confusion_mat[:, class_idx]) - tp

        # Calculate sensitivity (recall) and specificity
        sensitivity[class_idx] = round(tp / (tp + fn), 3) if (tp + fn) != 0 else 0
        specificity[class_idx] = round(tn / (tn + fp), 3) if (tn + fp) != 0 else 0

    return sensitivity, specificity


def add_to_dict(all_metric, per_fold) -> None:
    for key, value in per_fold.items():
        all_metric[key].append(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Running the classification models.")

    parser.add_argument('--estimator',
                        type=str,
                        choices=['lda', 'qda', 'xgb', 'mlp', 'plsda'],
                        default='lda',
                        help='Which prediction model to use')

    parser.add_argument('--preprocessing',
                        type=str,
                        choices=['pca', 'pca_anova', 'none', 'vip', 'shap'],
                        default='none',
                        help='How/whether to transform data before inputting to classifier')

    parser.add_argument('--mlp_lr',
                        type=float,
                        help='Learning rate for the MLP model')
    parser.add_argument('--mlp_batch',
                        default=10240,
                        type=int,
                        help='Batch size for the MLP model')
    parser.add_argument('--mlp_epochs',
                        default=50,
                        type=int,
                        help='Number of epochs for the MLP model')
    parser.add_argument('--gpu',
                        type=int,
                        help='GPU Device to train model')
    parser.add_argument('--dropout_rate',
                        default=0.1,
                        type=float,
                        help='Dropout rate for model training')
    parser.add_argument('--mlp_strategy',
                        default='none',
                        type=str,
                        choices=['label_smoothing', 'none', 'weight'],
                        help='Which strategy to use with CrossEntropyLoss')
    parser.add_argument('--features_to_select',
                        type=int,
                        help='For feature selection when using VIP or SHAP')
    # 2_normal_all: Normal versus rest of the pathology groups
    # 2_cancer_all: Cancer versus rest of the pathology groups
    # 2_half: Normal + Hyperplastic versus Adenoma+Cancer
    parser.add_argument('--classes_to_predict',
                        type=str,
                        default='4',
                        choices=['3', '4', '2_normal_all', '2_cancer_all', '2_half',
                                 '2_cancer_all_nohyper', '2_normal_all_nohyper'],
                        help='How many classes to predict by the model')

    args_ret = parser.parse_args()

    return args_ret


#  python -u 01_classification.py 2>&1 | tee FILE.txt
if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)  # To log INFO but not DEBUG severity. Next is WARNING

    args = parse_args()

    logging.info(args)

    GROUP_TO_NAME = {
        1: 'Normal',  # 0
        2: 'Adenoma',  # 1
        3: 'Hyperplastic',  # 2
        4: 'Cancer'  # 3
    }

    if args.classes_to_predict == '3':
        GROUP_TO_NAME = {
            1: 'Normal +',
            2: 'Adenoma',
            3: 'Cancer'
        }
    elif args.classes_to_predict.startswith('2_normal_all'):
        GROUP_TO_NAME = {
            1: 'Normal',
            2: 'Not Normal -' if args.classes_to_predict.endswith('nohyper') else 'Not Normal'
        }
    elif args.classes_to_predict.startswith('2_cancer_all'):
        GROUP_TO_NAME = {
            1: 'Not Cancer -' if args.classes_to_predict.endswith('nohyper') else 'Not Cancer',
            2: 'Cancer'
        }
    elif args.classes_to_predict == '2_half':
        GROUP_TO_NAME = {
            1: 'Normal +',
            2: 'Cancer +'
        }

    all_data = np.load('/local/scratch/Data/TROPHY/numpy/data.npy').T
    sample_groups = np.load('/local/scratch/Data/TROPHY/numpy/sample_groups.npy')
    sample_patients = np.load('/local/scratch/Data/TROPHY/numpy/sample_nums.npy')

    all_data = all_data
    sample_patients = sample_patients.flatten()

    # Because of XGBoost classes
    sample_groups[sample_groups == 1] = 0
    sample_groups[sample_groups == 2] = 1
    sample_groups[sample_groups == 3] = 2
    sample_groups[sample_groups == 4] = 3

    all_sens = {}
    all_spec = {}
    all_accs = {}
    all_fprs = {}
    all_overall_accs = []

    for i in range(len(GROUP_TO_NAME)):
        all_sens[i] = []
        all_spec[i] = []
        all_accs[i] = []
        all_fprs[i] = []

    # all_accs = []
    # global_pred = np.zeros(sample_patients.shape, dtype=np.int64)
    skf = StratifiedGroupKFold(n_splits=10)

    trainer = Trainer()
    num_training_folds = 2
    validation_test_folds = 2

    for i in range(num_training_folds * validation_test_folds):
        logging.info(f'Fold {i}...')
        train_fold_number, val_fold_number = get_fold_numbers(i, validation_test_folds)
        X_train, y_train, val_data, val_classes, X_test, y_test = trainer.load_data(1, 5020, num_training_folds, validation_test_folds, training_fold_number=train_fold_number, val_fold_number=val_fold_number, return_loaders=False)
        # X_train, y_train = all_data[train_idx, :], sample_groups[train_idx]
        # X_test, y_test = all_data[test_idx, :], sample_groups[test_idx]

        # Doing it here rather than before to keep main outer folds division consistent
        if args.classes_to_predict.endswith('nohyper'):
            # train_idx = train_idx[y_train != 2]
            # test_idx = test_idx[y_test != 2]
            X_train = X_train[y_train != 2]
            X_test = X_test[y_test != 2]
            y_train = y_train[y_train != 2]
            y_test = y_test[y_test != 2]
            logging.info('Hyperplastic samples removed.')

        if args.classes_to_predict == '3':
            y_train[y_train == 2] = 0
            y_train[y_train == 3] = 2
            y_test[y_test == 2] = 0
            y_test[y_test == 3] = 2
        elif args.classes_to_predict.startswith('2_normal_all'):
            y_train[y_train == 2] = 1
            y_train[y_train == 3] = 1
            y_test[y_test == 2] = 1
            y_test[y_test == 3] = 1
        elif args.classes_to_predict.startswith('2_cancer_all'):
            y_train[y_train == 1] = 0
            y_train[y_train == 2] = 0
            y_train[y_train == 3] = 1
            y_test[y_test == 1] = 0
            y_test[y_test == 2] = 0
            y_test[y_test == 3] = 1
        elif args.classes_to_predict == '2_half':
            y_train[y_train == 2] = 0
            y_train[y_train == 3] = 1
            y_test[y_test == 2] = 0
            y_test[y_test == 3] = 1

        logging.debug(f'Train dist: {np.unique(y_train, return_counts=True)}')
        logging.debug(f'Test dist: {np.unique(y_test, return_counts=True)}')

        # PCA mean-centres the data based on training's mean
        if args.preprocessing == 'pca':
            pca = PCA(n_components=25)
            X_train = pca.fit_transform(X_train)
            X_test = pca.transform(X_test)
        elif args.preprocessing == 'pca_anova':
            pca = PCA(n_components=25)
            X_train = pca.fit_transform(X_train)
            X_test = pca.transform(X_test)

            _, p_values = f_classif(X_train, y_train)
            logging.debug(f'p_values: {p_values}')
            discrim_values = np.where(p_values < 0.05)[0]
            logging.info(f'Number of PCA components selected: {len(discrim_values)}')

            X_train = X_train[:, discrim_values]
            X_test = X_test[:, discrim_values]
        elif args.preprocessing == 'vip':
            vips_file = os.path.join('processed_files', f'vips_{args.classes_to_predict}_{i}.npy')
            if os.path.isfile(vips_file):
                vips = np.load(vips_file)
            else:
                logging.info('VIP scores not found. Calculating them...')
                enc = OneHotEncoder()
                y_tmp = enc.fit_transform(y_train.reshape(-1, 1))  # converts to sparse
                clf = PLSRegression(n_components=10)
                clf.fit(X_train, y_tmp.toarray())
                vips = vip_efficient(clf)
                np.save(vips_file, vips)

            if args.features_to_select is None:
                logging.info(f'Number of VIPs>1 selected: {np.where(vips > 1)[0].shape[0]}')
                X_train = X_train[:, vips > 1]
                X_test = X_test[:, vips > 1]
            else:
                sorted_idx = np.argsort(vips)
                logging.info(f'Selecting {args.features_to_select} VIP features...')
                X_train = X_train[:, sorted_idx[-args.features_to_select:]]
                X_test = X_test[:, sorted_idx[-args.features_to_select:]]
        elif args.preprocessing == 'shap':
            shap_file = os.path.join('processed_files', f'shap_{args.classes_to_predict}_ids_{i}.npy')
            if os.path.isfile(shap_file):
                shap_values_summed = np.load(shap_file)
                sorted_idx = np.argsort(shap_values_summed)
            else:
                logging.info('SHAP scores not found. Calculating them...')
                clf = xgb.XGBClassifier(n_jobs=20)
                clf.fit(X_train, y_train)
                explainer = shap.Explainer(clf)
                shap_values = explainer(X_train).values
                # samples X features X classes
                shap_values_summed = np.sum(np.mean(np.abs(shap_values), axis=0), axis=1)
                np.save(shap_file, shap_values_summed)
                sorted_idx = np.argsort(shap_values_summed)

            num_feats = args.features_to_select if args.features_to_select is not None else 400
            logging.info(f'Selecting {num_feats} SHAP features...')
            X_train = X_train[:, sorted_idx[-num_feats:]]
            X_test = X_test[:, sorted_idx[-num_feats:]]
        elif args.preprocessing == 'none':
            pass
        else:
            logging.critical('Preprocessing Method Not Recognised')
            sys.exit(1)

        if args.estimator == 'lda':
            clf = LinearDiscriminantAnalysis()
        elif args.estimator == 'qda':
            clf = QuadraticDiscriminantAnalysis()
        elif args.estimator == 'xgb':
            clf = xgb.XGBClassifier(n_jobs=20)
        elif args.estimator == 'mlp':
            input_size = X_train.shape[1]
            output_size = 4
            hidden_sizes = [1024, 1024, 512, 128, 32]

            ratio_classes = len(y_train) / np.unique(y_train, return_counts=True)[1]

            clf = MainMLPClassifier(input_size, output_size, hidden_sizes,
                                    lr=args.mlp_lr, batch_size=args.mlp_batch, epochs=args.mlp_epochs,
                                    gpu_device=args.gpu, dropout_rate=args.dropout_rate,
                                    criterion_strategy=args.mlp_strategy, ratio_classes=ratio_classes)
        elif args.estimator == 'plsda':
            enc = OneHotEncoder()
            y_train = enc.fit_transform(y_train.reshape(-1, 1)).toarray()
            clf = PLSRegression(n_components=10)
        else:
            logging.critical('Estimator Not Recognised')
            sys.exit(1)

        if args.estimator == 'mlp':
            skf_in = StratifiedGroupKFold(n_splits=10)

            for train_in_idx, val_in_idx in skf_in.split(X_train, y_train, sample_patients[train_idx]):
                X_train_in, y_train_in = X_train[train_in_idx, :], y_train[train_in_idx]
                X_val, y_val = X_train[val_in_idx, :], y_train[val_in_idx]

                clf.fit(X_train_in, y_train_in, X_val, y_val)
                break
        else:
            clf.fit(X_train, y_train)

        if args.estimator == 'plsda':
            y_pred = clf.predict(X_test).argmax(1)
        else:
            y_pred = clf.predict(X_test)
        logging.debug(np.unique(y_pred, return_counts=True))

        # global_pred[test_idx] = y_pred

        binary_end = True
        if binary_end:
            y_pred[y_pred <3] = 0
            y_pred[y_pred >= 3] = 1
            y_test[y_test < 3] = 0
            y_test[y_test >= 3] = 1

        sensitivity, specificity, accuracy, fpr, overall_accuracy = calculate_performance_stats_by_class(confusion_matrix(y_test, y_pred), return_as_dict=True)
        # acc = accuracy_score(y_test, y_pred)

        add_to_dict(all_sens, sensitivity)
        add_to_dict(all_spec, specificity)
        add_to_dict(all_accs, accuracy)
        add_to_dict(all_fprs, fpr)
        all_overall_accs.append(overall_accuracy)
        # all_accs.append(acc)
        logging.info(f'Overall Accuracy: {overall_accuracy:.3f}, Sens: {[round(i, 3) for i in sensitivity.values()]} '
                     f'Spec: {[round(i, 3) for i in specificity.values()]}'
                     f'Acc: {[round(i, 3) for i in accuracy.values()]}'
                     f'FPR: {[round(i, 3) for i in fpr.values()]}')

        if args.classes_to_predict == '4':
            label_classes = [0, 1, 2, 3]
            target_names = ['Normal', 'Adenoma', 'Hyperplastic', 'Cancer']
        elif args.classes_to_predict == '3':
            label_classes = [0, 1, 2]
            target_names = ['Normal +', 'Adenoma', 'Cancer']
        elif args.classes_to_predict.startswith('2_normal_all'):
            label_classes = [0, 1]
            target_names = ['Normal', 'Not Normal']
            if args.classes_to_predict.endswith('nohyper'):
                target_names[1] = 'Not Normal -'
        elif args.classes_to_predict.startswith('2_cancer_all'):
            label_classes = [0, 1]
            target_names = ['Not Cancer', 'Cancer']
            if args.classes_to_predict.endswith('nohyper'):
                target_names[0] = 'Not Cancer -'
        elif args.classes_to_predict == '2_half':
            label_classes = [0, 1]
            target_names = ['Normal +', 'Cancer +']
        else:
            logging.critical('Classes_to_predict argparse variable not recognised.')
            sys.exit(1)
        logging.debug(classification_report(y_test, y_pred, labels=label_classes,
                                            target_names=target_names,
                                            zero_division=0))

    print()
    print('Sensitivity:')
    for k, val in all_sens.items():
        print(f'{GROUP_TO_NAME[k + 1]}: \t {np.mean(val):.2f} (+/- {np.std(val):.3f})')
    print()
    print('Specificity:')
    for k, val in all_spec.items():
        print(f'{GROUP_TO_NAME[k + 1]}: \t {np.mean(val):.2f} (+/- {np.std(val):.3f})')
    print()
    print(f'Accuracy:')
    for k, val in all_accs.items():
        print(f'{GROUP_TO_NAME[k + 1]}: \t {np.mean(val):.2f} (+/- {np.std(val):.3f})')
    print()
    print('FPR:')
    for k, val in all_fprs.items():
        print(f'{GROUP_TO_NAME[k + 1]}: \t {np.mean(val):.2f} (+/- {np.std(val):.3f})')
    print()
    print(f'Overall Accuracy: {np.mean(all_overall_accs):.3f} (+/- {np.std(all_overall_accs):.3f})')
    json.dump({'all_overall_accs': all_overall_accs,
               'all_sens': all_sens,
               'all_spec': all_spec,
               'all_accs': all_accs,
               'all_fprs': all_fprs},
              open(os.path.join('results',
                                f'metrics_{args.estimator}_{args.preprocessing}_{args.classes_to_predict}_{args.features_to_select}.json'),
                   'w'))

    '''
    print('\n')
    print('GLOBAL METRICS:')
    for class_i in range(4):
        print(GROUP_TO_NAME[class_i + 1], ':')
        int_sample_groups = sample_groups.astype(np.int64)
        tp_i = np.array((int_sample_groups == class_i) & (global_pred == class_i)).sum()
        fp_i = np.array((int_sample_groups != class_i) & (global_pred == class_i)).sum()
        tn_i = np.array((int_sample_groups != class_i) & (global_pred != class_i)).sum()
        fn_i = np.array((int_sample_groups == class_i) & (global_pred != class_i)).sum()
        print('\tSensitivity:', round(tp_i / (tp_i + fn_i), 3))
        print('\tSpecificity:', round(tn_i / (tn_i + fp_i), 3))
    '''
