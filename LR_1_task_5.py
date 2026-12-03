import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    roc_curve,
    roc_auc_score
)

df = pd.read_csv('data_metrics.csv')
print(df.head())

thresh = 0.5
df['predicted_RF'] = (df.model_RF >= thresh).astype('int')
df['predicted_LR'] = (df.model_LR >= thresh).astype('int')
print("\nЗ доданими прогнозами:")
print(df.head())


def find_TP(y_true, y_pred):
    return int(np.sum((y_true == 1) & (y_pred == 1)))


def find_FN(y_true, y_pred):
    return int(np.sum((y_true == 1) & (y_pred == 0)))


def find_FP(y_true, y_pred):
    return int(np.sum((y_true == 0) & (y_pred == 1)))


def find_TN(y_true, y_pred):
    return int(np.sum((y_true == 0) & (y_pred == 0)))


def find_conf_matrix_values(y_true, y_pred):
    TP = find_TP(y_true, y_pred)
    FN = find_FN(y_true, y_pred)
    FP = find_FP(y_true, y_pred)
    TN = find_TN(y_true, y_pred)
    return TP, FN, FP, TN


def popovych_confusion_matrix(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return np.array([[TN, FP], [FN, TP]])


y_true = df.actual_label.values
y_pred_RF = df.predicted_RF.values
y_pred_LR = df.predicted_LR.values

print("\nTP:", find_TP(y_true, y_pred_RF))
print("FN:", find_FN(y_true, y_pred_RF))
print("FP:", find_FP(y_true, y_pred_RF))
print("TN:", find_TN(y_true, y_pred_RF))
print("Confusion matrix RF:\n", popovych_confusion_matrix(y_true, y_pred_RF))

assert np.array_equal(
    popovych_confusion_matrix(y_true, y_pred_RF),
    confusion_matrix(y_true, y_pred_RF)
), 'popovych_confusion_matrix() is not correct for RF'
assert np.array_equal(
    popovych_confusion_matrix(y_true, y_pred_LR),
    confusion_matrix(y_true, y_pred_LR)
), 'popovych_confusion_matrix() is not correct for LR'

def popovych_accuracy_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return (TP + TN) / (TP + TN + FP + FN)


def popovych_recall_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FN)


def popovych_precision_score(y_true, y_pred):
    TP, FN, FP, TN = find_conf_matrix_values(y_true, y_pred)
    return TP / (TP + FP)


def popovych_f1_score(y_true, y_pred):
    recall = popovych_recall_score(y_true, y_pred)
    precision = popovych_precision_score(y_true, y_pred)
    return 2 * (precision * recall) / (precision + recall)


assert np.isclose(popovych_accuracy_score(y_true, y_pred_RF), accuracy_score(y_true, y_pred_RF))
assert np.isclose(popovych_accuracy_score(y_true, y_pred_LR), accuracy_score(y_true, y_pred_LR))
assert np.isclose(popovych_recall_score(y_true, y_pred_RF), recall_score(y_true, y_pred_RF))
assert np.isclose(popovych_recall_score(y_true, y_pred_LR), recall_score(y_true, y_pred_LR))
assert np.isclose(popovych_precision_score(y_true, y_pred_RF), precision_score(y_true, y_pred_RF))
assert np.isclose(popovych_precision_score(y_true, y_pred_LR), precision_score(y_true, y_pred_LR))
assert np.isclose(popovych_f1_score(y_true, y_pred_RF), f1_score(y_true, y_pred_RF))
assert np.isclose(popovych_f1_score(y_true, y_pred_LR), f1_score(y_true, y_pred_LR))

print("\n=== Порівняння моделей RF та LR (threshold = 0.5) ===")
print(f"Accuracy  RF: {popovych_accuracy_score(y_true, y_pred_RF):.3f} | LR: {popovych_accuracy_score(y_true, y_pred_LR):.3f}")
print(f"Recall    RF: {popovych_recall_score(y_true, y_pred_RF):.3f} | LR: {popovych_recall_score(y_true, y_pred_LR):.3f}")
print(f"Precision RF: {popovych_precision_score(y_true, y_pred_RF):.3f} | LR: {popovych_precision_score(y_true, y_pred_LR):.3f}")
print(f"F1        RF: {popovych_f1_score(y_true, y_pred_RF):.3f} | LR: {popovych_f1_score(y_true, y_pred_LR):.3f}")

y_pred_RF_025 = (df.model_RF >= 0.25).astype('int').values
print("\n=== Порівняння порогів для RF ===")
print("Scores with threshold = 0.50:")
print(f"  Accuracy RF:  {popovych_accuracy_score(y_true, y_pred_RF):.3f}")
print(f"  Recall RF:    {popovych_recall_score(y_true, y_pred_RF):.3f}")
print(f"  Precision RF: {popovych_precision_score(y_true, y_pred_RF):.3f}")
print(f"  F1 RF:        {popovych_f1_score(y_true, y_pred_RF):.3f}")

print("\nScores with threshold = 0.25:")
print(f"  Accuracy RF:  {popovych_accuracy_score(y_true, y_pred_RF_025):.3f}")
print(f"  Recall RF:    {popovych_recall_score(y_true, y_pred_RF_025):.3f}")
print(f"  Precision RF: {popovych_precision_score(y_true, y_pred_RF_025):.3f}")
print(f"  F1 RF:        {popovych_f1_score(y_true, y_pred_RF_025):.3f}")

fpr_RF, tpr_RF, thresholds_RF = roc_curve(y_true, df.model_RF.values)
fpr_LR, tpr_LR, thresholds_LR = roc_curve(y_true, df.model_LR.values)

auc_RF = roc_auc_score(y_true, df.model_RF.values)
auc_LR = roc_auc_score(y_true, df.model_LR.values)
print(f"\nAUC RF: {auc_RF:.3f}")
print(f"AUC LR: {auc_LR:.3f}")

plt.figure()
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF')
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR')
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (RF vs LR)')
plt.show()

plt.figure()
plt.plot(fpr_RF, tpr_RF, 'r-', label='RF AUC: %.3f' % auc_RF)
plt.plot(fpr_LR, tpr_LR, 'b-', label='LR AUC: %.3f' % auc_LR)
plt.plot([0, 1], [0, 1], 'k-', label='random')
plt.plot([0, 0, 1, 1], [0, 1, 1, 1], 'g-', label='perfect')
plt.legend()
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve with AUC (RF vs LR)')
plt.show()