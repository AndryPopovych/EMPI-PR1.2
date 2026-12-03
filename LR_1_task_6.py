import numpy as np
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from utilities import visualize_classifier

input_file = 'data_multivar_nb.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=3
)

svm_classifier = SVC(kernel='rbf', C=1.0, random_state=3)
svm_classifier.fit(X_train, y_train)
y_test_pred_svm = svm_classifier.predict(X_test)
svm_test_acc = 100.0 * (y_test == y_test_pred_svm).sum() / X_test.shape[0]

nb_classifier = GaussianNB()
nb_classifier.fit(X_train, y_train)
y_test_pred_nb = nb_classifier.predict(X_test)
nb_test_acc = 100.0 * (y_test == y_test_pred_nb).sum() / X_test.shape[0]

num_folds = 3
metrics = [
    ('Accuracy', 'accuracy'),
    ('Precision', 'precision_weighted'),
    ('Recall', 'recall_weighted'),
    ('F1', 'f1_weighted')
]

print("=== Порівняння SVM та Naive Bayes (Test 20%) ===")
print(f"Test Accuracy  SVM: {svm_test_acc:.2f}% | Naive Bayes: {nb_test_acc:.2f}%")

print("\n=== Потрійна перехресна перевірка (3-fold CV) ===")
for label, scoring in metrics:
    svm_score = 100 * cross_val_score(SVC(kernel='rbf', C=1.0), X, y, scoring=scoring, cv=num_folds).mean()
    nb_score = 100 * cross_val_score(GaussianNB(), X, y, scoring=scoring, cv=num_folds).mean()
    print(f"{label:<10} SVM: {svm_score:.2f}% | Naive Bayes: {nb_score:.2f}%")

visualize_classifier(svm_classifier, X_test, y_test, title='SVM Classifier (Test dataset)')