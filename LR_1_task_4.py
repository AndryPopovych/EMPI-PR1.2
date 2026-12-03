import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from utilities import visualize_classifier

input_file = 'data_multivar_nb.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

classifier = GaussianNB()
classifier.fit(X, y)
y_pred = classifier.predict(X)

accuracy = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Accuracy of Naive Bayes classifier (full data) =", round(accuracy, 2), "%")
visualize_classifier(classifier, X, y, title='Naive Bayes (Full dataset - Рис. 5)')

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=3
)
classifier_new = GaussianNB()
classifier_new.fit(X_train, y_train)
y_test_pred = classifier_new.predict(X_test)

accuracy_run1 = 100.0 * (y_test == y_test_pred).sum() / X_test.shape[0]
print("Accuracy of the new classifier (Run 1, random_state=3) =", round(accuracy_run1, 2), "%")
visualize_classifier(classifier_new, X_test, y_test, title='Naive Bayes (Test Run 1 - Рис. 6)')

num_folds = 3
accuracy_values = cross_val_score(classifier, X, y, scoring='accuracy', cv=num_folds)
print("CV Accuracy:  " + str(round(100 * accuracy_values.mean(), 2)) + "%")

precision_values = cross_val_score(classifier, X, y, scoring='precision_weighted', cv=num_folds)
print("CV Precision: " + str(round(100 * precision_values.mean(), 2)) + "%")

recall_values = cross_val_score(classifier, X, y, scoring='recall_weighted', cv=num_folds)
print("CV Recall:    " + str(round(100 * recall_values.mean(), 2)) + "%")

f1_values = cross_val_score(classifier, X, y, scoring='f1_weighted', cv=num_folds)
print("CV F1:        " + str(round(100 * f1_values.mean(), 2)) + "%")

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X, y, test_size=0.2, random_state=42
)
classifier_run2 = GaussianNB()
classifier_run2.fit(X_train2, y_train2)
y_test_pred2 = classifier_run2.predict(X_test2)

accuracy_run2 = 100.0 * (y_test2 == y_test_pred2).sum() / X_test2.shape[0]
print("Accuracy of the new classifier (Run 2, random_state=42) =", round(accuracy_run2, 2), "%")
visualize_classifier(classifier_run2, X_test2, y_test2, title='Naive Bayes (Test Run 2 - Рис. 7)')