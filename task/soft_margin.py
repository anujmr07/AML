from Data.soft_margin_data import generate_soft_margin_data
from model import train_svm
from visual import plot_svm

X, y = generate_soft_margin_data()

for C in [1, 10, 100]:
    model = train_svm(X, y, C=C)
    plot_svm(X, y, model, f"Soft Margin SVM (C={C})")
