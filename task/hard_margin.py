from Data.hard_margin_data import generate_hard_margin_data
from model import train_svm
from visual import plot_svm

X, y = generate_hard_margin_data()
model = train_svm(X, y, C=1e6)

plot_svm(X, y, model, "Hard Margin SVM")
