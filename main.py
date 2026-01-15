"""
main.py
Entry point for Margin SVM experiments
"""

# Hard margin imports
from Data.hard_margin_data import generate_hard_margin_data

# Soft margin imports
from Data.soft_margin_data import generate_soft_margin_data

# Model & visualization
from model import train_svm
from visual import plot_svm


def run_hard_margin():
    print("Running Hard Margin SVM...")

    X, y = generate_hard_margin_data()
    model = train_svm(X, y, C=1e6)

    print("Number of support vectors:", len(model.support_vectors_))
    plot_svm(X, y, model, "Hard Margin SVM")


def run_soft_margin():
    print("Running Soft Margin SVM...")

    X, y = generate_soft_margin_data()

    for C in [1, 10, 100]:
        print(f"Training Soft Margin SVM with C={C}")
        model = train_svm(X, y, C=C)

        print("Number of support vectors:", len(model.support_vectors_))
        plot_svm(X, y, model, f"Soft Margin SVM (C={C})")


if __name__ == "__main__":
    run_hard_margin()
    run_soft_margin()
