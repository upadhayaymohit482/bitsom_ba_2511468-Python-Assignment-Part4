# Part 4 - Data Visualization & Machine Learning
# Submission file: part4_visualization_ml.py
# Theme: Student Performance Analysis & Prediction

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def task_1_data_exploration(df):
    print("=" * 80)
    print("TASK 1 - DATA EXPLORATION WITH PANDAS")
    print("=" * 80)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nShape of dataset (rows, columns):")
    print(df.shape)

    print("\nData types of each column:")
    print(df.dtypes)

    print("\nSummary statistics for numeric columns:")
    print(df.describe())

    print("\nCount of students who passed and who failed:")
    print(df["passed"].value_counts())

    subject_cols = ["math", "science", "english", "history", "pe"]

    print("\nAverage score per subject for passing students:")
    print(df[df["passed"] == 1][subject_cols].mean())

    print("\nAverage score per subject for failing students:")
    print(df[df["passed"] == 0][subject_cols].mean())

    df["overall_avg"] = df[subject_cols].mean(axis=1)
    top_student = df.loc[df["overall_avg"].idxmax()]

    print("\nStudent with the highest overall average:")
    print(f"Name: {top_student['name']}")
    print(f"Average Score: {top_student['overall_avg']:.2f}")


def task_2_matplotlib(df):
    print("\n" + "=" * 80)
    print("TASK 2 - DATA VISUALIZATION WITH MATPLOTLIB")
    print("=" * 80)

    subject_cols = ["math", "science", "english", "history", "pe"]
    df["avg_score"] = df[subject_cols].mean(axis=1)

    plt.figure(figsize=(8, 5))
    subject_averages = df[subject_cols].mean()
    plt.bar(subject_averages.index, subject_averages.values, label="Average Score")
    plt.title("Average Score per Subject Across All Students")
    plt.xlabel("Subject")
    plt.ylabel("Average Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot1_bar.png")
    plt.show()

    plt.figure(figsize=(8, 5))
    math_mean = df["math"].mean()
    plt.hist(df["math"], bins=5, label="Math Scores")
    plt.axvline(math_mean, linestyle="--", label=f"Mean = {math_mean:.2f}")
    plt.title("Distribution of Math Scores")
    plt.xlabel("Math Score")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot2_histogram.png")
    plt.show()

    pass_students = df[df["passed"] == 1]
    fail_students = df[df["passed"] == 0]
    plt.figure(figsize=(8, 5))
    plt.scatter(pass_students["study_hours_per_day"], pass_students["avg_score"], label="Pass")
    plt.scatter(fail_students["study_hours_per_day"], fail_students["avg_score"], label="Fail")
    plt.title("Study Hours per Day vs Average Score")
    plt.xlabel("Study Hours per Day")
    plt.ylabel("Average Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot3_scatter.png")
    plt.show()

    plt.figure(figsize=(8, 5))
    pass_attendance = df[df["passed"] == 1]["attendance_pct"].tolist()
    fail_attendance = df[df["passed"] == 0]["attendance_pct"].tolist()
    plt.boxplot([pass_attendance, fail_attendance], tick_labels=["Pass", "Fail"])
    plt.title("Attendance Percentage for Passing vs Failing Students")
    plt.xlabel("Student Result")
    plt.ylabel("Attendance Percentage")
    plt.tight_layout()
    plt.savefig("plot4_boxplot.png")
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.plot(df["name"], df["math"], marker="o", linestyle="-", label="Math")
    plt.plot(df["name"], df["science"], marker="s", linestyle="--", label="Science")
    plt.title("Math and Science Scores of All Students")
    plt.xlabel("Student Name")
    plt.ylabel("Score")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot5_line.png")
    plt.show()


def task_3_seaborn(df):
    print("\n" + "=" * 80)
    print("TASK 3 - DATA VISUALIZATION WITH SEABORN")
    print("=" * 80)

    subject_cols = ["math", "science", "english", "history", "pe"]
    df["avg_score"] = df[subject_cols].mean(axis=1)
    df["passed_label"] = df["passed"].map({1: "Pass", 0: "Fail"})

    # For grouped summary plots, Seaborn felt faster because it automatically calculated averages
    # and applied cleaner default styling. Matplotlib gave more manual control, but it took more
    # code for formatting. For quick statistical plots, Seaborn felt easier to use.

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(data=df, x="passed_label", y="math", ax=ax1, color="skyblue")
    ax1.set_title("Average Math Score by Result")
    ax1.set_xlabel("Result")
    ax1.set_ylabel("Average Math Score")

    sns.barplot(data=df, x="passed_label", y="science", ax=ax2, color="lightgreen")
    ax2.set_title("Average Science Score by Result")
    ax2.set_xlabel("Result")
    ax2.set_ylabel("Average Science Score")

    plt.tight_layout()
    plt.savefig("plot6_seaborn_bar.png")
    plt.show()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="attendance_pct", y="avg_score", hue="passed_label")
    sns.regplot(data=df[df["passed"] == 1], x="attendance_pct", y="avg_score", scatter=False, label="Pass Trend")
    sns.regplot(data=df[df["passed"] == 0], x="attendance_pct", y="avg_score", scatter=False, label="Fail Trend")
    plt.title("Attendance Percentage vs Average Score")
    plt.xlabel("Attendance Percentage")
    plt.ylabel("Average Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plot7_seaborn_scatter.png")
    plt.show()


def task_4_machine_learning(df):
    print("\n" + "=" * 80)
    print("TASK 4 - MACHINE LEARNING WITH SCIKIT-LEARN")
    print("=" * 80)

    feature_cols = ["math", "science", "english", "history", "pe", "attendance_pct", "study_hours_per_day"]
    X = df[feature_cols]
    y = df["passed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)

    train_accuracy = accuracy_score(y_train, model.predict(X_train_scaled))
    print(f"\nTraining Accuracy: {train_accuracy:.2%}")

    test_predictions = model.predict(X_test_scaled)
    test_accuracy = accuracy_score(y_test, test_predictions)
    print(f"Test Accuracy: {test_accuracy:.2%}")

    print("\nTest Set Predictions:")
    test_names = df.loc[X_test.index, "name"]
    for name, actual, predicted in zip(test_names, y_test, test_predictions):
        status = "✅ correct" if actual == predicted else "❌ wrong"
        print(f"{name}: Actual = {actual}, Predicted = {predicted} -> {status}")

    coefficients = model.coef_[0]
    coef_pairs_sorted = sorted(
        zip(feature_cols, coefficients),
        key=lambda item: abs(item[1]),
        reverse=True
    )

    print("\nFeature Coefficients (sorted by absolute value):")
    for feature, coef in coef_pairs_sorted:
        print(f"{feature}: {coef:.4f}")

    sorted_features = [item[0] for item in coef_pairs_sorted]
    sorted_coefs = [item[1] for item in coef_pairs_sorted]
    colors = ["green" if value >= 0 else "red" for value in sorted_coefs]

    plt.figure(figsize=(10, 5))
    plt.barh(sorted_features, sorted_coefs, color=colors)
    plt.title("Feature Coefficients from Logistic Regression")
    plt.xlabel("Coefficient Value")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("plot8_feature_importance.png")
    plt.show()

    new_student = [[75, 70, 68, 65, 80, 82, 3.2]]
    new_student_scaled = scaler.transform(new_student)
    new_prediction = model.predict(new_student_scaled)[0]
    new_probability = model.predict_proba(new_student_scaled)[0]

    print("\nBonus - New Student Prediction:")
    print(f"Predicted Result: {'Pass' if new_prediction == 1 else 'Fail'}")
    print(f"Probability of Fail: {new_probability[0]:.4f}")
    print(f"Probability of Pass: {new_probability[1]:.4f}")


def main():
    df = pd.read_csv("students.csv")
    task_1_data_exploration(df.copy())
    task_2_matplotlib(df.copy())
    task_3_seaborn(df.copy())
    task_4_machine_learning(df.copy())


if __name__ == "__main__":
    main()
