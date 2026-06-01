import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib

# Load trained model
model = joblib.load("BestStudentModel.pkl")

# Predict function
def predict_score():

    try:
        gender = gender_var.get()
        prep = prep_var.get()

        math_score = float(math_entry.get())
        reading_score = float(reading_entry.get())
        writing_score = float(writing_entry.get())

        # Convert categorical values
        gender_num = 0 if gender == "Male" else 1
        prep_num = 0 if prep == "None" else 1

        # Create dataframe
        user_data = pd.DataFrame(
            [[
                gender_num,
                prep_num,
                math_score,
                reading_score,
                writing_score
            ]],
            columns=[
                'gender',
                'test preparation course',
                'math score',
                'reading score',
                'writing score'
            ]
        )

        prediction = model.predict(user_data)[0]

        result_label.config(
            text=f"Predicted Average Score: {prediction:.2f}"
        )

    except Exception as e:
        messagebox.showerror(
            "Error",
            str(e)
        )

# Window
root = tk.Tk()
root.title("Student Score Predictor")
root.geometry("400x450")

title = tk.Label(
    root,
    text="Student Average Score Predictor",
    font=("Arial", 14, "bold")
)
title.pack(pady=10)

# Gender
tk.Label(root, text="Gender").pack()

gender_var = tk.StringVar()
gender_combo = ttk.Combobox(
    root,
    textvariable=gender_var,
    values=["Male", "Female"]
)
gender_combo.pack()

# Test Prep
tk.Label(root, text="Test Preparation").pack()

prep_var = tk.StringVar()
prep_combo = ttk.Combobox(
    root,
    textvariable=prep_var,
    values=["None", "Completed"]
)
prep_combo.pack()

# Math
tk.Label(root, text="Math Score").pack()
math_entry = tk.Entry(root)
math_entry.pack()

# Reading
tk.Label(root, text="Reading Score").pack()
reading_entry = tk.Entry(root)
reading_entry.pack()

# Writing
tk.Label(root, text="Writing Score").pack()
writing_entry = tk.Entry(root)
writing_entry.pack()

# Predict button
predict_button = tk.Button(
    root,
    text="Predict",
    command=predict_score
)
predict_button.pack(pady=20)

# Result
result_label = tk.Label(
    root,
    text="",
    font=("Arial", 12, "bold")
)
result_label.pack()

root.mainloop()