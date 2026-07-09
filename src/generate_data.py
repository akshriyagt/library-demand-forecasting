"""
generate_data.py
Generates a synthetic 2-year library checkout dataset for a college library.
Simulates exam-season spikes, subject popularity, and weekly seasonality.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

# ---- Config ----
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 12, 31)

SUBJECTS = {
    "Data Structures & Algorithms": 1.6,
    "Machine Learning": 1.7,
    "Deep Learning": 1.5,
    "Data Analytics & Statistics": 1.4,
    "Database Management Systems": 1.3,
    "Artificial Intelligence": 1.4,
    "Natural Language Processing": 1.1,
    "Big Data & Cloud Computing": 1.0,
    "Operating Systems": 1.1,
    "Computer Networks": 0.9,
    "Python Programming": 1.3,
    "Data Visualization": 0.9,
    "Discrete Mathematics & Probability": 0.8,
    "Software Engineering": 0.7,
    "Computer Vision": 0.9,
}

BOOKS = [
    # Data Structures & Algorithms
    ("Introduction to Algorithms (CLRS)", "Data Structures & Algorithms"),
    ("Data Structures Using C (Reema Thareja)", "Data Structures & Algorithms"),
    ("Data Structures and Algorithms in Python (Goodrich)", "Data Structures & Algorithms"),

    # Machine Learning
    ("Pattern Recognition and Machine Learning (Bishop)", "Machine Learning"),
    ("Hands-On Machine Learning (Geron)", "Machine Learning"),
    ("The Elements of Statistical Learning (Hastie et al.)", "Machine Learning"),
    ("Machine Learning (Tom Mitchell)", "Machine Learning"),

    # Deep Learning
    ("Deep Learning (Goodfellow, Bengio, Courville)", "Deep Learning"),
    ("Neural Networks and Deep Learning (Michael Nielsen)", "Deep Learning"),
    ("Deep Learning with Python (Francois Chollet)", "Deep Learning"),

    # Data Analytics & Statistics
    ("Python for Data Analysis (Wes McKinney)", "Data Analytics & Statistics"),
    ("Practical Statistics for Data Scientists", "Data Analytics & Statistics"),
    ("Data Science from Scratch (Joel Grus)", "Data Analytics & Statistics"),
    ("An Introduction to Statistical Learning", "Data Analytics & Statistics"),

    # Database Management Systems
    ("Database System Concepts (Silberschatz)", "Database Management Systems"),
    ("Fundamentals of Database Systems (Elmasri)", "Database Management Systems"),
    ("SQL for Data Analysis", "Database Management Systems"),

    # Artificial Intelligence
    ("Artificial Intelligence: A Modern Approach (Russell & Norvig)", "Artificial Intelligence"),
    ("Artificial Intelligence (Rich & Knight)", "Artificial Intelligence"),

    # NLP
    ("Speech and Language Processing (Jurafsky & Martin)", "Natural Language Processing"),
    ("Natural Language Processing with Python (NLTK Book)", "Natural Language Processing"),

    # Big Data & Cloud
    ("Hadoop: The Definitive Guide", "Big Data & Cloud Computing"),
    ("Big Data: Principles and Best Practices", "Big Data & Cloud Computing"),
    ("Designing Data-Intensive Applications (Kleppmann)", "Big Data & Cloud Computing"),

    # Operating Systems
    ("Operating System Concepts (Galvin)", "Operating Systems"),
    ("Modern Operating Systems (Tanenbaum)", "Operating Systems"),

    # Computer Networks
    ("Computer Networking (Kurose & Ross)", "Computer Networks"),
    ("Data Communications and Networking (Forouzan)", "Computer Networks"),

    # Python Programming
    ("Python Crash Course (Eric Matthes)", "Python Programming"),
    ("Automate the Boring Stuff with Python", "Python Programming"),
    ("Fluent Python (Luciano Ramalho)", "Python Programming"),

    # Data Visualization
    ("Storytelling with Data (Cole Nussbaumer Knaflic)", "Data Visualization"),
    ("Interactive Data Visualization for the Web (Scott Murray)", "Data Visualization"),

    # Discrete Mathematics & Probability
    ("Discrete Mathematics and Its Applications (Rosen)", "Discrete Mathematics & Probability"),
    ("Probability and Statistics for Engineers (Walpole)", "Discrete Mathematics & Probability"),

    # Software Engineering
    ("Software Engineering (Sommerville)", "Software Engineering"),

    # Computer Vision
    ("Computer Vision: Algorithms and Applications (Szeliski)", "Computer Vision"),
    ("Deep Learning for Computer Vision (Adrian Rosebrock)", "Computer Vision"),
]

# Approx exam windows (mid-sem + end-sem) -> higher checkout demand ~2-3 weeks before
EXAM_WINDOWS_2024 = [("2024-03-01", "2024-03-15"), ("2024-05-15", "2024-06-05"),
                      ("2024-09-01", "2024-09-15"), ("2024-11-15", "2024-12-05")]
EXAM_WINDOWS_2025 = [("2025-03-01", "2025-03-15"), ("2025-05-15", "2025-06-05"),
                      ("2025-09-01", "2025-09-15"), ("2025-11-15", "2025-12-05")]
EXAM_WINDOWS = EXAM_WINDOWS_2024 + EXAM_WINDOWS_2025

def in_exam_boost_window(date):
    """Return a multiplier if the date falls in the pre-exam ramp-up window."""
    for start_str, end_str in EXAM_WINDOWS:
        start = datetime.strptime(start_str, "%Y-%m-%d")
        end = datetime.strptime(end_str, "%Y-%m-%d")
        pre_start = start - timedelta(days=21)  # ramp-up starts 3 weeks before
        if pre_start <= date <= end:
            days_in = (date - pre_start).days
            total = (end - pre_start).days
            # triangular ramp: rises to peak at exam start, tapers during exam
            peak_point = (start - pre_start).days
            if days_in <= peak_point:
                return 1 + 2.5 * (days_in / max(peak_point, 1))
            else:
                remaining = total - days_in
                return 1 + 2.5 * (remaining / max(total - peak_point, 1))
    return 1.0

def weekday_factor(date):
    # Lower checkouts on weekends
    return 0.4 if date.weekday() >= 5 else 1.0

records = []
current = START_DATE
while current <= END_DATE:
    exam_mult = in_exam_boost_window(current)
    wd_mult = weekday_factor(current)

    for book_title, subject in BOOKS:
        subj_popularity = SUBJECTS[subject]
        base_rate = 0.35 * subj_popularity  # base average checkouts/day for this book

        expected = base_rate * exam_mult * wd_mult
        checkouts = np.random.poisson(lam=max(expected, 0.01))

        if checkouts > 0:
            records.append({
                "date": current.strftime("%Y-%m-%d"),
                "book_title": book_title,
                "subject": subject,
                "checkouts": checkouts
            })
    current += timedelta(days=1)

df = pd.DataFrame(records)
df.to_csv("data/library_checkouts.csv", index=False)
print(f"Generated {len(df)} rows -> data/library_checkouts.csv")
print(df.head())
