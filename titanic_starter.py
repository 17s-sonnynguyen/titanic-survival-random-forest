# Titanic starter: paste this whole file into one Kaggle notebook cell and run it.
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Load the data (finds the folder wherever Kaggle mounted it)
matches = [p for p in Path("/kaggle/input").rglob("train.csv")
           if (p.parent / "test.csv").exists()]
if not matches:
    raise FileNotFoundError("Titanic data not attached. Click 'Add Input' and add the Titanic competition.")
folder = matches[0].parent
train = pd.read_csv(folder / "train.csv")   # 891 passengers, survival known
test = pd.read_csv(folder / "test.csv")     # 418 passengers, survival unknown

# 2. Create a few more useful columns
def add_features(df):
    df = df.copy()
    # "Braund, Mr. Owen Harris" -> "Mr"
    title = df["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df["Title"] = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    return df

train, test = add_features(train), add_features(test)

numbers = ["Pclass", "Age", "Fare", "FamilySize"]
categories = ["Sex", "Embarked", "Title"]
X, y = train[numbers + categories], train["Survived"]

# 3. Fill in missing values, turn text into numbers, then fit a random forest
prepare = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numbers),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), categories),
])
model = make_pipeline(prepare, RandomForestClassifier(
    n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42))

# 4. Estimate accuracy on passengers the model has not seen
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=folds)
print(f"Estimated accuracy: {scores.mean():.3f}")

# 5. Train on everyone, predict the test passengers, save the file
model.fit(X, y)
submission = pd.DataFrame({"PassengerId": test["PassengerId"],
                           "Survived": model.predict(test[numbers + categories])})
submission.to_csv("submission.csv", index=False)
print(f"Saved submission.csv with {len(submission)} rows")
