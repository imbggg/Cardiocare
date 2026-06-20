import unittest
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = pd.read_csv("data/heart.csv", header=None, na_values="?")

        df.columns = [
            "age", "sex", "cp", "trestbps", "chol", "fbs",
            "restecg", "thalach", "exang", "oldpeak",
            "slope", "ca", "thal", "target"
        ]

        df["target"] = (df["target"] > 0).astype(int)

        X = df.drop("target", axis=1)
        y = df["target"]

        cls.X_train_raw, cls.X_test_raw, cls.y_train, cls.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        scaler = StandardScaler()

        cls.X_train = scaler.fit_transform(cls.X_train_raw)
        cls.X_test = scaler.transform(cls.X_test_raw)

        cls.model = RandomForestClassifier(random_state=42)
        cls.model.fit(cls.X_train, cls.y_train)

    def test_prediction_shape(self):
        y_pred = self.model.predict(self.X_test)
        self.assertEqual(len(y_pred), len(self.X_test))

    def test_prediction_probability(self):
        proba = self.model.predict_proba(self.X_test)

        self.assertTrue(((proba >= 0) & (proba <= 1)).all())

        for row in proba:
            self.assertAlmostEqual(row.sum(), 1.0, places=5)

    def test_input_range(self):
        chol = self.X_test_raw["chol"]

        self.assertTrue((chol >= 0).all())
        self.assertTrue((chol <= 600).all())
    
    def test_deterministic(self):
        pred1 = self.model.predict(self.X_test)
        pred2 = self.model.predict(self.X_test)

        self.assertTrue((pred1 == pred2).all())


if __name__ == "__main__":
    unittest.main()