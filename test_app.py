import json
from pathlib import Path
import unittest

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from profiles import FIELDS, NAMES
from report import band, make_pdf
from train_models import OUT, dataset, evaluate


def session():
    return AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()


class CheckModels(unittest.TestCase):
    def test_held_out_scores(self):
        for key in NAMES:
            x, test, y, labels = dataset(key)
            self.assertTrue(set(x.index).isdisjoint(test.index))
            self.assertTrue(pd.merge(x, test, how="inner").empty)
            model = joblib.load(OUT / f"{key}_rf_model.pkl")
            self.assertEqual(set(model.feature_names_in_), set(FIELDS[key]))
            self.assertEqual(model.named_steps["prepare"].named_transformers_["num"]
                             .named_steps["scale"].n_samples_seen_, len(x))
            saved = json.loads((OUT / f"{key}_summary.json").read_text())
            for field, value in evaluate(model, test, labels).items():
                self.assertEqual(saved[field], value)

    def test_bands_and_pdf(self):
        self.assertEqual([band(x) for x in (0, .3, .7, 1)], ["Low", "Moderate", "High", "High"])
        first = make_pdf({"heart": .2})
        second = make_pdf({"stroke": .9})
        self.assertTrue(first.startswith(b"%PDF-") and second.startswith(b"%PDF-"))
        self.assertNotEqual(first, second)

    def test_pages_and_isolation(self):
        a = session()
        pages = a.radio[0].options
        self.assertEqual(len(pages), 8)
        for i, page in enumerate(pages):
            a.radio[0].set_value(page).run()
            self.assertFalse(a.exception)
            if 1 <= i <= 3:
                a.button[0].click().run()
                self.assertFalse(a.exception)
                self.assertTrue(a.metric[0].value.endswith("%"))
            if i in (4, 5):
                for k in NAMES:
                    a.selectbox[0].set_value(k).run()
                    self.assertFalse(a.exception)
        self.assertEqual(len(a.session_state["results"]), 3)
        b = session()
        b.radio[0].set_value(pages[6]).run()
        self.assertFalse(b.session_state["results"])
        self.assertFalse(b.get("download_button"))
        a.radio[0].set_value(pages[1]).run()
        a.number_input[0].set_value(62).run()
        self.assertNotIn("heart", a.session_state["results"])
        a.button[1].click().run()
        self.assertEqual(a.number_input[0].value, 54)
        a.radio[0].set_value(pages[6]).run()
        self.assertEqual(len(a.get("download_button")), 1)
        a.button[0].click().run()
        self.assertFalse(a.exception)
        self.assertFalse(a.session_state["results"])


if __name__ == "__main__":
    unittest.main()
