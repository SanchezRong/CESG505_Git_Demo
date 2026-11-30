"""Validate the three nodal forces of the triangular plate element.

Run from Assignment6: python -m unittest -v validation3
"""

import csv
from pathlib import Path
import unittest

import numpy as np

from plateelement import PlateElement


class TestPlateElement(unittest.TestCase):

    def setUp(self):
        self.tests = []
        data_file = Path(__file__).with_name("examples.csv")
        with data_file.open(newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                values = np.array(row, dtype=float)
                if values.size != 20:
                    raise ValueError("Each example must contain 20 values")

                X1, X2, X3 = values[:6].reshape(3, 2)
                params = {"E": values[6], "nu": values[7]}
                U1, U2, U3 = values[8:14].reshape(3, 2)
                F1, F2, F3 = values[14:20].reshape(3, 2)

                element = PlateElement(X1, X2, X3, params)
                element.setDisp(U1, U2, U3)
                self.tests.append((element, F1, F2, F3))

        self.assertGreater(len(self.tests), 0, "No validation examples found")

    def test_F1(self):
        for case, (element, F1, F2, F3) in enumerate(self.tests, start=1):
            with self.subTest(case=case):
                actual = element.getF1()
                self.assertEqual(actual.shape, (2,))
                np.testing.assert_allclose(
                    actual, F1, rtol=1e-9, atol=1e-10,
                    err_msg=f"F1 mismatch in example {case}"
                )

    def test_F2(self):
        for case, (element, F1, F2, F3) in enumerate(self.tests, start=1):
            with self.subTest(case=case):
                actual = element.getF2()
                self.assertEqual(actual.shape, (2,))
                np.testing.assert_allclose(
                    actual, F2, rtol=1e-9, atol=1e-10,
                    err_msg=f"F2 mismatch in example {case}"
                )

    def test_F3(self):
        for case, (element, F1, F2, F3) in enumerate(self.tests, start=1):
            with self.subTest(case=case):
                actual = element.getF3()
                self.assertEqual(actual.shape, (2,))
                np.testing.assert_allclose(
                    actual, F3, rtol=1e-9, atol=1e-10,
                    err_msg=f"F3 mismatch in example {case}"
                )


if __name__ == "__main__":
    unittest.main()
