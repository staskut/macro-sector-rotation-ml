import unittest

from sector_rotation.data.french import FrenchDataError, parse_monthly_factor_csv

SAMPLE = """Description line
Another line
,Mkt-RF,SMB,HML,RMW,CMA,RF
202001,1.00,2.00,-1.00,0.50,0.25,0.10
202002,-2.00,1.00,0.00,0.25,0.10,0.08

 Annual Factors: January-December
"""


class FrenchFactorTests(unittest.TestCase):
    def test_parses_monthly_rows_as_decimal_returns(self) -> None:
        result = parse_monthly_factor_csv(SAMPLE)

        self.assertEqual(str(result.loc[0, "month"]), "2020-01")
        self.assertAlmostEqual(result.loc[0, "mkt_rf"], 0.01)
        self.assertAlmostEqual(result.loc[0, "hml"], -0.01)

    def test_rejects_text_without_factor_header(self) -> None:
        with self.assertRaises(FrenchDataError):
            parse_monthly_factor_csv("no data here")


if __name__ == "__main__":
    unittest.main()
