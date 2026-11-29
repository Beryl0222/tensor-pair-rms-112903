from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        direct, plane = bundle["captures"]
        def logical(capture):
            return {channel: tuple(capture["data"][0][i] for i in indices)
                    for channel, indices in capture["bindings"].items()}
        self.assertEqual(logical(direct), logical(plane))
        self.assertNotEqual(direct["valid"], plane["valid"])
        self.assertEqual(sum(bundle["additional_valid"][0]), len(direct["data"][0]))
        self.assertGreater(sum(len(g["channels"]) * 2 for g in bundle["groups"]), bundle["consumer"]["cell_cap"])
        self.assertIn("blue", set(bundle["groups"][0]["slots"]) & set(bundle["groups"][1]["slots"]))
        self.assertNotEqual(bundle["calibration"]["v1"]["gain"], bundle["calibration"]["v2"]["gain"])
