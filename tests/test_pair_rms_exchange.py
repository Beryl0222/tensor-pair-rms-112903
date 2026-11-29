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

    def test_exchange_relationships(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        captures = {entry["id"]: entry for entry in bundle["captures"]}
        for request in bundle["requests"]:
            self.assertIn(request["capture"], captures)
            self.assertIn(request["cal"], bundle["calibration"])
        for group in bundle["groups"]:
            self.assertEqual(len(group["channels"]), len(bundle["upstream"][group["id"]]))
        self.assertGreater(bundle["consumers"][1]["train_tolerance"],
                           bundle["consumers"][0]["train_tolerance"])
        self.assertNotEqual(bundle["requests"][1]["cal"], bundle["requests"][2]["cal"])
