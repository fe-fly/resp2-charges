#!/usr/bin/env python
"""
Tests for the RESP2 charge pipeline.
Charges aspirin via AM1-BCC fallback path and validates output.
"""

import json
import os
import shutil
import sys
import unittest

# Ensure we can import from the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from resp2 import run_pipeline


class TestRESP2Pipeline(unittest.TestCase):
    """Integration test: charge aspirin via AM1-BCC fallback."""

    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_charges_aspirin")

    @classmethod
    def setUpClass(cls):
        """Run the pipeline once for aspirin."""
        # Clean previous test output
        if os.path.exists(cls.OUTPUT_DIR):
            shutil.rmtree(cls.OUTPUT_DIR)

        cls.report = run_pipeline(
            smiles="CC(=O)Oc1ccccc1C(=O)O",
            name="aspirin",
            output=cls.OUTPUT_DIR,
            charge=0,
            skip_xtb=False,
            force_am1bcc=True,  # Force AM1-BCC fallback path
        )

    @classmethod
    def tearDownClass(cls):
        """Clean up test output."""
        if os.path.exists(cls.OUTPUT_DIR):
            shutil.rmtree(cls.OUTPUT_DIR)

    def test_mol2_exists(self):
        """charges.mol2 must be produced."""
        mol2_path = os.path.join(self.OUTPUT_DIR, "charges.mol2")
        self.assertTrue(os.path.isfile(mol2_path), f"charges.mol2 not found at {mol2_path}")

    def test_frcmod_exists(self):
        """charges.frcmod must be produced."""
        frcmod_path = os.path.join(self.OUTPUT_DIR, "charges.frcmod")
        self.assertTrue(os.path.isfile(frcmod_path), f"charges.frcmod not found at {frcmod_path}")

    def test_report_exists(self):
        """charges_report.json must be produced."""
        report_path = os.path.join(self.OUTPUT_DIR, "charges_report.json")
        self.assertTrue(os.path.isfile(report_path), f"charges_report.json not found at {report_path}")

    def test_charge_sum_near_zero(self):
        """Total charge should be ~0 for neutral aspirin."""
        report_path = os.path.join(self.OUTPUT_DIR, "charges_report.json")
        with open(report_path) as f:
            report = json.load(f)
        self.assertAlmostEqual(report["charge_sum"], 0.0, delta=0.01,
                               msg=f"Charge sum {report['charge_sum']} not within 0.01 of 0")

    def test_method_is_am1bcc(self):
        """Should use AM1-BCC since we forced it."""
        self.assertEqual(self.report["method"], "am1-bcc")

    def test_charges_count(self):
        """Number of charges should match aspirin atom count (21 atoms with H)."""
        # Aspirin C9H8O4 = 21 atoms
        self.assertEqual(len(self.report["charges"]), 21,
                         f"Expected 21 charges, got {len(self.report['charges'])}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
