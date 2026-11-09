#!/usr/bin/env python3
"""Stand-alone safe tests for directory shape and corruption detection."""
import pathlib
import subprocess
import sys
import unittest

ROOT=pathlib.Path(__file__).resolve().parents[1]
validator=ROOT/'validation'/'verify_release.py'

class TestExactRelease(unittest.TestCase):
 def test_exact_root(self):
  expected={'README.md','CITATION.cff','LICENSES.md','requirements.txt','reproduce.sh','raw_md','data','ml','screening','structures','chgnet','transport','dft','figures','validation','tests'}
  self.assertEqual({x.name for x in ROOT.iterdir() if x.name not in {'.pytest_cache','__pycache__','.mypy_cache','.ruff_cache'}},expected)
 def test_manifest_and_scientific_invariants(self):
  import importlib.util
  spec=importlib.util.spec_from_file_location('frozen_verifier',validator)
  mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  r=mod.verify(ROOT)
  self.assertTrue(r['scientific_static_pass'],r['errors'])
 def test_no_122_in_published_file_or_folder_names(self):
  self.assertFalse([str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if '122' in p.name])
 def test_publication_history_not_in_tree(self):
  self.assertFalse(any('publication' in p.name.lower() for p in ROOT.rglob('*') if p.is_dir()))

if __name__=='__main__':unittest.main()
