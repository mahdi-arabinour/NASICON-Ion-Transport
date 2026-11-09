#!/usr/bin/env python3
"""Validate documented repository paths and embedded manuscript figures (python-docx)."""
from __future__ import annotations
import hashlib,re,sys
from pathlib import Path
from zipfile import ZipFile
from docx import Document
R=Path(__file__).resolve().parents[1]
PAT=re.compile(r"(?<![A-Za-z0-9_/])(?:data|validation|ml|screening|structures|chgnet|raw_md|transport|dft|figures|tests)/[\w.\-/*]+(?:/[\w.\-/*]+)*")

def check(path,si=False):
 d=Document(path)
 all_text=[p.text for p in d.paragraphs]
 all_text +=[p.text for t in d.tables for row in t.rows for c in row.cells for p in c.paragraphs]
 errors=[];paths=set()
 for text in all_text:
  for m in PAT.finditer(text):
   rel=m.group().rstrip('.,;)'); paths.add(rel)
   if rel=='transport/DFT':continue
   if '*' in rel:
    if not list(R.glob(rel)): errors.append('No match for wildcard '+rel)
   elif not (R/rel).exists():errors.append('Missing referenced path '+rel)
 expected=sorted((R/'figures').glob('Figure_S[0-9][0-9].png' if si else 'Figure_[0-9][0-9].png'))
 with ZipFile(path) as z:
  embedded=sorted(hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if re.fullmatch(r'word/media/[^/]+\.png',n))
 archived=sorted(hashlib.sha256(x.read_bytes()).hexdigest() for x in expected)
 if embedded!=archived:errors.append(f'Embedded figure mismatch: {len(embedded)} Word images, {len(archived)} repository figures')
 print(path.name,':',len(paths),'path references,',len(expected),'figure hashes;',len(errors),'issues')
 for x in errors:print(' ERROR:',x)
 return not errors

if __name__=='__main__':
 if len(sys.argv)!=3:raise SystemExit('Usage: python3 validation/check_manuscript_links.py MAIN.docx SI.docx')
 raise SystemExit(0 if (check(Path(sys.argv[1])) and check(Path(sys.argv[2]),True)) else 1)
