from docx import Document
from docx.shared import Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parents[1]; P=R/'publication'
ms=P/'NASICON_122_TOP100_Manuscript_20261022.docx'
d=Document(ms)
assert d.paragraphs[36].text.startswith('As an additional robustness analysis')
assert d.paragraphs[61].text.startswith('The independent fixed-parameter audit')
assert d.paragraphs[122].text.startswith('Remaining uncertainties')
add=' We also performed a separate post hoc group-exclusion refit with the fixed model settings: training on the 52 targets outside the largest joint-connected component and testing the 55 held-out targets yielded R² = 0.597 and MAE = 0.277 log10(S/cm), versus training-mean baseline MAE = 0.535. Because model-family choices were made using the wider study, this is a diagnostic of stress-test behavior, not a new independent external validation (Table S23).'
d.paragraphs[36].add_run(add)
d.paragraphs[61].add_run(' In a complementary *refit* stress test, all 55 largest-component observations were excluded from training; the fixed model achieved held-out R² = 0.597 and MAE = 0.277 versus baseline MAE = 0.535. The hyperparameter settings were not newly tuned within this stress test, so the result is supportive but not independently blind (Table S23).')
d.paragraphs[122].add_run(' The single largest-component refit is likewise a post hoc stress test rather than an unbiased prospective model-selection estimate.')
d.save(ms)

si=P/'NASICON_122_TOP100_Supplementary_20261022.docx'; s=Document(si)
assert s.paragraphs[12].text.startswith('Our supplementary group audit')
s.paragraphs[12].add_run(' As a distinct, more demanding stress test, the largest group under each blocking scheme was excluded completely from training. The same fixed ExtraTrees/XGBoost configuration was fitted only on the remaining targets, then assessed on the withheld group; the comparison to the training-mean baseline appears in Table S23. These tests were added after model-family selection and are not a replacement for fully nested outer evaluation.')
s.add_paragraph('Table S23. Separate largest-group fully withheld refit stress tests with the fixed ensemble. The model-family and parameter choices were not reselected independently within the withheld training subsets; results are supplemental diagnostics, not unbiased external test performance.',style='Caption')
df=pd.read_csv(R/'analysis_20261022/ML_LARGEST_GROUP_HELDOUT_REFIT.csv')
heads=['Grouping','Train n','Test n','Model R2','Model MAE','Train-mean MAE']
t=s.add_table(rows=1,cols=len(heads)); t.style='Table Grid'; t.alignment=WD_TABLE_ALIGNMENT.CENTER
for k,x in enumerate(heads):t.rows[0].cells[k].text=x
labels={'chemistry_grouped':'Chemistry (Mg-Zr)','publication_grouped':'Shared DOI group','chemistry_publication_connected':'Chemistry + DOI connected'}
for name,group in df.groupby('scheme',sort=False):
    a=group[group.model=='fixed_ET_XGB'].iloc[0]
    b=group[group.model=='train_mean'].iloc[0]
    fields=[labels[name],str(int(a.n_train)),str(int(a.n_test)),f'{a.r2:.3f}',f'{a.mae:.3f}',f'{b.mae:.3f}']
    c=t.add_row().cells
    for k,v in enumerate(fields):c[k].text=v
trpr=t.rows[0]._tr.get_or_add_trPr(); x=OxmlElement('w:tblHeader'); x.set(qn('w:val'),'true');trpr.append(x)
for row in t.rows:
    for cell in row.cells:
        for p in cell.paragraphs:
            for run in p.runs:run.font.size=Pt(8.5)
s.add_paragraph('The joint-connected held-out group contains 55 targets; the refit uses 52 training targets. All partitions keep linked chemistry/DOI groups disjoint. These analyses do not control the source-processing heterogeneity or establish generalization to wholly unrelated future samples.')
s.save(si)
print('POSTHOC_REFIT_ALIGNED, SI tables',len(s.tables))
