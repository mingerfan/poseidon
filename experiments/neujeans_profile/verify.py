"""Independently verify the final workbook, raw tables and clean/diagnostic runs."""
import csv
import json
import sys
import zipfile
from pathlib import Path
from openpyxl import load_workbook
out=Path(sys.argv[1]).resolve()
folder=out/'report'
book=folder/'NeuJeans-Q20-四方案统计.xlsx'
with zipfile.ZipFile(book) as archive:assert archive.testzip() is None
wb=load_workbook(book,read_only=True,data_only=True)
runs=list(wb['运行验收'].values)
cases=12+len(list(out.glob('paired-r18-n*-t1/result.json')))
assert len(runs)==1+cases and all(r[7]<=0.01 for r in runs[1:])
assert len({tuple(row[:3]) for row in runs[1:]})==cases
total={r[-1]:r for r in list(wb['全网总表'].values)[1:]}
preview=folder/'8线程速览.csv'
if preview.exists():
  by_label={r[1]:r for r in total.values()}
  with preview.open(encoding='utf-8-sig') as f:
    for r in list(csv.reader(f))[1:]:
      audited=by_label[r[1]]
      for i in (3,4,5,6,7,8):
        if r[i]=='':assert audited[i] is None
        else:assert abs(float(r[i])-audited[i])<=max(1e-9,abs(audited[i])*1e-14)
for col,model,degree,sites,packs in [(3,18,32768,17,184),(4,18,65536,17,92),(6,50,32768,49,766),(7,50,65536,49,383)]:
  assert total['sites'][col]==sites and total['bootstrap'][col]==packs
  r=json.loads((out/f'timing-r{model}-n{degree}-t8/result.json').read_text())
  assert abs(r['infer_s']-total['infer_s'][col])<1e-6
  kind='paired' if model==18 and cases==14 else 'timing'
  single=json.loads((out/f'{kind}-r{model}-n{degree}-t1/result.json').read_text())
  assert abs(single['infer_s']-total['one_s'][col])<1e-6
  assert abs(total['butterfly'][col]-(total['ntt'][col]+total['intt'][col])*(degree//2)*(degree.bit_length()-1))<1
for name in ('逐层明细','自举分段','逐站自举','打包布局','有效模数层级','初始化及输入','差距归因','每密文自举','自举与其余算子'):
 assert wb[name].max_row>20
 details=list(csv.reader((folder/(name+'.csv')).open(encoding='utf-8-sig')))
 assert wb[name].max_row==len(details)
wb.close()
print(f'Verified {cases} full-network runs, 4 independent coefficient/kernel profiles, workbook and CSV row counts.')
