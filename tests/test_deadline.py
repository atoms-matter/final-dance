import unittest,sys,csv,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from nadir.deadline_runner import Supervisor,run_manifest,prediction
class DeadlineTests(unittest.TestCase):
 def test_invalid_predictions(self):
  for v in [None,{}, {'status':'matched','latitude':float('nan'),'longitude':2},{'status':'matched','latitude':91,'longitude':2}]: self.assertEqual(prediction(v,'a')['status'],'no_match')
 def test_hard_timeout_restart_order(self):
  s=Supervisor('fake_engine:make','.',budget=.15,startup_timeout=10)
  try:
   for op,status in [('good','matched'),('hang','no_match'),('good','matched'),('proposal_hang','matched'),('crash','no_match'),('nan','no_match'),('raise','no_match'),('good','matched')]:
    v,t=s.infer({'name':'repeat','op':op});self.assertEqual(v['status'],status,op);self.assertLess(t['inference_s'],1.5)
  finally:s.close()
 def test_startup_failure(self):
  s=Supervisor('fake_engine:broken','.',budget=.1,startup_timeout=10)
  try:v,t=s.infer({'name':'a'});self.assertEqual(t['reason'],'startup_failure');self.assertEqual(v['status'],'no_match')
  finally:s.close()
 def test_csv_row_per_query_duplicate_names(self):
  root=Path(tempfile.gettempdir())
  with tempfile.TemporaryDirectory(dir=root) as folder:
   p=Path(folder)/'out.csv';run_manifest([{'name':'a'},{'name':'a','op':'nan'},{'name':'b'}],'fake_engine:make','.',p,budget=.15)
   rows=list(csv.DictReader(p.open()));self.assertEqual([x['name'] for x in rows],['a','a','b']);self.assertEqual([x['status'] for x in rows],['matched','no_match','matched'])
 def test_resume_from_partial(self):
  import json
  root=Path(tempfile.gettempdir())
  with tempfile.TemporaryDirectory(dir=root) as folder:
   p=Path(folder)/'out.csv';qs=[{'name':'a'},{'name':'b'},{'name':'a','op':'nan'},{'name':'c'}]
   run_manifest(qs[:2],'fake_engine:make','.',p,budget=.15);self.assertTrue(p.exists())
   # an interrupted run of all four: two images done, a torn last log line
   p.rename(Path(str(p)+'.partial'));Path(str(p)+'.timing').write_text('')
   full=run_manifest(qs,'fake_engine:make','.',Path(folder)/'ref.csv',budget=.15)
   part=Path(folder)/'cut.csv.partial';part.write_text(Path(folder,'ref.csv').read_text().splitlines()[0]+'\n'+'\n'.join(Path(folder,'ref.csv').read_text().splitlines()[1:3])+'\n')
   Path(folder,'cut.csv.partial.log').write_text(''.join(json.dumps(l)+'\n' for l in full['rows'][:2])+'{"name": "a", "reas')
   rep=run_manifest(qs,'fake_engine:make','.',Path(folder)/'cut.csv',budget=.15)
   self.assertEqual(rep['resumed_images'],2);self.assertEqual(Path(folder,'cut.csv').read_text(),Path(folder,'ref.csv').read_text());self.assertEqual(len(rep['rows']),4)
   self.assertFalse(part.exists())
if __name__=='__main__':unittest.main()
