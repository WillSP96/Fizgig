import unittest, tempfile, copy
from pathlib import Path
from gate4er1 import keys, validate_prior, stable, compare, PRIMARY

class RecoveryTests(unittest.TestCase):
    def fixture(self):
        j={'size':512,'seeds':[42,123],'prompts':dict.fromkeys(('train','heldout','class_control','unrelated'),'p'),'adapters':dict.fromkeys((*PRIMARY,'baseline_early'),'adapter'),'comfy_root':'comfy','vae':'vae'}
        _,names=keys(j)
        r={'schema':1,'status':'PARTIAL_RESOURCE_LIMIT','inference':{'sample':{'run':{'status':'PASS'},'result':{'status':'PASS','cases':dict.fromkeys(names,{})}},'decode':{'run':{'status':'OOM'}}},'trials':[{'name':n,'status':'PASS'} for n in PRIMARY],'decoder_regression':[{'result':{'stable':True}}]*2,'decoder_cross_process':{'pixel_mae':0,'pixel_max':0},'prompts':j['prompts'],'seeds':j['seeds'],'comfy_root':'comfy','models':{'vae':{'path':'vae'}}}
        return r,j
    def test_full_plan(self):
        r,j=self.fixture();v,n=validate_prior(r,j);self.assertEqual(len(v),5);self.assertEqual(len(n),41)
    def test_failed_sampling(self):
        r,j=self.fixture();r['inference']['sample']['result']['status']='FAIL';self.assertRaises(RuntimeError,validate_prior,r,j)
    def test_failed_training(self):
        r,j=self.fixture();r['trials'][0]['status']='FAIL';self.assertRaises(RuntimeError,validate_prior,r,j)
    def test_missing_case(self):
        r,j=self.fixture();r['inference']['sample']['result']['cases'].pop('base__train__42');self.assertRaises(RuntimeError,validate_prior,r,j)
    def test_job_mismatch(self):
        r,j=self.fixture();j['vae']='other';self.assertRaises(RuntimeError,validate_prior,r,j)
    def test_bad_name(self):
        r,j=self.fixture();j['adapters']['../bad']='x';self.assertRaises(RuntimeError,keys,j)
    def test_threshold(self):
        self.assertTrue(stable({'pixel_mae':.25,'pixel_max':3}));self.assertFalse(stable({'pixel_mae':.1,'pixel_max':4}));self.assertFalse(stable({'pixel_mae':.26,'pixel_max':2}))
    def test_pixels(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a.png';b=Path(d)/'b.png';Image.new('RGB',(512,512),(0,0,0)).save(a);Image.new('RGB',(512,512),(1,2,3)).save(b)
            self.assertEqual(compare(a,b),{'pixel_mae':2.,'pixel_max':3})
            self.assertEqual(compare(a,a),{'pixel_mae':0.,'pixel_max':0})
if __name__=='__main__':unittest.main()
