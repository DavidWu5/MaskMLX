import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
import numpy as np
from PIL import Image
from apple_sam3 import AppleSAM3Runner


class AppleRunnerTests(unittest.TestCase):
    def test_native_bridge_reuses_process_and_preserves_probabilities(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            model=root/'model';model.mkdir();(model/'metadata.json').write_text('{}')
            script=root/'fake.py'
            script.write_text("""import json,sys,struct
print('native log line',flush=True)
print(json.dumps({'status':'ready'}),flush=True)
for line in sys.stdin:
    r=json.loads(line)
    if r['prompt']=='slow':
        import time
        time.sleep(30)
    if r['prompt']=='none':
        open(r['output'],'wb').close()
        print(json.dumps({'status':'ok','shape':[0,2,2],'scores':[],'seconds':.1}),flush=True)
    elif r['prompt']=='invalid':
        open(r['output'],'wb').write(b'bad')
        print(json.dumps({'status':'ok','shape':[1,2,2],'scores':[.8],'seconds':.1}),flush=True)
    else:
        open(r['output'],'wb').write(struct.pack('<4f',-2,2,-2,2))
        print(json.dumps({'status':'ok','shape':[1,2,2],'scores':[.8],'seconds':.1}),flush=True)
""")
            exe=root/'fake.sh'
            import shlex
            exe.write_text('#!/bin/sh\nexec '+shlex.quote(sys.executable)+' '+shlex.quote(str(script))+' "$@"\n')
            exe.chmod(0o700)
            runner=AppleSAM3Runner(root,executable=exe,model=model,log_dir=root)
            try:
                image=Image.new('RGB',(12,8))
                result=runner.infer(image,'object')
                self.assertEqual(len(result),1)
                a,s=result[0]
                self.assertEqual(a.shape,(8,12))
                self.assertTrue(np.all(a[:,0]<.5))
                self.assertTrue(np.all(a[:,-1]>.5))
                self.assertAlmostEqual(s,.8)
                pid=runner.proc.pid
                self.assertEqual(runner.infer(image,'none'),[])
                self.assertEqual(runner.proc.pid,pid)
                with self.assertRaises(ValueError): runner.infer(image,'invalid')
                self.assertIsNone(runner.proc)
                self.assertEqual(len(runner.infer(image,'object')),1)
                deadline=time.monotonic()+.1
                def check_active():
                    if time.monotonic()>deadline: raise InterruptedError('cancelled')
                with self.assertRaises(InterruptedError): runner.infer(image,'slow',check_active)
                self.assertIsNone(runner.proc)
                self.assertEqual(len(runner.infer(image,'object')),1)
            finally:
                runner.close()
            self.assertIsNone(runner.proc)

    def test_missing_model_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                AppleSAM3Runner(folder,executable='/usr/bin/true')


if __name__=='__main__':unittest.main()
