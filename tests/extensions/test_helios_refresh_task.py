import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from janus_model.extensions.helios_calibration import canonical
from tools.extensions import helios_refresh_task as refresh

class RefreshTests(unittest.TestCase):
 def test_hash_binding_and_immutable_bundle(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);old=root/'old.json'
   corpus={'schema':'janus.helios.calibration_task.v1','anchor_is_training_source':False,'training_text':'train','adaptive_text':'adaptive','training_sha256':refresh.sha(b'train'),'adaptive_sha256':refresh.sha(b'adaptive'),'registry_source_commit':'a'*40}
   old.write_bytes(canonical(corpus)+b'\n');oldsha=refresh.sha(old.read_bytes())
   anchor=root/'anchor';anchor.write_text('safe',encoding='utf8')
   checkpoint=root/'model';checkpoint.write_bytes(b'checkpoint')
   generated={'checkpoint_sha256':refresh.sha(b'checkpoint'),'exporter_sha256':'b'*64,'model_source_sha256':'c'*64,'native_source_commit':'d'*40,'registry_source_commit':'a'*40,'worker_sha256':'e'*64}
   with patch.object(refresh,'export_task',return_value=generated):
    out=root/'bundle'
    result=refresh.prepare(old,oldsha,checkpoint,anchor,'d'*40,'e'*64,out)
    self.assertEqual(refresh.sha((out/result['task_path']).read_bytes()),result['task_sha256'])
    self.assertEqual(json.loads((out/'LATEST.json').read_text()),result)
    self.assertEqual(refresh.prepare(old,oldsha,checkpoint,anchor,'d'*40,'e'*64,out),result)
    with self.assertRaisesRegex(ValueError,'PREVIOUS_TASK_HASH_REJECTED'):
     refresh.prepare(old,'f'*64,checkpoint,anchor,'d'*40,'e'*64,root/'other')
    corpus['training_text']='altered';old.write_bytes(canonical(corpus)+b'\n')
    with self.assertRaisesRegex(ValueError,'PREVIOUS_CORPUS_HASH_REJECTED'):
     refresh.prepare(old,refresh.sha(old.read_bytes()),checkpoint,anchor,'d'*40,'e'*64,root/'other')
if __name__=='__main__':unittest.main()


