import tempfile,threading,unittest
from pathlib import Path
from studio_thermal import Governor,Sensor,find_nvidia_smi,parse_smi,validate

class FakeSensor:
 def __init__(self,temps):self.temps=list(temps);self.available=True;self.reading=None
 def read(self,force=False):
  if self.temps:
   temp=self.temps.pop(0)
   self.available=temp is not None
   self.reading=dict(temp_c=temp) if temp is not None else None
  return self.reading

class ThermalTests(unittest.TestCase):
 def governor(self,temps,settings=None):
  gov=Governor(sensor=FakeSensor(temps))
  if settings:gov.settings=validate(settings)
  return gov
 def test_hysteresis_pause_and_resume(self):
  gov=self.governor([70,82,83,80,75,74,80,83])
  states=[gov.refresh()['cooling'] for _ in range(8)]
  self.assertEqual(states,[False,False,True,True,True,False,False,True])
 def test_disabled_never_cools(self):
  gov=self.governor([95],{'enabled':False})
  self.assertFalse(gov.refresh()['cooling'])
 def test_sensor_loss_releases_cooldown_and_never_blocks(self):
  gov=self.governor([90,None,None])
  self.assertTrue(gov.refresh()['cooling'])
  state=gov.refresh();self.assertFalse(state['cooling']);self.assertFalse(state['sensor_available'])
  self.assertFalse(gov.refresh()['cooling'])
 def test_warning_threshold(self):
  gov=self.governor([77,78])
  self.assertFalse(gov.refresh()['warning']);self.assertTrue(gov.refresh()['warning'])
 def test_settings_validation(self):
  self.assertEqual(validate({})['pause_c'],83)
  with self.assertRaisesRegex(ValueError,'below pause'):validate({'pause_c':80,'resume_c':80})
  with self.assertRaisesRegex(ValueError,'at least 3'):validate({'pause_c':80,'resume_c':78})
  with self.assertRaisesRegex(ValueError,'between 40 and 95'):validate({'pause_c':120})
  with self.assertRaisesRegex(ValueError,'must be a number'):validate({'pause_c':'hot'})
  with self.assertRaisesRegex(ValueError,'true or false'):validate({'enabled':'yes'})
  self.assertEqual(validate({'warn_c':90,'pause_c':85})['warn_c'],85)
 def test_settings_persist(self):
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'thermal.json'
   Governor(path,sensor=FakeSensor([])).update_settings({'pause_c':80,'resume_c':72,'enabled':False})
   restored=Governor(path,sensor=FakeSensor([]))
   self.assertEqual(restored.settings,{'enabled':False,'warn_c':78,'pause_c':80,'resume_c':72})
 def test_parse_smi(self):
  reading=parse_smi('86, 198.42, 1710, 0x0000000000000004\n')
  self.assertEqual(reading['temp_c'],86);self.assertAlmostEqual(reading['power_w'],198.42)
  self.assertEqual(reading['clock_mhz'],1710);self.assertEqual(reading['throttle_reasons'],4)
  self.assertEqual(parse_smi('70, N/A, N/A, N/A')['temp_c'],70)
  self.assertIsNone(parse_smi(''));self.assertIsNone(parse_smi('N/A, 1, 2, 0x0'))
 def test_sensor_failure_and_cache(self):
  calls=[];logs=[]
  def broken():calls.append(1);raise OSError('nope')
  sensor=Sensor(runner=broken,interval=60,log=lambda *a:logs.append(a))
  self.assertIsNone(sensor.read());self.assertIsNone(sensor.read())
  self.assertEqual(len(calls),1);self.assertEqual(len(logs),1);self.assertFalse(sensor.available)
 def test_find_nvidia_smi(self):
  self.assertEqual(find_nvidia_smi({'NVSMI':'D:\\tools\\nvidia-smi.exe'},which=lambda _:None,exists=lambda p:p.startswith('D:')),'D:\\tools\\nvidia-smi.exe')
  self.assertEqual(find_nvidia_smi({},which=lambda _:'C:\\bin\\nvidia-smi.exe',exists=lambda _:False),'C:\\bin\\nvidia-smi.exe')
  self.assertEqual(find_nvidia_smi({},which=lambda _:None,exists=lambda p:'System32' in p),'C:\\Windows\\System32\\nvidia-smi.exe')
  self.assertIsNone(find_nvidia_smi({},which=lambda _:None,exists=lambda _:False))
 def test_wait_until_cool_cancel_is_prompt(self):
  gov=self.governor([90,90,90]);cancel=threading.Event();updates=[]
  def sleep(_):cancel.set()
  self.assertFalse(gov.wait_until_cool(cancel=cancel,on_update=updates.append,sleep=sleep))
  self.assertTrue(updates[0]['cooling'])
 def test_wait_until_cool_resumes(self):
  gov=self.governor([90,80,74])
  self.assertTrue(gov.wait_until_cool(sleep=lambda _:None))

class QueueThermalTests(unittest.TestCase):
 def setUp(self):
  import threading
  from types import SimpleNamespace
  from workspace_store import WorkspaceStore,atomic
  from studio_queue import JobQueue
  self.atomic=atomic
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
  self.store=WorkspaceStore(Path(self.temp.name));self.w=self.store.create('Thermal test')['id']
  self.launched=[]
  hub=SimpleNamespace(store=self.store,gate=threading.RLock(),reserved=False,instances={},busy=lambda **kw:False)
  def start(engine,value):
   self.launched.append((engine,value))
   row=next(j for j in self.queue.doc['jobs'] if j['id']==value['_queued_id'])
   atomic(self.queue.file(row),dict(id=row['id'],status='running',checkpoint_capable=True,settings=value))
  st=SimpleNamespace(chat=SimpleNamespace(stop=lambda:None),start=lambda v:start('video',v),
   start_image=lambda v:start('image',v),voice=SimpleNamespace(start=lambda v:start('voice',v),cancel=lambda:None),
   cancel=lambda:None,cancel_image=lambda:None,image_service=None)
  hub.studio=lambda w:st;self.queue=JobQueue(hub);self.queue.available_gpu=lambda row:True
 def submit(self):
  return self.queue.enqueue(self.w,'video',dict(owner='user',prompt='clip'))
 def set_temp(self,temp):
  self.queue.thermal.sensor=FakeSensor([temp]*50)
 def test_dispatch_held_while_hot_then_starts(self):
  job=self.submit();self.set_temp(90);self.queue.tick()
  self.assertFalse(self.launched);self.assertIn('Cooling GPU 90',self.queue.doc['jobs'][0]['message'])
  self.set_temp(70);self.queue.tick()
  self.assertEqual(len(self.launched),1);self.assertEqual(self.queue.doc['jobs'][0]['status'],'running')
 def test_running_job_pauses_and_auto_resumes_in_place(self):
  first=self.submit();second=self.submit();self.set_temp(70);self.queue.tick()
  self.assertEqual(len(self.launched),1)
  self.set_temp(90);self.queue.tick()
  row=self.queue.doc['jobs'][0]
  self.assertEqual(row['status'],'pausing');self.assertEqual(self.queue.thermal_job,first['id'])
  self.atomic(self.queue.file(row),dict(id=row['id'],status='paused',checkpoint_capable=True,settings=row['settings'],elapsed=30))
  checkpoint=self.queue.file(row).parent/'checkpoint';checkpoint.mkdir(exist_ok=True)
  self.atomic(checkpoint/'receipt.json',{'version':1})
  self.queue.tick();self.assertEqual(row['status'],'paused')
  self.assertIn('Cooling GPU',row['phase'])
  self.set_temp(70);self.queue.tick()
  self.assertEqual(row['status'],'running');self.assertEqual(self.queue.doc['jobs'][0]['id'],first['id'])
  self.assertEqual(self.queue.pending()[0]['id'],second['id'])
  self.assertEqual(len(self.launched),2);self.assertTrue(self.launched[1][1]['_resume'])
 def test_cancel_during_cooldown(self):
  job=self.submit();self.set_temp(70);self.queue.tick();self.set_temp(90);self.queue.tick()
  row=self.queue.doc['jobs'][0]
  self.atomic(self.queue.file(row),dict(id=row['id'],status='paused',checkpoint_capable=True,settings=row['settings'],elapsed=5))
  self.queue.tick();self.assertEqual(row['status'],'paused')
  self.queue.action(dict(action='cancel',id=job['id']))
  self.assertEqual(row['status'],'cancelled');self.assertIsNone(self.queue.thermal_job)
  self.assertFalse(self.queue.doc.get('paused'))

if __name__=='__main__':unittest.main()
