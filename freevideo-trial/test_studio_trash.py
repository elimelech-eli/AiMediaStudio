import json, os, tempfile, time, unittest
from pathlib import Path
from studio_admin import delete_job
from studio_trash import get_settings, list_items, purge_all, purge_expired, purge_item, restore_item, trash_path, update_settings

class TrashTests(unittest.TestCase):
 def make_file(self,root,name='clip.mp4',data=b'keeper bytes'):
  folder=root/'jobs'/'job1';folder.mkdir(parents=True);(folder/name).write_bytes(data);(folder/'job.json').write_text(json.dumps({'status':'completed'}));return folder
 def test_delete_job_moves_to_trash_and_restores(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);data=root/'data';folder=self.make_file(root)
   result=delete_job(root/'jobs','job1',trash_root=data)
   self.assertTrue(result['trashed']);self.assertFalse(folder.exists())
   rows=list_items(data);self.assertEqual(len(rows),1)
   self.assertEqual(rows[0]['id'],result['trash_id']);self.assertEqual(rows[0]['original_path'],str(folder.resolve()));self.assertGreater(rows[0]['size'],0)
   restored=restore_item(data,result['trash_id']);self.assertTrue(restored['ok']);self.assertEqual((folder/'clip.mp4').read_bytes(),b'keeper bytes');self.assertEqual(list_items(data),[])
 def test_restore_collision_suffixes_never_overwrites(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);data=root/'data';folder=self.make_file(root)
   entry=trash_path(data,folder,kind='job')
   self.make_file(root,data=b'new occupant')
   restored=restore_item(data,entry['id'])
   self.assertTrue(restored['restored_to'].endswith('job1 (restored)'))
   self.assertEqual((folder/'clip.mp4').read_bytes(),b'new occupant')
   self.assertEqual((Path(restored['restored_to'])/'clip.mp4').read_bytes(),b'keeper bytes')
 def test_purge_item_and_empty_trash(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);data=root/'data';first=trash_path(data,self.make_file(root))
   second_folder=root/'jobs'/'job2';second_folder.mkdir(parents=True);(second_folder/'clip.mp4').write_bytes(b'x')
   second=trash_path(data,second_folder)
   self.assertTrue(purge_item(data,first['id'])['purged']);self.assertEqual([row['id'] for row in list_items(data)],[second['id']])
   self.assertEqual(purge_all(data)['purged'],1);self.assertEqual(list_items(data),[])
   self.assertFalse((data/'trash'/'items'/second['id']).exists())
 def test_retention_auto_purge_and_never(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);data=root/'data';entry=trash_path(data,self.make_file(root))
   index=data/'trash'/'index.json';rows=json.loads(index.read_text());rows[0]['deleted_at']=time.time()-40*86400;index.write_text(json.dumps(rows))
   self.assertEqual(get_settings(data)['retention_days'],30)
   self.assertEqual(purge_expired(data),1);self.assertEqual(list_items(data),[])
   entry=trash_path(data,self.make_file(root));rows=json.loads(index.read_text());rows[0]['deleted_at']=time.time()-40*86400;index.write_text(json.dumps(rows))
   update_settings(data,{'retention_days':0});self.assertEqual(purge_expired(data),0);self.assertEqual(len(list_items(data)),1)
   with self.assertRaises(ValueError):update_settings(data,{'retention_days':-1})
   with self.assertRaises(ValueError):update_settings(data,{'retention_days':'30'})
 def test_invalid_ids_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   data=Path(tmp)/'data'
   for bad in ('../keep','',None,'not-an-id'):
    with self.assertRaises(ValueError):restore_item(data,bad)
    with self.assertRaises(ValueError):purge_item(data,bad)

if __name__=='__main__':unittest.main()
