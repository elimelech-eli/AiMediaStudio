const {test}=require('node:test'),assert=require('node:assert/strict');
// The settings view touches DOM/window at load; stub the minimum, then use the
// exported pure helpers (same pattern as studio-work-models.js exports).
global.window={addEventListener(){}};
global.document={getElementById:()=>null};
const {optionalModelRows,imageTeState}=require('./studio-settings-view.js');
const row={id:'image-te-heretic',name:'Heretic',license:'Apache 2.0',bytes:9350828392,sha256:'f'.repeat(64),status:'not-installed',installed:false,verified:false};
test('optional rows: download offered only when pinned and not installed',()=>{
 const [ready]=optionalModelRows({image_optional:[row]});
 assert.equal(ready.canDownload,true);assert.equal(ready.statusText,'Not installed');
 const [unpinned]=optionalModelRows({image_optional:[{...row,sha256:null}]});
 assert.equal(unpinned.canDownload,false);
 const [done]=optionalModelRows({image_optional:[{...row,status:'installed',installed:true,verified:true}]});
 assert.equal(done.canDownload,false);assert.match(done.statusText,/SHA256 verified/);
});
test('optional rows: active download shows progress and blocks re-download',()=>{
 const [active]=optionalModelRows({image_optional:[row],download:{id:'image-optional:image-te-heretic',state:'downloading',done:50,total:200}});
 assert.equal(active.active,true);assert.equal(active.progress,25);assert.equal(active.canDownload,false);
 const [partial]=optionalModelRows({image_optional:[{...row,status:'partial'}]});
 assert.match(partial.statusText,/resume/);assert.equal(partial.canDownload,true);
});
test('imageTeState defaults stock and surfaces env override',()=>{
 assert.deepEqual(imageTeState({}),{mode:'stock',persisted:'stock',envOverride:null});
 assert.deepEqual(imageTeState({image_te:{mode:'heretic',persisted:'stock',env_override:'heretic'}}),
  {mode:'heretic',persisted:'stock',envOverride:'heretic'});
});

const {downloadProgress,formatBytes,formatEta}=require('./studio-settings-view.js');
test('downloadProgress: percent, speed from samples, ETA',()=>{
 const data=done=>({download:{id:'image-optional:image-te-heretic',state:'downloading',done,total:1000}});
 const first=downloadProgress(data(100),row,1000);
 assert.equal(first.percent,10);assert.equal(first.speed,null);
 const second=downloadProgress(data(300),row,3000); // 200 B in 2s
 assert.equal(second.percent,30);assert.equal(second.speed,100);assert.equal(second.eta,7);
 assert.match(second.text,/30\.0%/);assert.match(second.text,/ETA 7s/);
});
test('downloadProgress: complete/failed/cancelled states, other rows untouched',()=>{
 const mk=(state,extra={})=>({download:{id:'image-optional:image-te-heretic',state,done:1000,total:1000,...extra}});
 assert.match(downloadProgress(mk('complete'),row).text,/complete/);
 assert.match(downloadProgress(mk('failed',{error:'hash mismatch'}),row).text,/hash mismatch/);
 assert.match(downloadProgress(mk('cancelled'),row).text,/resume/);
 assert.equal(downloadProgress(mk('downloading'),{...row,id:'other'}),null);
 const [failed]=optionalModelRows({image_optional:[row],download:{id:'image-optional:image-te-heretic',state:'failed',done:5,total:10,error:'boom'}});
 assert.match(failed.statusText,/boom/);assert.equal(failed.canDownload,true);
});
test('formatBytes/formatEta',()=>{
 assert.equal(formatBytes(1536),'1.50 KiB');assert.equal(formatEta(65),'1m 5s');assert.equal(formatEta(3700),'1h 1m');
});

const {thermalText,trashText}=require('./studio-settings-view.js');
test('trashText: empty, counts, retention wording',()=>{
 assert.match(trashText([],{retention_days:30}),/Trash is empty/);
 assert.match(trashText([],{retention_days:30}),/after 30 days/);
 assert.match(trashText([{size:2048}],{retention_days:0}),/1 item in trash/);
 assert.match(trashText([{size:2048}],{retention_days:0}),/auto-purge off/);
 assert.match(trashText([{size:1},{size:2}],{retention_days:7}),/2 items in trash/);
});
test('thermalText: cooling, hot, off, unavailable',()=>{
 assert.match(thermalText({sensor_available:true,temp_c:86,power_w:199,cooling:true,resume_c:74,enabled:true}),/cooling to 74/);
 assert.match(thermalText({sensor_available:true,temp_c:79,enabled:true,warning:true,pause_c:83,resume_c:74}),/hot/);
 assert.match(thermalText({sensor_available:true,temp_c:60,enabled:false}),/protection off/);
 assert.match(thermalText({sensor_available:false}),/unavailable/);
 assert.match(thermalText(null),/unavailable/);
});
