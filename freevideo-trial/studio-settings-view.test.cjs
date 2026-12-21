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

const {runModelDownloadFlow,downloadTransitionEvents}=require('./studio-settings-view.js');
const plan={name:'Omni LoRA',bytes:1024,license:'MIT'};
test('download flow: approval dispatches and reports start',async()=>{
 const calls=[],reports=[];
 const result=await runModelDownloadFlow(plan,{confirmDownload:async p=>{calls.push(['confirm',p.name]);return true;},startDownload:async()=>{calls.push(['start']);},report:(m,d)=>reports.push(m)});
 assert.equal(result.started,true);assert.deepEqual(calls.map(c=>c[0]),['confirm','start']);
 assert.match(reports.join('\n'),/download started: Omni LoRA/i);
});
test('download flow: decline never dispatches and is reported',async()=>{
 let started=false;const reports=[];
 const result=await runModelDownloadFlow(plan,{confirmDownload:async()=>false,startDownload:async()=>{started=true;},report:m=>reports.push(m)});
 assert.equal(result.started,false);assert.equal(result.reason,'declined');assert.equal(started,false);
 assert.match(reports.join('\n'),/declined/);
});
test('download flow: confirm failure is reported, never silent, no dispatch',async()=>{
 let started=false;const reports=[];
 const result=await runModelDownloadFlow(plan,{confirmDownload:async()=>{throw Error('dialog suppressed');},startDownload:async()=>{started=true;},report:(m,d)=>reports.push(m+' '+d)});
 assert.equal(result.started,false);assert.equal(result.reason,'confirm-failed');assert.equal(started,false);
 assert.match(reports.join('\n'),/confirmation failed/);assert.match(reports.join('\n'),/dialog suppressed/);
});
test('download flow: request failure is reported with the error',async()=>{
 const reports=[];
 const result=await runModelDownloadFlow(plan,{confirmDownload:async()=>true,startDownload:async()=>{throw Error('HTTP 500');},report:(m,d)=>reports.push(m+' '+d)});
 assert.equal(result.started,false);assert.equal(result.reason,'request-failed');
 assert.match(reports.join('\n'),/failed to start/);assert.match(reports.join('\n'),/HTTP 500/);
});
test('download flow: a throwing reporter cannot break dispatch',async()=>{
 const result=await runModelDownloadFlow(plan,{confirmDownload:async()=>true,startDownload:async()=>{},report:()=>{throw Error('log down');}});
 assert.equal(result.started,true);
});
test('download transitions: terminal states reported once per attempt',()=>{
 const dl={id:'voice-base-06',started:111,state:'downloading',done:1,total:2};
 assert.deepEqual(downloadTransitionEvents(dl),[]);
 assert.deepEqual(downloadTransitionEvents({...dl,state:'downloading'}),[]);
 const failed=downloadTransitionEvents({...dl,state:'failed',error:'boom'});
 assert.equal(failed.length,1);assert.match(failed[0].message,/failed/);assert.match(failed[0].details,/boom/);
 assert.deepEqual(downloadTransitionEvents({...dl,state:'failed',error:'boom'}),[]);
 const retry=downloadTransitionEvents({id:'voice-base-06',started:222,state:'complete'});
 assert.equal(retry.length,1);assert.match(retry[0].message,/complete/);
 assert.deepEqual(downloadTransitionEvents(null),[]);assert.deepEqual(downloadTransitionEvents({}),[]);
});
test('download handlers no longer gate dispatch on native confirm()',()=>{
 const fs=require('node:fs');
 const settings=fs.readFileSync(require('node:path').join(__dirname,'studio-settings-view.js'),'utf8');
 const projects=fs.readFileSync(require('node:path').join(__dirname,'studio-projects.js'),'utf8');
 assert.ok(!settings.includes("confirm('Download"),'settings view download paths must not use native confirm');
 assert.ok(!projects.includes("confirm('Download"),'projects catalog download must not use native confirm');
 assert.match(settings,/runModelDownloadFlow/);assert.match(projects,/runModelDownloadFlow/);
});
