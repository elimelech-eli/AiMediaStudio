const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const fs=require('node:fs'),os=require('node:os'),path=require('node:path');
// The GitHub App cannot edit .github/workflows, so the Python suite
// for PR #84 (the video last hop: a Wan-named video job dispatches
// through the queue's resident WanAdapter -- tick's residency hand-
// off, Studio.start's Wan branch, the TI2V frame contract, the
// executed task/spec/frame testimony, and the legacy prepare()
// golden) rides the existing Node CI job. The suite imports
// studio/studio_queue, whose import chain (workspace_store ->
// studio_attachments) needs Pillow at import time (repo pin
// pillow==12.3.0) -- the exact trap PR #53 documented: a bare
// ambient Python cannot import it, which turned earlier PRs' first
// CI runs red while every local run (Pillow installed) stayed
// green. Same cure as the audit-activity shim: probe the ambient
// interpreters for one that can import PIL, and if none qualify,
// provision a throwaway venv with the pinned Pillow. Locally, skip
// if no Python is present at all; in CI a missing or
// unprovisionable Python is a failure, not a silent pass.
const PILLOW='pillow==12.3.0';
function runSuite(exe){
 return spawnSync(exe,['-m','unittest','test_studio_wan_video','-v'],
  {cwd:__dirname,encoding:'utf8',timeout:300000,
   env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
}
function runnable(exe){
 const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
 return !probe.error&&probe.status===0;
}
function importsPil(exe){
 const probe=spawnSync(exe,['-c','import PIL'],{encoding:'utf8'});
 return !probe.error&&probe.status===0;
}
test('python wan video suite passes',()=>{
 const candidates=['python','python3','py'].filter(runnable);
 for(const exe of candidates){
  if(!importsPil(exe))continue;
  const run=runSuite(exe);
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(!candidates.length){
  if(process.env.CI)assert.fail('No Python interpreter found in CI');
  return;
 }
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-wan-video-'));
 try{
  const venv=spawnSync(candidates[0],['-m','venv',dir],
   {encoding:'utf8',timeout:180000});
  assert.equal(venv.status,0,
   'venv creation failed: '+(venv.stdout||'')+(venv.stderr||''));
  const vpy=process.platform==='win32'
   ?path.join(dir,'Scripts','python.exe')
   :path.join(dir,'bin','python');
  let pip=spawnSync(vpy,['-m','pip','install','--quiet',PILLOW],
   {encoding:'utf8',timeout:300000});
  if(pip.status!==0)
   pip=spawnSync(vpy,['-m','pip','install','--quiet',PILLOW],
    {encoding:'utf8',timeout:300000});
  assert.equal(pip.status,0,
   'pip install '+PILLOW+' failed: '+(pip.stdout||'')+(pip.stderr||''));
  const run=runSuite(vpy);
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
 }finally{
  try{fs.rmSync(dir,{recursive:true,force:true});}catch{}
 }
});
