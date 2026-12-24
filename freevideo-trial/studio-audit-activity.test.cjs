const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const fs=require('node:fs'),os=require('node:os'),path=require('node:path');
// The GitHub App cannot edit .github/workflows, so the Python suite
// for PR #53 (audit activity + gate-origin guard) rides the existing
// Node CI job (same shim as PRs #15/#17/#18/#19). Unlike the earlier
// suites, this one imports studio itself, whose only import-time
// third-party dependency is Pillow (repo pin pillow==12.3.0) -- a
// bare ambient Python cannot import it, which is what turned CI red.
// So the shim needs a *capable* Python: it probes the ambient
// interpreters for one that can import PIL, and if none qualify it
// provisions a throwaway venv with the pinned Pillow and runs the
// suite there. Locally, skip if no Python is present at all; in CI a
// missing or unprovisionable Python is a failure, not a silent pass.
const PILLOW='pillow==12.3.0';
function runSuite(exe){
 // 300s cap (raised from 180s, 2026-12-24): under the parallel
 // node --test CI load the suite's real-HTTP tests can take far
 // longer than their local runtime; the cap only guards true hangs.
 return spawnSync(exe,['-m','unittest','test_studio_audit_activity','-v'],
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
test('python audit activity + gate origin suite passes',()=>{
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
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-audit-activity-'));
 try{
  const venv=spawnSync(candidates[0],['-m','venv',dir],
   {encoding:'utf8',timeout:180000});
  assert.equal(venv.status,0,
   'venv creation failed: '+(venv.stdout||'')+(venv.stderr||''));
  const vpy=process.platform==='win32'
   ?path.join(dir,'Scripts','python.exe')
   :path.join(dir,'bin','python');
  // One retry (2026-12-24): a single transient network hiccup in
  // CI used to fail the whole suite at this provisioning step.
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
