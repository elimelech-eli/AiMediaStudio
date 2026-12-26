const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const fs=require('node:fs'),os=require('node:os'),path=require('node:path');
// PR #95: the shared Studio teardown drain suite rides the
// existing Node CI job (the GitHub App cannot edit workflows).
// The suite drives the real finish_image, whose completion path
// probes the fixture image through the production media path --
// the same Pillow exposure as the image-stderr suite (PR #75),
// so it uses the same cure: probe for a PIL-capable interpreter,
// else provision a throwaway venv with the pinned Pillow.
// Locally, skip if no Python is present at all; in CI a missing
// or unprovisionable Python is a failure, not a silent pass.
const PILLOW='pillow==12.3.0';
function runSuite(exe){
 return spawnSync(exe,['-m','unittest','test_studio_teardown_drain','-v'],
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
test('python studio teardown drain suite passes',()=>{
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
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'studio-teardown-drain-'));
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
