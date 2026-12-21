const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
// The GitHub App cannot edit .github/workflows, so the PowerShell
// installer library-separation suite rides the existing Node CI job
// (same shim pattern as studio-installer.test.cjs). The installer
// is Windows-only, so off Windows this skips; CI is windows-latest,
// where a missing PowerShell is a failure, not a silent pass.
test('powershell installer library-separation suite passes',()=>{
 if(process.platform!=='win32')return;
 for(const exe of ['pwsh','powershell']){
  const probe=spawnSync(exe,['-NoProfile','-Command','$PSVersionTable.PSVersion.ToString()'],{encoding:'utf8'});
  if(probe.error)continue;
  const path=require('node:path');
  const run=spawnSync(exe,['-NoProfile','-ExecutionPolicy','Bypass','-File',
   path.join(__dirname,'Test-InstallerLibrarySeparation.ps1')],{encoding:'utf8',timeout:120000});
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(process.env.CI)assert.fail('No PowerShell found in CI');
});
