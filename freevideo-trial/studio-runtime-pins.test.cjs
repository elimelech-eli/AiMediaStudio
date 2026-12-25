const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
// Regression guard for the SDXL load defect (2026-12-24): the unified
// runtime was provisioned with transformers==5.15.0, whose declared
// tokenizers range (>=0.22.0,<=0.23.0) has NO stable satisfier -- the
// only 0.23.0 on PyPI is 0.23.0rc0 -- and tokenizers 0.23 renamed
// RobertaProcessing's `cls` parameter, so diffusers' SDXL pipeline
// died at load with "RobertaProcessing.__new__() got an unexpected
// keyword argument 'cls'" while the Qwen route (which carries its own
// kwargs shim in chroma_refine) kept working. The verified cure is a
// mutually consistent, stable-only pin set; this suite parses the
// provisioning sources themselves (no heavy stack needed) and fails
// if any of the three packages ever drifts back to a dev/rc/float
// pin in them. The unified env's diffusers is the one exception to
// the PyPI pin shape: it is vendored from pinned git source
// (freevideo_engine/dependencies.json, base commit + patched tree,
// hash-verified at install), so the guard asserts that source stays
// commit-pinned instead of floating.
const PINNED={transformers:'5.16.1',tokenizers:'0.23.2',diffusers:'0.40.0'};
const SOURCES={
 'FreeVideo/pyproject.toml':['transformers'],
 'FreeVideo/constraints/unified.txt':['transformers','tokenizers'],
 'FreeVideo/constraints/windows-unified.txt':['transformers','tokenizers'],
 'FreeVideo/constraints/engine.txt':['transformers','tokenizers'],
 'FreeVideo/constraints/macos-runtime.txt':['transformers','tokenizers'],
 'FreeVideo/constraints/encoder.txt':['transformers','tokenizers'],
 'FreeVideo/constraints/windows-portable.txt':
  ['transformers','tokenizers','diffusers'],
};
const SPEC=/(transformers|tokenizers|diffusers)==([^\s"',;\]]+)/g;
// Dependency-closure pins (PR #86): the vendored diffusers is
// installed WITHOUT its dependency closure, so any package its
// code calls behind an optional-import guard must be pinned by
// hand, in every file the closure pins live in -- the gguf
// precedent (PR #48: diffusers' GGUF reader, masked ImportError,
// live OSError) and now ftfy. The vendored Wan I2V pipeline calls
// ftfy.fix_text UNGUARDED in basic_clean (pipeline_wan_i2v.py:97)
// while its import is conditional (is_ftfy_available), so a
// unified env without ftfy died at generation time with
// "NameError: name 'ftfy' is not defined" (job 2d974020,
// 2026-12-25) -- after routing, residency and the record had all
// testified correctly. diffusers declares ftfy with NO version
// constraint (setup.py _deps: bare "ftfy"; the published metadata
// carries it only under the test/dev extras), so the pin takes
// ftfy's current stable release, 6.3.1 (PyPI, 2024-10-26).
const CLOSURE={gguf:'0.19.0',ftfy:'6.3.1'};
const CLOSURE_SOURCES=[
 'FreeVideo/pyproject.toml',
 'FreeVideo/constraints/unified.txt',
 'FreeVideo/constraints/windows-unified.txt',
 'FreeVideo/constraints/windows-portable.txt'];
const CLOSURE_SPEC=/(gguf|ftfy)==([^\s"',;\]]+)/g;
function specs(text){
 const found={};
 for(const match of text.matchAll(SPEC))
  (found[match[1]]??=[]).push(match[2]);
 return found;
}
test('generation-stack provisioning pins are exact and stable',()=>{
 for(const [relative,required] of Object.entries(SOURCES)){
  const file=path.join(__dirname,relative);
  assert.ok(fs.existsSync(file),'missing provisioning source: '+relative);
  const found=specs(fs.readFileSync(file,'utf8'));
  for(const [name,versions] of Object.entries(found))
   for(const version of versions){
    assert.equal(version,PINNED[name],
     relative+': '+name+'=='+version+' is not the verified pin '+
     name+'=='+PINNED[name]);
    assert.ok(!/(dev|rc|pre|\.a\d|\.b\d)/i.test(version),
     relative+': '+name+'=='+version+' is not a stable release');
   }
  for(const name of required)
   assert.ok(found[name]&&found[name].length,
    relative+': no '+name+' pin found; expected '+name+'=='+PINNED[name]);
 }
});
test('vendored-stack dependency closure pins are exact (gguf, ftfy)',()=>{
 for(const relative of CLOSURE_SOURCES){
  const file=path.join(__dirname,relative);
  assert.ok(fs.existsSync(file),'missing provisioning source: '+relative);
  const found={};
  for(const match of fs.readFileSync(file,'utf8').matchAll(CLOSURE_SPEC))
   (found[match[1]]??=[]).push(match[2]);
  for(const [name,version] of Object.entries(CLOSURE))
   assert.deepEqual(found[name],[version],
    relative+': expected exactly one closure pin '+name+'=='+version+
    ' (the vendored diffusers ships without its dependency closure;'+
    ' an unpinned closure package is a generation-time NameError,'+
    ' not an install error), found: '+JSON.stringify(found[name]));
 }
});
test('vendored diffusers source stays commit-pinned',()=>{
 const file=path.join(__dirname,
  'FreeVideo/freevideo_engine/dependencies.json');
 const dependencies=JSON.parse(fs.readFileSync(file,'utf8'));
 for(const [label,sha] of [
   ['diffusers.base',dependencies.diffusers.base],
   ['diffusers.patched_tree',dependencies.diffusers.patched_tree],
   ['vdn.commit',dependencies.vdn.commit]])
  assert.match(sha,/^[0-9a-f]{40}$/,
   label+' must stay a full commit sha (vendored, hash-verified), got: '+sha);
});
