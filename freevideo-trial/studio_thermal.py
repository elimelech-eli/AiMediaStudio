"""GPU thermal governor: keep generation alive on a heat-limited card.

Polls nvidia-smi for core temperature (no admin rights, no clock or
power-limit changes) and applies pause/resume hysteresis. The queue uses
this to hold dispatch while hot and to checkpoint-pause a running job,
then auto-resume it once the GPU cools. If the sensor is unavailable the
governor reports that and never blocks work.
"""
import json,os,shutil,subprocess,threading,time
from pathlib import Path

# Conservative for a crash-prone RTX 3060 Ti: NVIDIA's default thermal
# slowdown for this class of card sits in the low-to-mid 80s C, so pause
# before sustained running reaches it and resume with real headroom.
DEFAULTS={'enabled':True,'warn_c':78,'pause_c':83,'resume_c':74}
QUERY='temperature.gpu,power.draw,clocks.sm,clocks_throttle_reasons.active'

def validate(value,current=None):
 settings=dict(DEFAULTS);settings.update(current or {})
 if not isinstance(value,dict):raise ValueError('Thermal settings must be an object')
 for key in ('warn_c','pause_c','resume_c'):
  if key in value:
   raw=value[key]
   if isinstance(raw,bool) or not isinstance(raw,(int,float)):raise ValueError(f'{key} must be a number')
   settings[key]=round(float(raw))
 if 'enabled' in value:
  if not isinstance(value['enabled'],bool):raise ValueError('enabled must be true or false')
  settings['enabled']=value['enabled']
 for key in ('warn_c','pause_c','resume_c'):
  if not 40<=settings[key]<=95:raise ValueError(f'{key} must be between 40 and 95 C')
 if not settings['resume_c']<settings['pause_c']:raise ValueError('Resume temperature must be below pause temperature')
 if settings['pause_c']-settings['resume_c']<3:raise ValueError('Keep at least 3 C between resume and pause to avoid flapping')
 if settings['warn_c']>settings['pause_c']:settings['warn_c']=settings['pause_c']
 return settings

def find_nvidia_smi(env=None,which=None,exists=None):
 env=os.environ if env is None else env;which=which or shutil.which;exists=exists or os.path.isfile
 candidates=[env.get('NVSMI'),which('nvidia-smi'),'C:\\Windows\\System32\\nvidia-smi.exe',
  'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe']
 for candidate in candidates:
  if candidate and (candidate==which('nvidia-smi') or exists(candidate)):return candidate
 return None

def parse_smi(text):
 """First GPU line of --format=csv,noheader,nounits; N/A fields -> None."""
 line=(text or '').strip().splitlines()
 if not line:return None
 parts=[part.strip() for part in line[0].split(',')]
 if len(parts)<1:return None
 def number(index):
  try:return float(parts[index])
  except (IndexError,ValueError):return None
 temp=number(0)
 if temp is None:return None
 throttle=None
 if len(parts)>3 and parts[3] not in ('','N/A','[N/A]'):
  try:throttle=int(parts[3],16)
  except ValueError:throttle=None
 return dict(temp_c=temp,power_w=number(1),clock_mhz=number(2),throttle_reasons=throttle)

class Sensor:
 """Cached nvidia-smi reader; failure means unavailable, never an error."""
 def __init__(self,runner=None,interval=3.0,clock=time.monotonic,log=None):
  self.runner=runner;self.interval=interval;self.clock=clock;self.log=log
  self.cached=None;self.checked_at=None;self.available=False;self._warned=False
  self.lock=threading.Lock()
 def _run(self):
  exe=find_nvidia_smi()
  if not exe:return None
  result=subprocess.run([exe,'--query-gpu='+QUERY,'--format=csv,noheader,nounits'],
   capture_output=True,text=True,timeout=5,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  if result.returncode:return None
  return parse_smi(result.stdout)
 def read(self,force=False):
  with self.lock:
   now=self.clock()
   if not force and self.checked_at is not None and now-self.checked_at<self.interval:
    return self.cached
   self.checked_at=now
   try:self.cached=(self.runner() if self.runner else self._run())
   except Exception:self.cached=None
   self.available=self.cached is not None
   if not self.available and not self._warned:
    self._warned=True
    if self.log:self.log('warning','thermal','GPU temperature sensor unavailable (nvidia-smi); thermal protection is off for this session')
   if self.available:self._warned=False
   return self.cached

class Governor:
 def __init__(self,settings_path=None,sensor=None,log=None):
  self.path=Path(settings_path) if settings_path else None
  self.sensor=sensor or Sensor(log=log);self.log=log
  self.settings=dict(DEFAULTS)
  if self.path and self.path.is_file():
   try:self.settings=validate(json.loads(self.path.read_text(encoding='utf-8')))
   except (OSError,ValueError):pass
  self.cooling=False;self.cooling_since=None;self.reading=None;self.lock=threading.RLock()
 def update_settings(self,value):
  with self.lock:
   self.settings=validate(value,self.settings)
   if not self.settings['enabled']:self.cooling=False;self.cooling_since=None
   if self.path:
    self.path.parent.mkdir(parents=True,exist_ok=True)
    temporary=self.path.with_suffix('.tmp');temporary.write_text(json.dumps(self.settings),encoding='utf-8')
    os.replace(temporary,self.path)
   return self.state()
 def refresh(self):
  """Poll (cached) and advance hysteresis. Returns state dict."""
  with self.lock:
   self.reading=self.sensor.read()
   temp=self.reading['temp_c'] if self.reading else None
   if not self.settings['enabled'] or temp is None:
    if temp is None and self.cooling:
     # Sensor died mid-cooldown: do not strand jobs forever.
     self.cooling=False;self.cooling_since=None
   elif not self.cooling and temp>=self.settings['pause_c']:
    self.cooling=True;self.cooling_since=time.time()
   elif self.cooling and temp<=self.settings['resume_c']:
    if self.log and self.cooling_since:
     self.log('info','thermal',f"GPU cooled to {temp:.0f} C; resuming after {round(time.time()-self.cooling_since)}s cooldown")
    self.cooling=False;self.cooling_since=None
   return self.state()
 def state(self):
  with self.lock:
   reading=self.reading or {}
   temp=reading.get('temp_c')
   return dict(enabled=self.settings['enabled'],warn_c=self.settings['warn_c'],
    pause_c=self.settings['pause_c'],resume_c=self.settings['resume_c'],
    sensor_available=bool(self.sensor.available),temp_c=temp,
    power_w=reading.get('power_w'),clock_mhz=reading.get('clock_mhz'),
    throttle_reasons=reading.get('throttle_reasons'),
    warning=bool(temp is not None and self.settings['enabled'] and temp>=self.settings['warn_c']),
    cooling=bool(self.cooling and self.settings['enabled']),
    cooling_since=self.cooling_since if self.cooling else None)
 def wait_until_cool(self,cancel=None,on_update=None,sleep=time.sleep):
  """Interruptible cooldown wait for direct callers. True if cool, False if cancelled."""
  while True:
   state=self.refresh()
   if on_update:on_update(state)
   if not state['cooling']:return True
   if cancel is not None and cancel.is_set():return False
   sleep(1)
