import gc
import json
import os
from pathlib import Path
from test_optimizer_bags import make_bag
import subprocess
import sys
import time

import numpy as np
import pytest


ENTRY=Path(__file__).resolve().parents[1]/'optimizer_desktop.py'
sys.path.insert(0,str(ENTRY.parent))
import optimizer_desktop as app
from optimizer_trial_preview import PRACTICE_SHA


def files(tmp):
    y,x=np.indices((128,255)); free=np.zeros_like(x,dtype=bool)
    for cx in (64,190):
        d=np.hypot((x-cx)*.05,(y-64)*.05)
        free|=(d>1.3)&(d<2.6)
    p=tmp/'circuit.pgm'; m=tmp/'circuit.yaml'
    p.write_bytes(b'P5\n255 128\n255\n'+np.where(free,254,0).astype('uint8').tobytes())
    m.write_text('image: circuit.pgm\nresolution: 0.05\norigin: [-3.2, 1.7, 0.31]\nnegate: 0\nfree_thresh: 0.25\noccupied_thresh: 0.65\nmode: trinary\n')
    return {'Map image':p,'Map metadata':m}


class DummyValue:
    def __init__(self,value=''): self.value=value; self.traces=[]
    def get(self): return self.value
    def set(self,value):
        self.value=value
        for trace in self.traces: trace()
    def trace_add(self,mode,callback): self.traces.append(callback)


class DummyWidget:
    """Headless widget boundary only: no controller, file, model or action logic here."""
    def __init__(self,*args,**kw):
        self.parent=args[0] if args else None; self.kw=kw; self.disabled=False; self.value=kw.get('textvariable',DummyValue()); self.items=[]; self.selected=None; self.selection_item=()
    def pack(self,*a,**kw): self.packed=True
    def pack_forget(self): self.packed=False
    def __getattr__(self,key):
        if key in {'bind','protocol','geometry','minsize','title','heading','column','create_line','create_text','create_oval','enable_traversal','yview'}:
            return lambda *a,**kw: None
        if key in {'after','after_cancel'} and self.parent is not None:
            return getattr(self.parent,key)
        raise AttributeError(key)
    def get_children(self): return tuple(i for i,value in enumerate(self.items) if value is not None)
    def delete(self,key): self.items[int(key)]=None
    def insert(self,*a,**kw): self.items.append(kw.get('values'))
    def selection(self): return self.selection_item
    def selection_set(self,k): self.selection_item=(k,)
    def state(self,states): self.disabled='disabled' in states
    def instate(self,states): return self.disabled==('disabled' in states)
    def invoke(self):
        if not self.disabled: return self.kw['command']()
    def configure(self,**kw): self.kw.update(kw)
    def set(self,v): self.value.set(v)
    def current(self,i=None):
        values=self.kw.get('values',())
        if i is not None: self.value.set(values[i])
        else: return values.index(self.value.get()) if self.value.get() in values else -1
    def winfo_width(self): return 300
    def winfo_height(self): return 200
    def add(self, tab, **kw):
        self.items.append((tab, kw['text']))

    def select(self, tab=None):
        if tab is not None:
            self.selected = tab
        return str(self.selected)

    def tabs(self): return [str(tab) for tab,_ in self.items]
    def tab(self,key,opt): return next(label for tab,label in self.items if str(tab)==key)


class DummyCanvas(DummyWidget):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.drawn=[]
    def create_line(self,*args,**kwargs):
        self.drawn.extend(kwargs.get('tags',()))
    def find_withtag(self,tag):
        return tuple(v for v in self.drawn if v==tag)
    def delete(self,key):
        if key=='all': self.drawn.clear()


class DummyRoot(DummyWidget):
    def __init__(self): super().__init__(); self.alarms={}; self.i=0; self.dead=False
    def after(self,delay,fn):
        self.i+=1; self.alarms[self.i]=(time.monotonic()+delay/1000.,fn); return self.i
    def after_cancel(self,i): self.alarms.pop(i,None)
    def mainloop(self):
        while self.alarms and not self.dead:
            i=min(self.alarms,key=self.alarms.get); when,fn=self.alarms.pop(i)
            time.sleep(max(0.,when-time.monotonic())); fn()
    def destroy(self): self.dead=True


def widget_boundary(monkeypatch):
    import tkinter as tk
    from tkinter import ttk
    monkeypatch.setattr(app, 'style_native', lambda *_: None)
    monkeypatch.setattr(tk,'Tk',DummyRoot)
    monkeypatch.setattr(tk,'StringVar',DummyValue)
    monkeypatch.setattr(tk,'DoubleVar',DummyValue)
    monkeypatch.setattr(tk,'Canvas',DummyCanvas)
    for name in ('Frame','Label','LabelFrame','Button','Combobox','Treeview','Notebook','Scrollbar','Scale','Entry'):
        monkeypatch.setattr(ttk,name,DummyWidget)


def scenario(monkeypatch, steps):
    original=app.Window.__init__
    result=[]
    def intercept(self,*args,**kwargs):
        original(self,*args,**kwargs)
        gen=steps(self)
        condition=lambda:True
        deadline=time.monotonic()+15
        def drive():
            nonlocal condition
            if time.monotonic()>deadline:
                self.root.destroy()
                raise AssertionError(f'Native Studio controller timed out: {self.pending}; {self.message.get()}')
            try:
                if condition(): condition=next(gen)
            except StopIteration:
                result.append('ok')
                self.close()
                return
            except BaseException:
                self.root.destroy()
                raise
            self.root.after(25,drive)
        self.root.after(25,drive)
    monkeypatch.setattr(app.Window,'__init__',intercept)
    return result


@pytest.mark.parametrize('headless', [True, False], ids=['controller-no-display', 'native-tk'])
def test_preview_workspace_map_and_bag_workflow(tmp_path, monkeypatch, headless):
    from tkinter import filedialog

    if headless:
        widget_boundary(monkeypatch)
    elif not os.environ.get('DISPLAY'):
        pytest.skip('native Tk display required')

    workspace = tmp_path / 'project'
    maps = workspace / 'maps'
    replays = workspace / 'replays'
    maps.mkdir(parents=True)
    replays.mkdir()
    files(maps)
    recording = replays / 'practice.mcap'
    make_bag(recording)
    reference = workspace / 'reference.csv'
    reference.write_text('# s_m,x_m,y_m\n0,0,0\n1,2,0\n3,2,2\n5,0,2\n')
    originals = {path: path.read_bytes() for path in workspace.rglob('*') if path.is_file()}
    monkeypatch.setattr(filedialog, 'askdirectory', lambda **kw: str(workspace))
    report, manifest = synthetic_summary_files(tmp_path)
    picks = iter((reference, manifest, report))
    monkeypatch.setattr(filedialog, 'askopenfilename', lambda **kw: str(next(picks)))

    def steps(window):
        assert [window.tabs.tab(tab, 'text') for tab in window.tabs.tabs()] == [
            'Workspace', 'Map preview', 'Bag replay', 'Trial tools',
        ]
        assert window.tabs.select() == str(window.workspace_page)
        assert not window.actions and not window.prepare() and not window.action('start')
        assert not hasattr(window, 'catalog') and not hasattr(window, 'run_page')
        browser = window.workspace
        assert browser.workspace is None
        browser.select.invoke()
        yield lambda: browser.workspace is not None
        assert browser.current().zone == 'maps'
        browser.open_button.invoke()
        yield lambda: window.proposal is not None
        assert window.tabs.select() == str(window.map_page)
        assert len(window.proposal['routes']) == 2

        window.practice_map.invoke()
        yield lambda: window.proposal is not None
        assert window.paths['Map image'].name == 'practice.pgm'
        assert window.route_box.current() == 0
        assert not window.prepare()

        window.tabs.select(window.workspace_page)
        browser.choice.current(1)
        browser.show()
        browser.open_button.invoke()
        yield lambda: window.replay.bag is not None
        replay = window.replay
        assert window.tabs.select() == str(window.replay_page)
        assert replay.bag.paths == (recording.name,) and not replay.playing
        replay.reference_file.invoke()
        yield lambda: replay.reference is not None
        assert replay.comparison is None
        replay.frame_choice.set('map')
        replay.change_frame()
        replay.confirm_frame.invoke()
        yield lambda: replay.comparison is not None
        assert replay.canvas.find_withtag('reference-polyline')
        assert replay.worst.instate(['!disabled'])

        window.tabs.select(window.trial_page)
        trial = window.trial
        trial.practice.invoke()
        trial.config_default.invoke()
        trial.values[0].set('4000,4500')
        trial.preview_button.invoke()
        assert len(trial.cases.get_children()) == 2

        trial.manifest_button.invoke()
        trial.report_button.invoke()
        trial.read_button.invoke()
        assert len(trial.laps.get_children()) == 3

    def forbid_process(*args, **kwargs):
        pytest.fail('Studio Preview must not launch a process')

    monkeypatch.setattr(subprocess, 'Popen', forbid_process)
    result = scenario(monkeypatch, steps)
    try:
        assert app.main(['--preview']) == 0 and result == ['ok']
    finally:
        if not headless:
            # Release Tk objects on the test thread before later workers can collect them.
            gc.collect()
    files_after = {path: path.read_bytes() for path in workspace.rglob('*') if path.is_file()}
    assert files_after == originals


def test_native_entrypoint_works_with_real_catalog_without_worker(tmp_path, monkeypatch):
    widget_boundary(monkeypatch)
    from tkinter import filedialog
    from optimizer_input_campaign import InputCampaignManager
    workspace=tmp_path/'my tracks'
    (workspace/'maps').mkdir(parents=True)
    (workspace/'replays').mkdir()
    samples=files(workspace/'maps')
    raw={p: p.read_bytes() for p in samples.values()}
    recording=workspace/'replays'/'selected run.mcap'; make_bag(recording)
    raw[recording]=recording.read_bytes()
    dirs=iter([workspace,tmp_path/'browse-only',workspace])
    (tmp_path/'browse-only').mkdir()
    monkeypatch.setattr(filedialog,'askdirectory',lambda **k: str(next(dirs)))
    workers=[]
    fds=[]
    def boundary(self,fd,token):
        workers.append((self.root,token))
        fds.append(os.dup(fd))  # Keep the existing worker lock alive, without spawning.
    monkeypatch.setattr(InputCampaignManager,'_spawn',boundary)
    def forbid(*args,**kwargs): pytest.fail('must not launch any process in the native Studio controller')
    monkeypatch.setattr(subprocess,'Popen',forbid)
    def steps(w):
        assert w.live and w.catalog is None and not list(workspace.glob('optimizer-*'))
        assert w.tabs.select() == str(w.workspace_page)
        assert w.action('start') is False and w.prepare() is False
        w.workspace.select.invoke()
        yield lambda: w.workspace.workspace is not None
        assert w.catalog is None and not list(workspace.glob('optimizer-*'))
        w.workspace.optimizer_button.invoke()
        yield lambda: bool(w.snapshot)
        assert w.snapshot['phase'] == 'empty' and not workers and w.catalog.root.parent == workspace
        assert w.tabs.select() == str(w.workspace_page)
        w.workspace.open_button.invoke()
        yield lambda:w.proposal is not None
        assert w.blobs[:2]==tuple(raw[p] for p in samples.values())
        w.route_box.current(0); w.dir_box.set('Clockwise'); w.route_changed()
        assert not w.prepare_button.instate(['disabled'])
        w.prepare_button.invoke()
        yield lambda:w.snapshot is not None and w.snapshot['phase']=='ready'
        revision=w.snapshot['id']
        assert w.snapshot['actions']==['start'] and not workers and not w.paths
        assert w.snapshot['direction']=='clockwise' and not w.workspace_map
        assert 'Prepared' in w.run_status.get()
        assert w.tabs.select() == str(w.run_page)
        w.snapshot=dict(w.snapshot,id='0'*32)
        w.actions['start'].invoke()
        yield lambda:not w.pending
        assert 'revision changed' in w.message.get() and not workers and w.snapshot is None
        w.refresh_button.invoke()
        yield lambda:w.snapshot is not None
        assert w.snapshot['id']==revision
        w.workspace.select.invoke()
        yield lambda:w.workspace.workspace is not None
        assert w.workspace.workspace.root != workspace and w.action('start') is False
        w.workspace.select.invoke()
        yield lambda:w.workspace.workspace is not None
        assert w.workspace.workspace.root == workspace
        w.workspace.choice.current(1); w.workspace.show(); w.workspace.open_button.invoke()
        yield lambda:w.replay.bag is not None
        assert w.replay.bag.paths==(recording.name,) and not w.replay.playing and not workers
        w.actions['start'].invoke()
        yield lambda:w.snapshot is not None and w.snapshot['phase']=='running'
        assert len(workers)==1 and w.snapshot['id']==revision
        assert w.action('start') is False and w.prepare() is False
        w.actions['pause'].invoke()
        yield lambda:w.snapshot is not None and w.snapshot['phase']=='pausing'
        assert not w.can_action('resume')
        # Existing recovery observes the worker lock released and authorizes Resume.
        os.close(fds.pop())
        w.refresh_button.invoke()
        yield lambda:w.snapshot is not None and w.snapshot['phase']=='paused'
        assert w.snapshot['stage']=='interrupted'
        w.actions['resume'].invoke()
        yield lambda:w.snapshot is not None and w.snapshot['phase']=='running'
        assert w.snapshot['id']==revision and len(workers)==2
        assert all(p.read_bytes()==content for p,content in raw.items())
    result=scenario(monkeypatch,steps)
    try:
        assert app.main([])==0 and result==['ok']
    finally:
        for fd in fds: os.close(fd)


def test_native_explicit_catalog_open_does_not_dispatch(tmp_path,monkeypatch):
    widget_boundary(monkeypatch)
    from optimizer_input_catalog import InputCampaignCatalog
    root=tmp_path/'known catalog'
    InputCampaignCatalog(root)
    def steps(w):
        yield lambda:w.snapshot is not None
        assert w.live and w.catalog.root==root and w.snapshot['phase']=='empty'
        assert w.actions['start'].instate(['disabled']) and not list(root.glob('run-*'))
    result=scenario(monkeypatch,steps)
    assert app.main(['--state-dir',str(root)])==0 and result==['ok']



def synthetic_summary_files(tmp_path):
    """Pinned schema-shaped synthetic fixture; not a recording or real run."""
    manifest=tmp_path/'run_manifest.json'
    report=tmp_path/'report.json'
    manifest.write_text(json.dumps({
        'schema':'sdu-apex-mpc-run-manifest/v1','sealed_before_launch':True,'run_id':'synthetic-fixture',
        'runtime':{'track':'practice','trajectory':{'sha256':PRACTICE_SHA},'diagnostics':'on'},
        'trajectory_sha256':PRACTICE_SHA,
    }))
    report.write_text(json.dumps({
        'schema':'sdu_apex_mpc_run_report/v4','experiment_regime':'live_closed_loop',
        'metadata':{'trajectory_sha256':PRACTICE_SHA,'operator_supplied_run_metadata':{}},
        'summary':{'recorded_lap_times_s':[5.0,4.85,4.85],'lap_time_event_source':'lap_counter_transition',
                   'cycles_scored':150,'published_commands':149,
                   'gate_ms':{'count':140,'p95':18.5,'max':22.25,'at_or_over_budget':1},
                   'score_cutoff_reason':None},
    }))
    return report,manifest


ROOT = app.ROOT
STATUS = {'mode': 'read-only-preview', 'actions': [], 'catalog_open': False, 'solver_available': False}


@pytest.fixture
def launch(tmp_path):
    home=tmp_path/'home with space'; home.mkdir()
    cwd=tmp_path/'unrelated cwd'; cwd.mkdir()
    alias=tmp_path/'Raceline Studio'; alias.symlink_to(ROOT / 'raceline-studio')
    env={**os.environ,'HOME':str(home),'XDG_DATA_HOME':str(home/'share'),'RACELINE_PYTHON':sys.executable}
    for key in ('DISPLAY','WAYLAND_DISPLAY','PYTHONPATH','PYTHONDONTWRITEBYTECODE'):
        env.pop(key,None)
    def run(*args, changes=None, executable=None):
        return subprocess.run([*(executable or [str(alias)]),*args],cwd=cwd,
                env={**env,**(changes or {})},capture_output=True,text=True,timeout=30)
    return run,home

def test_status_is_static_even_with_an_existing_state_dir(launch,tmp_path):
    run,home=launch
    secret=tmp_path/'untouched'; secret.mkdir()
    data=secret/'active.json'; data.write_text('broken production state')
    (home/'.sdu-apex-desktop-v3').symlink_to(secret,target_is_directory=True)
    (tmp_path/'numpy.py').write_text("raise ImportError('NumPy is unavailable')")
    result=run('--status',changes={'PYTHONPATH':str(tmp_path)})
    assert result.returncode==0 and json.loads(result.stdout)==STATUS
    assert data.read_text()=='broken production state'
    assert list(home.iterdir())==[home/'.sdu-apex-desktop-v3']
