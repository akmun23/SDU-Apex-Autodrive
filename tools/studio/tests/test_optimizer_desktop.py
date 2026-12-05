import gc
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


def files(tmp):
    y,x=np.indices((128,255)); free=np.zeros_like(x,dtype=bool)
    for cx in (64,190):
        d=np.hypot((x-cx)*.05,(y-64)*.05)
        free|=(d>1.3)&(d<2.6)
    p=tmp/'circuit.pgm'; m=tmp/'circuit.yaml'
    p.write_bytes(b'P5\n255 128\n255\n'+np.where(free,254,0).astype('uint8').tobytes())
    m.write_text('image: circuit.pgm\nresolution: 0.05\norigin: [-3.2, 1.7, 0.31]\nnegate: 0\nfree_thresh: 0.25\noccupied_thresh: 0.65\nmode: trinary\n')
    return {'Map image':p,'Map metadata':m}


def test_read_only_map_adapter_and_direct_actions(tmp_path):
    paths=files(tmp_path)
    proposal=app.prepare_preview(paths)
    assert len(proposal['routes'])==2 and proposal['selected_route_id'] is None
    ids=[r['id'] for r in proposal['routes']]
    shape=app.route_projection(proposal['routes'],300,240)
    assert {i for i,_ in shape}==set(ids)
    assert all(0<=x<=300 and 0<=y<=240 for _,pts in shape for x,y in pts)
    catalog=app.PreviewCatalog()
    assert catalog.status()=={'mode':'read-only-preview','actions':[],'catalog_open':False,'solver_available':False}
    with pytest.raises(app.PreviewOnlyError): catalog.create(*paths.values(),route_id=ids[1],direction='counterclockwise')
    for action in ('start','pause','resume','anything'):
        with pytest.raises(app.PreviewOnlyError): catalog.action(action,expected_revision='0'*32)
    assert set(tmp_path.iterdir())==set(paths.values())


def test_reject_special_or_oversized_inputs(tmp_path):
    f=tmp_path/'f'; f.write_bytes(b'123')
    with pytest.raises(ValueError): app.bounded_file(f,2)
    s=tmp_path/'s'; s.symlink_to(f)
    with pytest.raises(OSError): app.bounded_file(s,10)
    fifo=tmp_path/'pipe'; os.mkfifo(fifo)
    with pytest.raises(ValueError): app.bounded_file(fifo,10)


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
    from test_trial_preview import synthetic_summary_files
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


def test_trajectory_normalization_across_extreme_signed_frames():
    import math
    from optimizer_replay_tab import fit_view,relative_value
    high=1.7e308
    for px,expected in [(-high,13.),(0.,150.),(high,287.)]:
        fit=fit_view((-high,high,-1.,1.),300,200)
        assert fit((px,0.))==(expected,100.)
    assert fit((float('nan'),0.)) is None
    assert fit((0.,float('inf'))) is None
    assert fit_view((0.,float('nan'),0.,10.),300,200) is None
    assert fit_view((2.,1.,0.,1.),300,200) is None
    assert relative_value(-high,high,1e308)==pytest.approx(.7941176470588235)
    assert relative_value(-high,high,float('nan')) is None
    assert relative_value(1e308,math.nextafter(1e308,math.inf),1e308)==0.
    # Large constant x must not erase a small but known y extent.
    vertical=fit_view((high,high,1e-310,2e-310),300,200)
    assert vertical((high,1e-310))==(150.,187.)
    assert vertical((high,2e-310))==(150.,13.)
    # Equal spatial scale on x and y, even when the box aspect ratio differs.
    window=fit_view((-2.,2.,-1.,1.),300,200)
    x0,y0=window((0.,0.)); x1,y1=window((1.,1.))
    assert x1-x0 == pytest.approx(y0-y1)


def test_extreme_chart_coordinates_and_redraw_failure_do_not_stop_polling():
    from types import SimpleNamespace
    import math
    import tkinter as tk
    from optimizer_bags import Recording,Sample,Topic
    from optimizer_replay_tab import ReplayTab
    clock_start=1_800_000_000_000_000_000
    items=[Sample(clock_start,(-1e308,0.),'map',-1e308,'body'),
           Sample(clock_start+1,(1e308,0.),'map',1e308,'body'),
           Sample(clock_start+2,(float('nan'),0.),'map',float('nan'),'body')]
    topic=Topic('/test','known','cdr','Recorded value','m/s',items,[s.ns for s in items])
    class Canvas:
        broken=False
        positions=[]
        def winfo_width(self): return 300
        def winfo_height(self): return 200
        def delete(self,*a): pass
        def create_text(self,*a,**kw): pass
        def create_oval(self,*nums,**kw):
            if self.broken: raise tk.TclError('temporary native paint failure')
            assert all(math.isfinite(v) for v in nums)
            self.positions.append(nums)
        create_line=create_oval
    v=ReplayTab.__new__(ReplayTab)
    v.tk=tk; v.canvas=Canvas(); v.bag=Recording((),'MCAP',{},clock_start,clock_start+2,3,[])
    v.selected=lambda:topic; v.trajectory=items; v.bounds={'map':(-1e308,1e308,0.,0.)}
    v.comparison=None
    v.position_ns=1; v.plot=DummyValue('Trajectory'); v.elapsed=DummyValue(); v.detail=DummyValue()
    v.render(); assert len(v.canvas.positions)==3
    v.canvas.positions.clear(); v.plot.set('Recorded value vs time'); v.render()
    assert len(v.canvas.positions)==4
    v.canvas.broken=True; v.closed=False; v.parent=DummyRoot()
    v._poll_once=v.render
    v.poll(); assert 'still available' in v.detail.get()
    first=v.poll_id
    _,callback=v.parent.alarms.pop(first)
    v.canvas.broken=False; callback()
    assert v.poll_id!=first and 'Recorded value' in v.detail.get()
    # Even an unrelated paint failure doesn't silently destroy the timer.
    v._poll_once=lambda:(_ for _ in ()).throw(IndexError('unexpected paint bug'))
    with pytest.raises(IndexError): v.poll()
    assert v.poll_id in v.parent.alarms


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


def test_status_preserves_legacy_and_reports_optional_non_certifying_outcomes():
    from studio_optimizer import status_text
    legacy={'phase':'finished','id':'0123456789','best_lap_s':4.8,'best_reserve_m':0.01}
    baseline=status_text(legacy)
    assert '4.800 s (not Unity)' in baseline and '10.00 mm' in baseline
    assert status_text(dict(legacy,search_outcome=None))==baseline
    assert status_text(dict(legacy,search_outcome={'code':'producer-arbitrary'}))==baseline
    reported=status_text(dict(legacy,search_outcome={'code':'budget_limit_reported','reasons':['cpu_limit']}))
    assert reported.startswith(baseline) and 'not a proved plateau' in reported
