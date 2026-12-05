import json
import os
from pathlib import Path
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
        self.parent=args[0] if args else None; self.kw=kw; self.disabled=False; self.value=kw.get('textvariable',DummyValue()); self.items=[]; self.selected=None; self.hidden_tabs=set(); self.selection_item=()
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
    def add(self,tab,**kw):
        if any(page is tab for page,_ in self.items):
            self.hidden_tabs.discard(tab)
        else:
            self.items.append((tab,kw['text']))
    def hide(self,tab): self.hidden_tabs.add(tab)
    def select(self,tab=None):
        if tab is not None:
            self.hidden_tabs.discard(tab)  # Tk programmatic select unhides the target.
            self.selected=tab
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


@pytest.mark.parametrize('headless',[True,False],ids=['controller-no-display','native-tk'])
def test_real_desktop_entry_controls(tmp_path,monkeypatch,headless):
    # Real main, map parser, actions, replay and report I/O. Only the Tk widget
    # boundary is simulated when a display is unavailable; no worker is mocked.
    import tkinter as tk
    from tkinter import ttk,filedialog
    if headless:
        monkeypatch.setattr(tk,'Tk',DummyRoot); monkeypatch.setattr(tk,'StringVar',DummyValue)
        monkeypatch.setattr(tk,'Canvas',DummyCanvas); monkeypatch.setattr(tk,'DoubleVar',DummyValue)
        for key in ('Frame','Label','LabelFrame','Button','Combobox','Treeview','Notebook','Scrollbar','Scale','Entry'):
            monkeypatch.setattr(ttk,key,DummyWidget)
    elif not os.environ.get('DISPLAY'):
        pytest.skip('native Tk display required')
    from test_optimizer_bags import make_bag
    path=tmp_path/'tiny.mcap'; make_bag(path)
    reference=tmp_path/'accepted practice.csv'
    reference.write_text('# s_m,x_m,y_m\n0,0,0\n1,2,0\n3,2,2\n5,0,2\n')
    wrong_reference=tmp_path/'broken.csv'; wrong_reference.write_text('bad')
    from test_trial_preview import synthetic_summary_files
    report,manifest=synthetic_summary_files(tmp_path)
    workspace_dir=tmp_path/'studio data'
    workspace_dir.mkdir(); (workspace_dir/'maps').mkdir()
    files(workspace_dir/'maps')
    replays=workspace_dir/'replays'; replays.mkdir()
    mcap=replays/'workspace copy.mcap'; make_bag(mcap)
    (replays/'display-only.db3').touch()
    monkeypatch.setattr(filedialog,'askdirectory',lambda **k:str(workspace_dir))
    paths=files(tmp_path); picks=iter([*map(str,paths.values()),str(path),str(reference),str(wrong_reference),
                                      str(manifest),str(report)])
    mpc_config=app.ROOT/'f1tenth_mpc/config/mpc_practice.yaml'
    before={p:p.read_bytes() for p in (mpc_config,manifest,report,mcap)}
    monkeypatch.setattr(filedialog,'askopenfilename',lambda **k:next(picks))
    real_init=app.Window.__init__
    result=[]
    def intercept(self,*args,**kwargs):
        real_init(self,*args,**kwargs)
        def steps():
            assert [self.tabs.tab(i,'text') for i in self.tabs.tabs()]==['Workspace','Map preview','Run unavailable','Bag replay','Unity trials']
            w=self.workspace
            assert w.workspace is None and w.request is None
            w.select.invoke()
            yield lambda: w.request is None
            assert w.current().display=='maps/circuit.pgm + circuit.yaml'
            assert 'Missing folders' in w.status.get()
            assert w.open_replay.instate(['disabled'])
            w.open_map.invoke()
            yield lambda: self.proposal is not None
            assert self.tabs.select()==str(self.pages[0]) and len(self.proposal['routes'])==2
            assert self.workspace_map is not None and not self.paths
            self.discard.invoke()
            assert self.workspace_map is None and not self.paths and self.proposal is None
            self.files['Map image'].invoke(); self.files['Map metadata'].invoke(); self.preview_button.invoke()
            yield lambda: self.proposal is not None
            assert self.route_box.current()==-1 and self.prepare_button.instate(['disabled'])
            self.route_box.current(1); self.dir_box.set('Counterclockwise'); self.draw()
            assert self.prepare() is False and 'Read-only preview' in self.message.get()
            for name in ('start','pause','resume'):
                assert self.actions[name].instate(['disabled'])
                assert self.actions[name].invoke() in (None,'')
                assert self.action(name) is False
                # A hostile programmatic re-enable still uses the fixed deny handler.
                self.actions[name].state(['!disabled'])
                assert self.actions[name].invoke() in (False,0,'0')
            self.prepare_button.state(['!disabled'])
            assert self.prepare_button.invoke() in (False,0,'0')
            assert not self.pending and not hasattr(self,'catalog')
            self.render()
            assert self.prepare_button.instate(['disabled'])
            self.tabs.select(self.workspace_page)
            w.choice.current(1); w.show()
            assert w.current().display=='replays/display-only.db3' and w.open_replay.instate(['disabled'])
            assert 'file picker' in w.detail.get() and not self.replay.open_workspace(w.workspace,w.current())
            w.choice.current(2); w.show()
            assert w.current().display=='replays/workspace copy.mcap' and w.open_map.instate(['disabled'])
            w.open_replay.invoke()
            assert self.tabs.select()==str(self.pages[2])
            assert self.replay.job is not None and not self.replay.playing
            w.replay()
            assert 'Bag replay is busy' in w.status.get()
            yield lambda: self.replay.bag is not None
            assert self.replay.bag.paths==(mcap.name,) and not self.replay.playing and self.replay.position_ns==0
            self.replay.file.invoke()
            yield lambda: self.replay.job is None
            assert self.replay.bag.paths==(path.name,)
            assert self.replay.bag.count==3 and 'm/s' in self.replay.detail.get()
            self.replay.seek_ns(1_000_000_000); assert '(other)' in self.replay.detail.get()
            self.replay.play.invoke(); assert self.replay.playing
            self.replay.play.invoke(); assert not self.replay.playing
            self.replay.seek(1.0)
            assert self.replay.bag.start_ns+self.replay.position_ns==self.replay.bag.end_ns
            self.replay.play.invoke()
            assert self.replay.playing
            self.replay.show_bag(self.replay.bag)
            assert not self.replay.playing and self.replay.clock_ns is None and self.replay.position_ns==0
            self.replay.reference_file.invoke()
            yield lambda: self.replay.reference is not None
            assert 'CSV has no frame ID' in self.replay.reference_status.get()
            assert self.replay.confirm_frame.instate(['disabled'])
            assert 'nearest CSV' not in self.replay.detail.get()
            assert not self.replay.canvas.find_withtag('reference-polyline')
            self.replay.frame_choice.set('map'); self.replay.change_frame()
            self.replay.confirm_frame.invoke()
            yield lambda: self.replay.comparison is not None
            assert '2/2 retained poses sampled' in self.replay.reference_status.get()
            assert 'max 1.000 m' in self.replay.reference_status.get()
            assert 'nearest CSV path 1.000 m' in self.replay.detail.get()
            assert self.replay.canvas.find_withtag('reference-polyline')
            self.replay.seek_ns(1_000_000_000)
            assert 'not in confirmed frame; overlay hidden' in self.replay.detail.get()
            assert not self.replay.canvas.find_withtag('reference-polyline')
            self.replay.worst.invoke()
            assert self.replay.position_ns==0 and 'nearest CSV path 1.000 m' in self.replay.detail.get()
            self.replay.reference_file.invoke()
            yield lambda: self.replay.job is None
            assert self.replay.reference.name=='accepted practice.csv'
            assert 'Reference retained' in self.replay.reference_status.get()
            assert self.replay.comparison is None and self.replay.frame.get()==''
            self.replay.clear_reference_button.invoke()
            assert self.replay.reference is None and self.replay.worst.instate(['disabled'])
            self.tabs.select(self.pages[3])
            trial=self.trial
            assert trial.preview_button.instate(['disabled']) and trial.read_button.instate(['disabled'])
            trial.practice.invoke(); trial.config_default.invoke()
            trial.values[0].set('4000,4500'); trial.values[1].set('1450,1500')
            trial.preview_button.invoke()
            assert len(trial.cases.get_children())==4 and 'Nothing ran or changed' in trial.plan_status.get()
            assert 'No MPC diagnostic capture' in trial.profile_help.get()
            trial.mode.current(1)
            assert not trial.cases.get_children() and 'diagnostics + bag' in trial.profile_help.get()
            assert 'Not comparable' in trial.profile_help.get()
            trial.preview_button.invoke()
            assert len(trial.cases.get_children())==4
            trial.values[0].set('4500,4500.0000000001')
            trial.values[1].set('1450,1450.000000001')
            trial.preview_button.invoke()
            assert len(trial.cases.get_children())==1 and 'float32 rounding' in trial.plan_status.get()
            trial.values[0].set('1e-100')
            trial.preview_button.invoke()
            assert not trial.cases.get_children() and 'rounds to zero' in trial.plan_status.get()
            trial.manifest_button.invoke(); trial.report_button.invoke(); trial.read_button.invoke()
            assert 'run identity and raw bag not verified' in trial.result_status.get()
            assert '18.50 ms' in trial.result_status.get() and len(trial.laps.get_children())==3
            assert all(p.read_bytes()==raw for p,raw in before.items())
            result.append('ok')
        gen=steps(); until=iter((lambda:True,)); checks=[next(until)]
        deadline=time.monotonic()+15
        def drive():
            try:
                if time.monotonic()>deadline: raise RuntimeError('Tk desktop smoke timed out: '+self.message.get())
                if checks[0](): checks[0]=next(gen)
            except StopIteration: self.close(); return
            except Exception as exc: result.append(exc); self.close(); return
            self.root.after(25,drive)
        self.root.after(10,drive)
    monkeypatch.setattr(app.Window,'__init__',intercept)
    # Install the guards before *real startup*, not just clicking a late tab.
    import builtins
    import io
    blocked=('optimizer_input_catalog','optimizer_input_campaign','optimizer_solver','command_ocp','casadi')
    baseline=set(tmp_path.rglob('*'))
    with monkeypatch.context() as guard:
        def forbidden(*args,**kwargs): raise AssertionError('must not launch processes or modify the filesystem')
        guard.setattr(subprocess,'Popen',forbidden)
        for name in ('system','execv','execve','posix_spawn','posix_spawnp','fork','replace','rename','unlink','mkdir','rmdir'):
            guard.setattr(os,name,forbidden)
        def guard_text_open(fn):
            def read_only(file,mode='r',*args,**kwargs):
                assert not any(flag in mode for flag in 'wax+'), 'must not write files'
                return fn(file,mode,*args,**kwargs)
            return read_only
        guard.setattr(builtins,'open',guard_text_open(builtins.open))
        guard.setattr(io,'open',guard_text_open(io.open))
        original_open=os.open
        def read_only_fd(file,flags,*args,**kwargs):
            assert not flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND), 'must not write files'
            return original_open(file,flags,*args,**kwargs)
        guard.setattr(os,'open',read_only_fd)
        original_import=builtins.__import__
        def permitted_import(name,*args,**kwargs):
            assert name.split('.')[-1] not in blocked, f'no native job imports: {name}'
            return original_import(name,*args,**kwargs)
        guard.setattr(builtins,'__import__',permitted_import)
        assert app.main(['--status'])==0
        assert app.main(['--preview'])==0
    assert result==['ok'],result
    assert set(tmp_path.rglob('*'))==baseline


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
