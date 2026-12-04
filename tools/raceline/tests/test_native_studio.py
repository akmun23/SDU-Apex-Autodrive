'''Launch the normal Studio path with real catalog/state; never launch a worker.'''
import os
from pathlib import Path
import subprocess
import time

import pytest

from test_optimizer_desktop import DummyCanvas, DummyRoot, DummyValue, DummyWidget, app, files
from apex_studio.tests.test_bags import make_bag


def widget_boundary(monkeypatch):
    import tkinter as tk
    from tkinter import ttk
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
        assert w.action('start') is False and w.prepare() is False
        w.workspace.select.invoke()
        yield lambda: w.workspace.workspace is not None
        assert w.catalog is None and not list(workspace.glob('optimizer-*'))
        w.workspace.open_map.invoke()
        yield lambda:w.proposal is not None
        assert w.blobs[:2]==tuple(raw[p] for p in samples.values())
        w.route_box.current(0); w.dir_box.set('Clockwise'); w.route_changed()
        assert w.prepare_button.instate(['disabled'])
        w.attach_button.invoke()
        yield lambda:bool(w.snapshot)
        assert w.snapshot['phase']=='empty' and not workers and w.catalog.root.parent==workspace
        w.prepare_button.invoke()
        yield lambda:w.snapshot is not None and w.snapshot['phase']=='ready'
        revision=w.snapshot['id']
        assert w.snapshot['actions']==['start'] and not workers and not w.paths
        assert w.snapshot['direction']=='clockwise' and not w.workspace_map
        assert 'Prepared' in w.run_status.get()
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
        w.workspace.choice.current(1); w.workspace.show(); w.workspace.open_replay.invoke()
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
