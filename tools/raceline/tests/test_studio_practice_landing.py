'''The production landing has no startup effects; readback fixtures are explicit.'''
from dataclasses import replace
import subprocess

import pytest

from optimizer_bags import read_bag
from studio_practice_landing import FixtureResult, REFERENCE_SHA256, WITNESS_SHA256, UNAVAILABLE
from test_native_studio import scenario, widget_boundary
from test_optimizer_bags import make_bag
from test_optimizer_desktop import app


def disarm_external(monkeypatch):
    widget_boundary(monkeypatch)
    from tkinter import filedialog
    def nope(*args, **kwargs):
        pytest.fail('landing must never ask for a path or start a process')
    monkeypatch.setattr(filedialog, 'askopenfilename', nope)
    monkeypatch.setattr(filedialog, 'askdirectory', nope)
    monkeypatch.setattr(subprocess, 'Popen', nope)


def test_normal_start_path_is_picker_free_and_unqualified(monkeypatch):
    disarm_external(monkeypatch)
    def verify(w):
        panel = w.practice_landing
        assert w.view_mode == 'practice' and w.landing_page.packed and not getattr(w.tabs, 'packed', False)
        assert panel.start.kw['text'] == 'Start Practice'
        assert panel.start.instate(['disabled']) and panel.start.invoke() is None
        assert not panel.see_visible and panel.info.get() == UNAVAILABLE
        assert not panel.fixture_begin('a'*32) and not panel.replay()
        assert not w.open_practice_recording(None, 'a'*32)
        w.open_tools_button.invoke()
        assert w.view_mode == 'tools' and w.tabs.packed and not w.landing_page.packed
        assert w.tabs.select() == str(w.pages[1])
        w.open_tools_button.invoke()
        assert w.view_mode == 'practice' and not w.tabs.packed
        yield lambda: True
    result = scenario(monkeypatch, verify)
    assert app.main([]) == 0 and result == ['ok']


def test_only_same_fixture_bag_opens_then_failure_clears_previous_result(tmp_path, monkeypatch):
    disarm_external(monkeypatch)
    raw = tmp_path/'synthetic.mcap'; make_bag(raw)
    recording = read_bag(raw)
    run_a, run_b = 'a'*32, 'b'*32
    fixture = FixtureResult(run_a, REFERENCE_SHA256, WITNESS_SHA256, (4.910,)*5, recording)
    bundled = '03433092578e36f2dc143b3272c6bce507bef10675c1a2b96989c7757653e03b'
    original = app.Window.__init__
    def allow_fixture(self, *args, **kwargs):
        original(self, *args, **kwargs, practice_fixture=True)
    monkeypatch.setattr(app.Window, '__init__', allow_fixture)
    def verify(w):
        panel = w.practice_landing
        assert not panel.fixture_finish(fixture)
        assert panel.fixture_begin(run_a) and not panel.see_visible
        assert not panel.fixture_finish(replace(fixture,reference_sha256=bundled))
        assert not panel.fixture_finish(replace(fixture,laps_seconds=(float('nan'),)*5))
        assert panel.fixture_finish(fixture)
        assert panel.see_visible and 'TESTDATA' in panel.info.get() and '4,910' in panel.summary.get()
        assert not w.open_practice_recording(recording,run_b)
        assert not w.open_practice_recording(replace(recording),run_a)
        w.replay.job=object()
        assert not panel.see.invoke() and 'manuel import' in panel.info.get()
        w.replay.job=None
        assert panel.see.invoke() and w.replay.bag is recording and not w.replay.playing
        assert w.view_mode == 'practice-replay' and w.tabs.select() == str(w.pages[2])
        assert 'TESTDATA' in w.replay.info.get() and run_a in w.replay.info.get()
        assert not w.replay.file.packed and not w.replay.directory.packed
        assert w.tabs.hidden_tabs == set(w.pages_except_replay())
        assert panel.fixture_begin(run_b) and not panel.see_visible
        assert w.replay.bag is None and not w.replay.topics.get_children() and w.view_mode == 'practice'
        assert not panel.fixture_finish(fixture) and panel.fixture_fail(run_b)
        assert 'ingen omgangstid' in panel.info.get() and not panel.summary.get() and not panel.replay()
        w.open_tools_button.invoke()
        assert not w.tabs.hidden_tabs and w.replay.file.packed and w.replay.directory.packed
        yield lambda: True
    result = scenario(monkeypatch, verify)
    assert app.main([]) == 0 and result == ['ok']


def test_native_replay_keyboard_does_not_expose_advanced_tabs(tmp_path):
    import tkinter as tk
    from tkinter import filedialog, ttk
    try:
        root=tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    raw=tmp_path/'fixture.mcap'; make_bag(raw)
    window=None
    try:
        window=app.Window(root,tk,ttk,filedialog,live=True,practice_fixture=True)
        panel=window.practice_landing
        tag='c'*32
        assert panel.fixture_begin(tag)
        assert panel.fixture_finish(FixtureResult(tag, REFERENCE_SHA256, WITNESS_SHA256, (4.910,)*5, read_bag(raw)))
        assert panel.replay()
        selected=str(window.pages[2])
        root.update()
        window.replay.play.focus_force()
        root.update()
        for pattern in ('<Control-Tab>','<Control-Shift-Tab>'):
            window.replay.play.event_generate(pattern)
            root.update()
            assert window.tabs.select()==selected
        assert all(window.tabs.tab(page,'state')=='hidden' for page in window.pages_except_replay())
        assert not window.replay.file.winfo_ismapped() and not window.replay.directory.winfo_ismapped()
        window.toggle_practice_tools()
        window.toggle_practice_tools()
        root.update()
        assert all(window.tabs.tab(page,'state')=='normal' for page in window.pages_except_replay())
    finally:
        window.close() if window is not None else root.destroy()


@pytest.mark.parametrize('operation', ['attach','prepare'])
def test_advanced_completion_does_not_unhide_optimizer_during_replay(tmp_path, monkeypatch, operation):
    from types import SimpleNamespace
    disarm_external(monkeypatch)
    bag=tmp_path/'fixture.mcap'; make_bag(bag)
    capture=read_bag(bag)
    catalog=SimpleNamespace(root=tmp_path/'unchanged')
    state={'phase':'ready','id':'e'*32}
    original=app.Window.__init__
    def allow_fixture(self,*a,**kw):
        original(self,*a,**kw,practice_fixture=True)
    monkeypatch.setattr(app.Window,'__init__',allow_fixture)

    def steps(w):
        p=w.practice_landing
        tag='d'*32
        assert p.fixture_begin(tag)
        assert p.fixture_finish(FixtureResult(tag, REFERENCE_SHA256, WITNESS_SHA256, (4.910,)*5, capture))
        assert p.replay()
        selected=str(w.pages[2])
        if operation=='attach':
            callback=lambda result:w.attached(result,None)
            result=(catalog,state)
        else:
            w.catalog=catalog
            callback,result=w.prepared,state
        w.pending=operation
        w.events.put((operation,callback,result,None))
        yield lambda: not w.pending
        # Actual event-drain state should commit without steering another view.
        assert w.catalog is catalog and w.snapshot is state
        assert w.view_mode=='practice-replay' and w.tabs.select()==selected
        assert w.tabs.hidden_tabs==set(w.pages_except_replay()) and w.replay.bag is capture
        w.toggle_practice_tools()
        w.toggle_practice_tools()
        assert w.view_mode=='tools'
        w.tabs.select(w.pages[0])
        w.pending=operation
        w.events.put((operation,callback,result,None))
        yield lambda:not w.pending
        assert w.tabs.select()==str(w.pages[1]) and not w.tabs.hidden_tabs
    finished=scenario(monkeypatch,steps)
    assert app.main([])==0 and finished==['ok']
