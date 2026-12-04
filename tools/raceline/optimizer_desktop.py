#!/usr/bin/env python3
"""Native Raceline Studio: local offline optimizer, route preview and recorded-data inspection."""
from __future__ import annotations

import sys

# Both modes and the shell launcher avoid creating bytecode files.
sys.dont_write_bytecode=True

import argparse
import json
import os
from pathlib import Path
import queue
import stat
import threading
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'raceline_optimizer'))
from optimizer_preview_catalog import PreviewCatalog, PreviewOnlyError
from optimizer_replay_tab import ReplayTab
from optimizer_trial_tab import TrialTab
from studio_practice_landing import PracticeLanding, style_native
from studio_workspace import discover, preview_map_pair
from studio_workspace_tab import WorkspaceTab
from studio_optimizer import ACTIONS, open_catalog, status_text

DIRECTIONS = {'Clockwise':'clockwise', 'Counterclockwise':'counterclockwise'}
MAP_FIELDS = ('Map image','Map metadata')
SEED_FIELD = 'Seed (optional)'
BLOCKED = 'Read-only preview. Prepare, Start, Pause and Resume are not connected.'


def bounded_file(path, limit):
    """Only explicit local regular files. Reject special files before blocking on read."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f'Choose a nonempty regular file no larger than {limit:,} bytes: {path.name}')
        data = f.read(limit + 1)
        end = os.fstat(f.fileno())
        if (len(data)!=info.st_size or not 0<len(data)<=limit
                or (info.st_size,info.st_mtime_ns,info.st_ctime_ns)!=(end.st_size,end.st_mtime_ns,end.st_ctime_ns)):
            raise ValueError('Input file changed during read. Select a finalized copy.')
        return data


def map_bytes(paths):
    from optimizer_map_routes import MAX_PGM, MAX_YAML
    return (bounded_file(paths['Map image'], MAX_PGM),
            bounded_file(paths['Map metadata'], MAX_YAML))


def preview_pair(pgm, yaml):
    proposal = PreviewCatalog.preview(pgm, yaml)
    if not proposal.get('routes'):
        raise ValueError(proposal.get('route_error') or 'No supported closed route in this map.')
    return proposal


def prepare_preview(paths):
    return preview_pair(*map_bytes(paths))


def route_projection(routes, width, height, padding=18):
    points = [p for r in routes for p in r['preview']]
    if not points or width < 2 * padding or height < 2 * padding:
        return []
    x, y = zip(*points)
    cx, cy = (max(x)+min(x))/2, (max(y)+min(y))/2
    scale = min((width-2*padding)/max(max(x)-min(x),1e-8), (height-2*padding)/max(max(y)-min(y),1e-8))
    return [(r['id'], [(width/2+(px-cx)*scale,height/2-(py-cy)*scale) for px,py in r['preview']]) for r in routes]


class Window:
    def __init__(self, root, tk, ttk, filedialog, *, live=False, state_dir=None, practice_fixture=False):
        self.root, self.picker = root, filedialog
        self.live = live
        if live:
            self.catalog = self.snapshot = self.bound_workspace = None
        self.blobs = None
        self.events = queue.Queue()
        self.pending = False
        self.closed = False
        self.paths, self.proposal, self.workspace_map = {}, None, None
        self.poll_id = None
        title = 'Raceline Studio' if self.live else 'Raceline Studio Preview'
        root.title('SDU Apex · ' + title)
        if live:
            style_native(root,ttk)
        root.minsize(700,675); root.geometry('900x770')
        root.protocol('WM_DELETE_WINDOW',self.close)
        body=ttk.Frame(root,padding=20); body.pack(fill='both',expand=True)
        header=ttk.Frame(body); header.pack(fill='x',pady=(0,13))
        ttk.Label(header,text=title,font=('TkDefaultFont',17,'bold')).pack(side='left')
        self.view_mode='tools' if not live else 'practice'
        self.practice_landing=None
        self.practice_tabs_hidden=False
        if live:
            self.open_tools_button=ttk.Button(header,text='Avanceret',command=self.toggle_practice_tools)
            self.open_tools_button.pack(side='right')
        else:
            ttk.Label(body,text='Read-only · no optimizer job control or simulator').pack(anchor='w',pady=(0,12))
        self.content=ttk.Frame(body); self.content.pack(fill='both',expand=True)
        self.tabs=ttk.Notebook(self.content)
        if not live:
            self.tabs.pack(fill='both',expand=True)
        setup=ttk.Frame(self.tabs,padding=12); run=ttk.Frame(self.tabs,padding=12)
        replay=ttk.Frame(self.tabs,padding=10); unity=ttk.Frame(self.tabs,padding=10)
        self.pages=(setup,run,replay,unity)
        self.workspace_page=ttk.Frame(self.tabs,padding=12)
        self.tabs.add(self.workspace_page,text='Workspace')
        self.workspace=WorkspaceTab(self.workspace_page,tk,ttk,filedialog,ROOT,
                                    self.use_workspace_map,self.use_workspace_replay)
        for tab,title in zip(self.pages,('Map & setup' if self.live else 'Map preview',
                                        'Run' if self.live else 'Run unavailable','Bag replay','Unity trials')):
            self.tabs.add(tab,text=title)
        self.tabs.enable_traversal()
        self.replay=ReplayTab(replay,tk,ttk,filedialog)
        self.trial=TrialTab(unity,tk,ttk,filedialog,ROOT)
        if live:
            self.landing_page=ttk.Frame(self.content,padding=(11,9))
            self.practice_landing=PracticeLanding(self.landing_page,tk,ttk,self.open_practice_recording,
                                                  self.clear_practice_recording,fixture=practice_fixture)
            self.landing_page.pack(fill='both',expand=True)
        setup_hint = ('Preview a map, select its physical route and direction, then prepare immutable inputs. '
                      'Prepare does not start the solver.' if self.live else
                      'Choose a map image and YAML to view supported closed routes. Nothing is saved.')
        ttk.Label(setup,text=setup_hint,wraplength=620).pack(anchor='w',pady=(0,5))
        self.files={}
        self.file_labels={}
        fields = [('Map image','pgm'),('Map metadata','yaml')]
        if self.live: fields.append((SEED_FIELD,'npz'))
        for name, ext in fields:
            bar=ttk.Frame(setup); bar.pack(fill='x',pady=2)
            self.files[name]=ttk.Button(bar,text=name+'…',command=lambda k=name,e=ext:self.choose(k,e))
            self.files[name].pack(side='left')
            self.file_labels[name]=tk.StringVar(value='Not selected')
            ttk.Label(bar,textvariable=self.file_labels[name],width=20).pack(side='left',padx=5)
        self.discard=ttk.Button(setup,text='Clear selected inputs',command=self.discard_draft); self.discard.pack(anchor='w')
        if self.live:
            self.clear_seed=ttk.Button(setup,text='Remove seed',command=self.remove_seed)
            self.clear_seed.pack(anchor='w')
        self.preview_button=ttk.Button(setup,text='Preview routes',command=self.preview); self.preview_button.pack(anchor='w',pady=(8,4))
        self.canvas=tk.Canvas(setup,width=240,height=110,bg='#132434',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True); self.canvas.bind('<Configure>',lambda _:self.draw())
        self.route=tk.StringVar()
        self.route_box=ttk.Combobox(setup,state='readonly',textvariable=self.route)
        self.route_box.pack(fill='x',pady=(4,0)); self.route_box.bind('<<ComboboxSelected>>',self.route_changed)
        self.direction=tk.StringVar()
        self.dir_box=ttk.Combobox(setup,state='readonly',values=list(DIRECTIONS),textvariable=self.direction)
        ttk.Label(setup,text='Driving direction' if self.live else 'Preview direction').pack(anchor='w',pady=(4,0)); self.dir_box.pack(fill='x')
        self.dir_box.bind('<<ComboboxSelected>>',self.route_changed)
        ttk.Label(run,text='Offline optimizer' if self.live else 'No job control in preview',
                  font=('TkDefaultFont',17,'bold')).pack(anchor='w')
        if self.live:
            ttk.Label(run,text='Open an external Workspace, then connect its private run catalog. '
                      'No job starts until you choose Start. Closing leaves an active worker alone.',
                      wraplength=620).pack(anchor='w',pady=6)
            self.attach_button=ttk.Button(run,text='Open this workspace for optimization',
                                          command=self.attach_workspace)
            self.attach_button.pack(anchor='w')
            self.refresh_button=ttk.Button(run,text='Refresh status',command=self.refresh)
            self.refresh_button.pack(anchor='w',pady=5)
            self.storage=tk.StringVar()
            ttk.Label(run,textvariable=self.storage,wraplength=620).pack(anchor='w')
            self.run_status=tk.StringVar()
            ttk.Label(run,textvariable=self.run_status,wraplength=620).pack(anchor='w',pady=8)
        else:
            ttk.Label(run,text=BLOCKED,wraplength=620).pack(anchor='w',pady=(5,7))
        self.prepare_button=ttk.Button(setup if self.live else run,text='Prepare selected inputs',command=self.prepare)
        self.prepare_button.pack(anchor='w')
        controls=ttk.Frame(run); controls.pack(anchor='w',pady=(7,5)); self.actions={}
        for action in ACTIONS:
            self.actions[action]=ttk.Button(controls,text=action.title(),command=lambda a=action:self.action(a))
            self.actions[action].pack(side='left',padx=(0,3))
        self.message=tk.StringVar()
        ttk.Label(run if self.live else body,textvariable=self.message,wraplength=620,
                  foreground='#9c3d13').pack(anchor='w',pady=(6,2))
        self.render()
        self.drain()
        if self.live:
            if state_dir is not None: self.attach_path(state_dir)
            self.root.after(5000, self.poll_catalog)

    def show_practice(self):
        self.view_mode='practice'
        self.tabs.pack_forget()
        self.landing_page.pack(fill='both',expand=True)
        self.open_tools_button.configure(text='Avanceret')

    def toggle_practice_tools(self):
        if self.view_mode!='practice':
            self.show_practice()
            return
        self.view_mode='tools'
        self.landing_page.pack_forget()
        if self.practice_tabs_hidden:
            for page in self.pages_except_replay(): self.tabs.add(page)
            self.practice_tabs_hidden=False
        self.replay.advanced_controls(True)
        self.tabs.configure(style='TNotebook')
        self.tabs.select(self.pages[1])
        self.tabs.pack(fill='both',expand=True)
        self.open_tools_button.configure(text='Tilbage til Practice')

    def pages_except_replay(self):
        return self.workspace_page,self.pages[0],self.pages[1],self.pages[3]

    def open_practice_recording(self,recording,run_id):
        panel=self.practice_landing
        result=panel.result if panel is not None and panel.fixture else None
        if (self.closed or result is None or result.recording is not recording or result.run_id!=run_id
                or not self.replay.open_decoded(recording)):
            return False
        self.replay.info.set('TESTDATA · session '+run_id+' · '+self.replay.info.get())
        self.replay.advanced_controls(False)
        self.view_mode='practice-replay'
        self.landing_page.pack_forget()
        self.tabs.select(self.pages[2])
        if not self.practice_tabs_hidden:
            # Hide actual states: stylizing tab headers is not access control.
            # Both focused-widget and toplevel Ctrl+Tab must stay on the bag.
            for page in self.pages_except_replay(): self.tabs.hide(page)
            self.practice_tabs_hidden=True
        self.tabs.configure(style='PracticeOnly.TNotebook')
        self.tabs.pack(fill='both',expand=True)
        self.open_tools_button.configure(text='Tilbage til Practice')
        return True

    def clear_practice_recording(self,recording):
        # Never clear unrelated manually imported recordings.
        if self.replay.clear_decoded(recording) and self.view_mode=='practice-replay':
            self.show_practice()

    def choose(self,k,ext):
        if self.pending or self.closed or k not in self.files: return
        types={'yaml':'*.yaml *.yml','pgm':'*.pgm','npz':'*.npz'}
        name=self.picker.askopenfilename(parent=self.root,title=k,filetypes=[(ext.upper(),types[ext])])
        if name:
            if self.workspace_map is not None and k in MAP_FIELDS: self.discard_draft()
            self.paths[k]=Path(name); self.file_labels[k].set(Path(name).name)
            self.clear_preview()

    def discard_draft(self):
        if self.pending or self.closed: return
        self.paths.clear(); self.workspace_map=None; self.clear_preview()
        for v in self.file_labels.values(): v.set('Not selected')

    def remove_seed(self):
        if not self.live or self.pending or self.closed: return
        self.paths.pop(SEED_FIELD,None)
        self.file_labels[SEED_FIELD].set('Not selected')
        self.clear_preview()

    def clear_preview(self):
        self.proposal=self.blobs=None
        self.route_box.set(''); self.route_box.configure(values=()); self.dir_box.set('')
        self.message.set('')
        self.draw(); self.render()

    def use_workspace_map(self,workspace,asset):
        if self.pending or self.closed: return False
        self.discard_draft()
        self.workspace_map=(workspace,asset)
        for field,member in zip(('Map image','Map metadata'),asset.members):
            self.file_labels[field].set(member.name)
        self.tabs.select(self.pages[0])
        self.preview()
        return True

    def use_workspace_replay(self,workspace,asset):
        if self.closed or not self.replay.open_workspace(workspace,asset):
            return False
        self.tabs.select(self.pages[2])
        return True

    def has_map(self):
        return self.workspace_map is not None or {'Map image','Map metadata'} <= self.paths.keys()

    def preview(self):
        if self.pending or self.closed or not self.has_map(): return
        paths=dict(self.paths)
        workspace_map=self.workspace_map
        self.clear_preview()
        def work():
            if workspace_map:
                workspace, asset = workspace_map
                pgm, yaml = workspace.map_payload(asset)
                proposal = preview_map_pair(asset, pgm, yaml)
            else:
                pgm, yaml = map_bytes(paths)
                proposal = preview_pair(pgm, yaml)
            seed = None
            if self.live and SEED_FIELD in paths:
                from optimizer_input_campaign import MAX_SEED
                seed = bounded_file(paths[SEED_FIELD], MAX_SEED)
            return proposal, (pgm, yaml, seed) if self.live else None
        self.submit('geometry', 'Reading map geometry…', work, self.previewed)

    def previewed(self,result):
        self.proposal,self.blobs=result
        routes=self.proposal['routes']
        self.route_box.configure(values=[f'Route {i+1} · {r["length_m"]:.2f} m' for i,r in enumerate(routes)])
        self.route_box.set('')
        if len(routes)==1: self.route_box.current(0)
        self.draw()
        self.message.set('Select a route and driving direction. No job is saved.')

    def submit(self, op, message, work, complete):
        if self.closed or self.pending: return False
        self.pending=op
        if message: self.message.set(message)
        self.render()
        def run():
            try: self.events.put((op,complete,work(),None))
            except Exception as exc: self.events.put((op,complete,None,str(exc) or type(exc).__name__))
        threading.Thread(target=run,daemon=True,name='raceline-studio-'+op).start()
        return True

    def drain(self):
        if self.closed: return
        prior=self.workspace.workspace
        self.workspace.poll()
        if self.live and prior is not self.workspace.workspace: self.render()
        try:
            op,complete,result,error=self.events.get_nowait()
            self.pending=False
            if error is not None:
                if op in ('refresh','prepare',*ACTIONS): self.snapshot=None
                self.message.set(f'{op.title()}: {error}')
            else:
                complete(result)
            self.render()
        except queue.Empty:
            pass
        self.poll_id=self.root.after(60,self.drain)

    def route_changed(self,_=None):
        self.draw()
        self.render()

    def draw(self):
        c=self.canvas; c.delete('all')
        active=self.snapshot if self.live and self.snapshot else {}
        routes=self.proposal['routes'] if self.proposal else active.get('routes',[])
        i=self.route_box.current() if self.proposal else -1
        selected=(routes[i]['id'] if 0<=i<len(routes) else None) if self.proposal else active.get('selected_route_id')
        direction=DIRECTIONS.get(self.direction.get()) if self.proposal else active.get('direction')
        lines=route_projection(routes,c.winfo_width(),c.winfo_height())
        if not lines:
            c.create_text(12,12,anchor='nw',text='Route preview',fill='#acbac6'); return
        for ident,pts in lines:
            if len(pts)<2: continue
            active=ident==selected
            c.create_line(*(v for p in (*pts,pts[0]) for v in p),fill='#58dfbd' if active else '#abbac8',width=3 if active else 1)
            if active and direction:
                j=1 if direction=='clockwise' else -1
                c.create_line(*pts[0],*pts[j],fill='#ffd074',width=3,arrow='last')

    def attach_workspace(self):
        workspace=self.workspace.workspace
        if not self.live or self.catalog or not workspace or self.workspace.request is not None: return False
        # The backend repeats its own canonical path/private mode checks.
        if workspace.root.is_relative_to(ROOT) or ROOT.is_relative_to(workspace.root):
            self.message.set('Choose a project folder outside this Git checkout for optimizer files.')
            return False
        return self.submit('attach','Opening the workspace optimizer catalog…',
                           lambda:open_catalog(workspace=workspace),
                           lambda result:self.attached(result,(workspace.root,workspace.root_id)))

    def attach_path(self,path):
        if not self.live or self.catalog: return False
        return self.submit('attach','Opening the explicitly selected optimizer catalog…',
                           lambda:open_catalog(path),lambda result:self.attached(result,None))

    def attached(self,result,bound_workspace):
        self.catalog,self.snapshot=result
        self.bound_workspace=bound_workspace
        self.message.set('Catalog opened. No new optimizer job was started.')
        if self.view_mode=='tools': self.tabs.select(self.pages[1])

    def in_current_workspace(self):
        workspace=self.workspace.workspace
        return (self.bound_workspace is None or
                (self.workspace.request is None and workspace is not None
                 and (workspace.root,workspace.root_id)==self.bound_workspace))

    def refresh(self):
        if not self.live or not self.catalog: return False
        return self.submit('refresh','',self.catalog.status,self.set_snapshot)

    def set_snapshot(self,result):
        self.snapshot=result
        self.draw()

    def poll_catalog(self):
        if self.closed: return
        self.refresh()
        self.root.after(5000,self.poll_catalog)

    def can_prepare(self):
        return bool(self.live and not self.closed and not self.pending and self.catalog
                    and self.in_current_workspace() and self.snapshot
                    and self.snapshot.get('can_create') is True and self.proposal and self.blobs
                    and 0<=self.route_box.current()<len(self.proposal['routes'])
                    and self.direction.get() in DIRECTIONS)

    def prepare(self):
        if not self.live:
            self.message.set(BLOCKED)
            return False
        if not self.can_prepare(): return False
        route=self.proposal['routes'][self.route_box.current()]['id']
        direction=DIRECTIONS[self.direction.get()]
        catalog,revision,blobs=self.catalog,self.snapshot['id'],self.blobs
        return self.submit('prepare','Freezing the chosen map, route and seed…',
                           lambda:catalog.create(*blobs,expected_revision=revision,route_id=route,direction=direction),
                           self.prepared)

    def prepared(self,result):
        self.discard_draft(); self.set_snapshot(result)
        self.message.set('Inputs prepared. Press Start to run the optimizer.')
        if self.view_mode=='tools': self.tabs.select(self.pages[1])

    def can_action(self,name):
        return bool(self.live and not self.closed and not self.pending and self.catalog and self.snapshot
                    and name in ACTIONS and name in self.snapshot.get('actions',[])
                    and (name=='pause' or (self.in_current_workspace() and not self.paths
                                          and self.workspace_map is None)))

    def action(self,name):
        if not self.live:
            self.message.set(BLOCKED)
            return False
        if not self.can_action(name): return False
        catalog,revision=self.catalog,self.snapshot['id']
        return self.submit(name,f'{name.title()} requested for revision {revision[:8]}…',
                           lambda:catalog.action(name,expected_revision=revision),self.set_snapshot)

    @staticmethod
    def enabled(widget, enabled):
        widget.state(['!disabled'] if enabled else ['disabled'])

    def render(self):
        free=not self.pending
        for w in self.files.values(): self.enabled(w,free)
        self.enabled(self.discard,free and (bool(self.paths) or self.workspace_map is not None))
        self.enabled(self.preview_button,free and self.has_map())
        self.enabled(self.route_box,free and self.proposal is not None)
        self.enabled(self.dir_box,free and self.proposal is not None)
        self.enabled(self.prepare_button,self.can_prepare())
        for name,w in self.actions.items(): self.enabled(w,self.can_action(name))
        if self.live:
            self.enabled(self.clear_seed,free and SEED_FIELD in self.paths)
            self.enabled(self.attach_button,free and self.catalog is None and self.workspace.workspace is not None
                         and self.workspace.request is None)
            self.enabled(self.refresh_button,free and self.catalog is not None)
            self.run_status.set(status_text(self.snapshot) if self.catalog else 'No catalog opened.')
            home = f'Private runs and exports: {self.catalog.root}' if self.catalog else 'No catalog opened.'
            if not self.in_current_workspace(): home += ' · Reopen the bound Workspace before preparing or starting.'
            self.storage.set(home)

    def close(self):
        if self.pending in ('attach','prepare',*ACTIONS):
            self.message.set('An action is committing. Close again after its outcome appears. No Pause is requested.')
            return
        self.closed=True
        self.workspace.close()
        self.replay.close()
        if self.poll_id is not None: self.root.after_cancel(self.poll_id)
        self.root.destroy()


def open_display():
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog
    except ImportError as exc:
        raise RuntimeError(f'Tk is unavailable for {sys.executable}. On Ubuntu install the matching python3-tk package, or select a Tk-enabled Python.') from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f'Tk could not open a window: {exc}. Use a local desktop session or --status to check preview mode.') from exc
    return tk, ttk, filedialog, root


def load_preview_dependencies():
    try:
        import optimizer_map_routes
    except Exception as exc:
        raise RuntimeError(f'Cannot load map preview dependencies using {sys.executable}: {exc}. Create the environment in raceline_optimizer/README.md or set RACELINE_PYTHON.') from exc


def check_installation():
    print(f'Python: {sys.executable}')
    failed=False
    try:
        load_preview_dependencies()
    except Exception as exc:
        print(f'Preview imports: unavailable ({exc}).',file=sys.stderr)
        failed=True
    else:
        print('Preview imports: available (no solver loaded)')
    try:
        tk, _, _, root = open_display()
        try:
            root.withdraw()
            root.update_idletasks()
        finally:
            root.destroy()
    except Exception as exc:
        print(f'Graphical session: unavailable. {exc}',file=sys.stderr)
        failed=True
    else:
        print(f'Graphical session: Tk {tk.TkVersion} test window opened')
    return int(failed)


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true',help='Check preview imports and graphical session with no job or state')
    mode.add_argument('--status',action='store_true',help='Print fixed read-only capabilities without reading any catalog')
    mode.add_argument('--workspace-summary',metavar='FOLDER',help='List assets in an explicitly chosen Studio data folder (read-only)')
    mode.add_argument('--preview',action='store_true',help='Disable all optimizer state and job controls')
    mode.add_argument('--state-dir',type=Path,help='Explicitly open an existing private optimizer catalog outside this checkout')
    args=cli.parse_args(argv)
    if args.workspace_summary is not None:
        try:
            workspace=discover(Path.cwd()/args.workspace_summary)
        except (OSError,ValueError) as exc:
            print(f'Could not open workspace: {exc}',file=sys.stderr); return 1
        print(json.dumps({'mode':'workspace-inventory-only', 'assets':[a.display for a in workspace.assets],
                          'missing_folders':workspace.absent,'ignored_entries':workspace.ignored,
                          'incomplete_maps':workspace.incomplete_maps}, ensure_ascii=True))
        return 0
    if args.status:
        print(json.dumps(PreviewCatalog.status(),sort_keys=True)); return 0
    if args.check:
        return check_installation()
    root=None
    try:
        load_preview_dependencies()
        tk,ttk,filedialog,root=open_display()
        Window(root,tk,ttk,filedialog,live=not args.preview,state_dir=args.state_dir)
    except Exception as exc:
        if root is not None: root.destroy()
        print(f'Could not open Raceline Studio Preview: {exc}',file=sys.stderr)
        return 1
    root.mainloop()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
