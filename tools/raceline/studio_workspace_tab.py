"""Tk workspace selection; no filesystem or job activity during construction."""
from pathlib import Path
import queue
import threading

from studio_workspace import DEFAULT_DIR, discover


def is_mcap(asset):
    return asset is not None and asset.zone == 'replays' and Path(asset.relative).suffix.lower() == '.mcap'


class WorkspaceTab:
    def __init__(self, parent, tk, ttk, picker, repo, on_map, on_replay):
        self.parent, self.picker, self.repo = parent, picker, repo
        self.on_map, self.on_replay = on_map, on_replay
        self.workspace = self.request = None
        self.path = None
        self.results = queue.Queue()
        self.closed = False
        ttk.Label(parent, text='Studio workspace', font=('TkDefaultFont', 17, 'bold')).pack(anchor='w')
        ttk.Label(parent, text='One local folder for maps, racelines, job history, replays and reports. '
                  'Opening this browser reads filenames only. It never creates folders or starts jobs.', wraplength=680).pack(anchor='w')
        toolbar = ttk.Frame(parent); toolbar.pack(fill='x', pady=8)
        self.default = ttk.Button(toolbar, text='Use repo workspace', command=lambda: self.scan(repo / DEFAULT_DIR))
        self.select = ttk.Button(toolbar, text='Choose workspace…', command=self.choose)
        self.refresh = ttk.Button(toolbar, text='Refresh', command=self.rescan)
        for button in (self.default, self.select, self.refresh):
            button.pack(side='left', padx=(0, 5))
        self.location = tk.StringVar(value=f'Default: {repo / DEFAULT_DIR}')
        ttk.Label(parent, textvariable=self.location, wraplength=680).pack(anchor='w')
        self.choice = ttk.Combobox(parent, state='readonly')
        self.choice.pack(fill='x', pady=6)
        self.choice.bind('<<ComboboxSelected>>', lambda _: self.show())
        self.detail = tk.StringVar()
        ttk.Label(parent, textvariable=self.detail, wraplength=680).pack(anchor='w')
        self.open_map = ttk.Button(parent, text='Open map in Map preview', command=self.preview)
        self.open_map.pack(anchor='w', pady=5)
        self.open_replay = ttk.Button(parent, text='Open MCAP in Bag replay', command=self.replay)
        self.open_replay.pack(anchor='w')
        self.status = tk.StringVar(value='No workspace opened. Choose an existing folder.')
        ttk.Label(parent, textvariable=self.status, wraplength=680).pack(anchor='w')
        ttk.Label(parent, text='Folders: maps/ · racelines/accepted/ · racelines/candidates/ · jobs/ · replays/ · reports/',
                  wraplength=680).pack(anchor='w', pady=6)
        self.show()

    def choose(self):
        if self.closed or self.request is not None:
            return
        path = self.picker.askdirectory(parent=self.parent, title='Open a Studio workspace', mustexist=True)
        if path:
            self.scan(Path(path))

    def rescan(self):
        if self.path is not None:
            self.scan(self.path)

    def scan(self, path):
        if self.closed or self.request is not None:
            return
        self.path, self.workspace, self.request = path, None, object()
        token = self.request
        self.choice.configure(values=())
        self.choice.set('')
        self.location.set(str(path))
        self.status.set('Reading names and file metadata in the six workspace folders…')
        self.show()

        def run():
            try:
                self.results.put((token, discover(path), None))
            except Exception as exc:
                self.results.put((token, None, str(exc) or type(exc).__name__))

        threading.Thread(target=run, daemon=True, name='studio-workspace-index').start()

    def poll(self):
        if self.closed or self.request is None:
            return
        try:
            token, workspace, error = self.results.get_nowait()
        except queue.Empty:
            return
        if token is not self.request:
            return
        self.request, self.workspace = None, workspace
        if error is not None:
            self.status.set('Workspace could not be opened: ' + error)
        else:
            self.choice.configure(values=tuple(a.display for a in workspace.assets))
            if workspace.assets:
                self.choice.current(0)
            details = [f'{len(workspace.assets)} listed assets.']
            if workspace.absent:
                details.append('Missing folders: ' + ', '.join(workspace.absent) + '.')
            if workspace.incomplete_maps:
                names = ', '.join(workspace.incomplete_maps[:3])
                details.append(f'{len(workspace.incomplete_maps)} incomplete or ambiguous map pairs ({names}).')
            if workspace.ignored:
                details.append(f'{workspace.ignored} unsupported or non-regular entries ignored.')
            self.status.set(' '.join(details))
        self.show()

    def current(self):
        index = self.choice.current()
        if self.workspace is not None and 0 <= index < len(self.workspace.assets):
            return self.workspace.assets[index]
        return None

    def show(self):
        asset = self.current()
        self.default.state(['disabled'] if self.request is not None else ['!disabled'])
        self.select.state(['disabled'] if self.request is not None else ['!disabled'])
        self.refresh.state(['!disabled'] if self.path is not None and self.request is None else ['disabled'])
        self.open_map.state(['!disabled'] if asset and asset.zone == 'maps' else ['disabled'])
        self.open_replay.state(['!disabled'] if is_mcap(asset) else ['disabled'])
        if asset:
            nbytes = sum(f.size for f in asset.members)
            if asset.zone == 'maps':
                note = 'Select Open map to inspect route geometry.'
            elif is_mcap(asset):
                note = 'Open this finalized recording in Bag replay; playback does not start automatically.'
            elif asset.zone == 'replays':
                note = 'Use the file picker in Bag replay to open a finalized SQLite recording.'
            else:
                note = 'Inventory only. Folder and filename do not verify acceptance, execution or results.'
            self.detail.set(f'{asset.display} · {nbytes:,} bytes. {note}')
        else:
            self.detail.set('No asset selected.')

    def preview(self):
        a = self.current()
        if not self.closed and a and a.zone == 'maps':
            if not self.on_map(self.workspace, a):
                self.status.set('A route preview is busy. Open this map again when it finishes.')

    def replay(self):
        asset = self.current()
        if not self.closed and is_mcap(asset):
            if not self.on_replay(self.workspace, asset):
                self.status.set('Bag replay is busy. Wait or cancel the import, then retry.')

    def close(self):
        self.closed = True
        self.request = None
