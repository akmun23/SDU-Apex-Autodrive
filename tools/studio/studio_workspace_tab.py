"""Tk workspace selection; no filesystem or job activity during construction."""
from pathlib import Path
import queue
import threading

from studio_workspace import discover


def is_mcap(asset):
    return asset is not None and asset.zone == 'replays' and Path(asset.relative).suffix.lower() == '.mcap'


class WorkspaceTab:
    def __init__(self, parent, tk, ttk, picker, repo, on_map, on_replay, *, enable_optimizer=None):
        self.parent, self.picker, self.repo = parent, picker, repo
        self.on_map, self.on_replay = on_map, on_replay
        self.workspace = self.request = None
        self.path = None
        self.results = queue.Queue()
        self.closed = False
        hint = ('Choose a project folder to browse files or enable the optimizer. '
                'For a quick preview, open Map & setup.' if enable_optimizer else
                'Choose a project folder to browse files, or open Map preview directly.')
        ttk.Label(parent, text=hint, wraplength=680).pack(anchor='w')
        toolbar = ttk.Frame(parent)
        toolbar.pack(fill='x', pady=8)
        self.select = ttk.Button(toolbar, text='Choose folder...', style='Primary.TButton', command=self.choose)
        self.refresh = ttk.Button(toolbar, text='Refresh', command=self.rescan)
        self.select.pack(side='left', padx=(0, 5))
        self.refresh.pack(side='left')
        if enable_optimizer:
            self.optimizer_button = ttk.Button(toolbar, text='Enable optimizer', command=enable_optimizer)
            self.optimizer_button.pack(side='left', padx=(12, 0))

        self.location = tk.StringVar()
        ttk.Label(parent, textvariable=self.location, wraplength=680).pack(anchor='w')
        self.status = tk.StringVar(value='Project folders can contain maps/, replays/, racelines/, jobs/ and reports/.')
        ttk.Label(parent, textvariable=self.status, wraplength=680).pack(anchor='w')
        self.asset_panel = ttk.Frame(parent)
        self.choice = ttk.Combobox(self.asset_panel, state='readonly')
        self.choice.pack(fill='x', pady=(10, 4))
        self.choice.bind('<<ComboboxSelected>>', lambda _: self.show())
        self.detail = tk.StringVar()
        ttk.Label(self.asset_panel, textvariable=self.detail, wraplength=680).pack(anchor='w')
        self.open_button = ttk.Button(self.asset_panel, text='Open selected item', command=self.open_selected)
        self.open_button.pack(anchor='w', pady=(6, 0))
        self.show()

    def choose(self):
        if self.closed or self.request is not None:
            return
        path = self.picker.askdirectory(parent=self.parent, title='Choose a project folder',
                                        initialdir=self.path or self.repo.parent, mustexist=True)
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
        self.status.set('Reading project files…')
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
        if self.workspace is not None and self.workspace.assets:
            self.asset_panel.pack(fill='x')
        else:
            self.asset_panel.pack_forget()
        self.select.state(['disabled'] if self.request is not None else ['!disabled'])
        self.refresh.state(['!disabled'] if self.path is not None and self.request is None else ['disabled'])
        can_open = asset is not None and (asset.zone == 'maps' or is_mcap(asset))
        self.open_button.state(['!disabled'] if can_open else ['disabled'])
        label = 'Open selected item'
        detail = ''
        if asset:
            nbytes = sum(member.size for member in asset.members)
            detail = f'{nbytes:,} bytes'
            if asset.zone == 'maps':
                label = 'Preview map'
            elif is_mcap(asset):
                label = 'Open recording'
            elif asset.zone == 'replays':
                detail += ' · Open this SQLite file from the Bag replay file picker.'
        self.open_button.configure(text=label)
        self.detail.set(detail)

    def open_selected(self):
        asset = self.current()
        if self.closed or asset is None:
            return
        if asset.zone == 'maps' and not self.on_map(self.workspace, asset):
            self.status.set('A route preview is busy. Open this map again when it finishes.')
        elif is_mcap(asset) and not self.on_replay(self.workspace, asset):
            self.status.set('Bag replay is busy. Wait or cancel the import, then retry.')

    def close(self):
        self.closed = True
        self.request = None
