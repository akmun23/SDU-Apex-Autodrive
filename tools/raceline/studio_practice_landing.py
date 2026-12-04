"""Straight-through Practice UI. This layer has no process or recording discovery.

It receives test fixtures explicitly. A qualified runtime, including its
same-run evidence verifier, must be wired independently before a real run
or result can be shown here. A file path is never enough to attach a result.
"""
from dataclasses import dataclass
import math
import re

from optimizer_bags import Recording


REFERENCE_SHA256 = '7e0e2db10544ac90290ed09d10423b263756e04db46028dfd793a65355fcfe09'
WITNESS_SHA256 = 'cdf2b7054f0252563cef8cc8e7d1419867d3b3be804fc684dd42c6b33edfb031'
UNAVAILABLE = 'Unity-start er ikke tilsluttet i denne version. Det isolerede simulatormiljø skal først verificeres.'


def style_native(root, ttk):
    if not hasattr(root, 'tk'):
        return  # Tk widgets mocked in boundary tests.
    style = ttk.Style(root)
    if 'clam' in style.theme_names():
        style.theme_use('clam')
    ink, sea, base, card = '#102c39', '#126a70', '#f4f8fa', '#e3eff2'
    style.configure('.', background=base, foreground=ink)
    style.configure('TNotebook.Tab', padding=(12, 7))
    style.configure('PracticeOnly.TNotebook', borderwidth=0)
    style.layout('PracticeOnly.TNotebook.Tab', [])
    style.configure('Practice.Title.TLabel', background=base, foreground=ink, font=('TkDefaultFont', 27, 'bold'))
    style.configure('Practice.Kicker.TLabel', background=base, foreground=sea, font=('TkDefaultFont', 10, 'bold'))
    style.configure('Practice.Status.TLabel', background=base, foreground=ink, font=('TkDefaultFont', 11, 'bold'))
    style.configure('Practice.Card.TFrame', background=card)
    style.configure('Practice.Card.TLabel', background=card, foreground=ink)
    style.configure('Practice.Primary.TButton', padding=(19, 9), background=sea, foreground='white',
                    font=('TkDefaultFont', 12, 'bold'))
    style.map('Practice.Primary.TButton', background=[('disabled', card)], foreground=[('disabled', '#415d69')])
    root.configure(background=base)


def valid_session_id(run_id):
    return type(run_id) is str and re.fullmatch(r'[0-9a-f]{32}', run_id) is not None


@dataclass(frozen=True, slots=True)
class FixtureResult:
    """Explicit widget fixture only, never a production admission token."""
    run_id: str
    reference_sha256: str
    witness_sha256: str
    laps_seconds: tuple[float, ...]
    recording: Recording

    def matches(self, run_id):
        return (valid_session_id(run_id) and self.run_id == run_id
                and self.reference_sha256 == REFERENCE_SHA256 and self.witness_sha256 == WITNESS_SHA256
                and type(self.laps_seconds) is tuple and len(self.laps_seconds) == 5
                and all(type(value) is float and math.isfinite(value) and 0 < value < 60
                        for value in self.laps_seconds)
                and type(self.recording) is Recording and self.recording.count > 0)


class PracticeLanding:
    def __init__(self, parent, tk, ttk, open_recording, clear_recording, *, fixture=False):
        self.open_recording, self.clear_recording = open_recording, clear_recording
        self.fixture = fixture is True
        self.active_id = self.result = None
        self.phase = 'blocked'
        self.info = tk.StringVar(value=UNAVAILABLE)
        self.summary = tk.StringVar()
        ttk.Label(parent, text='UNITY  /  PRACTICE', style='Practice.Kicker.TLabel').pack(anchor='w', pady=(10, 4))
        ttk.Label(parent, text='Kør Practice', style='Practice.Title.TLabel').pack(anchor='w', pady=(0, 7))
        ttk.Label(parent, text='Test den godkendte raceline, og se optagelsen fra samme kørsel.',
                  wraplength=600).pack(anchor='w', pady=(0, 19))
        card = ttk.Frame(parent, style='Practice.Card.TFrame', padding=(16, 13))
        card.pack(fill='x', pady=(0, 20))
        ttk.Label(card, text='Practice · med uret', style='Practice.Card.TLabel',
                  font=('TkDefaultFont', 12, 'bold')).pack(anchor='w')
        ttk.Label(card, text='Godkendt reference: 4,800 s i kildemodellen. Ikke en Unity-tid.',
                  style='Practice.Card.TLabel', wraplength=575).pack(anchor='w', pady=(4, 0))
        buttons = ttk.Frame(parent); buttons.pack(fill='x')
        self.start = ttk.Button(buttons, text='Start Practice', style='Practice.Primary.TButton')
        self.start.state(['disabled'])  # No runtime provider or arbitrary fallback.
        self.start.pack(side='left')
        self.see = ttk.Button(buttons, text='Se optagelse', command=self.replay)
        self.see.state(['disabled'])
        self.see_visible = False
        ttk.Label(parent, textvariable=self.info, style='Practice.Status.TLabel',
                  wraplength=600).pack(anchor='w', pady=(13, 3))
        ttk.Label(parent, textvariable=self.summary, wraplength=600).pack(anchor='w')

    def _clear(self):
        if self.result is not None:
            self.clear_recording(self.result.recording)
        self.result = None
        self.summary.set('')
        if self.see_visible:
            self.see.pack_forget(); self.see_visible = False
        self.see.state(['disabled'])

    def fixture_begin(self, run_id):
        if not self.fixture or not valid_session_id(run_id):
            return False
        self._clear()
        self.active_id, self.phase = run_id, 'running'
        self.info.set('TESTDATA · simuleret status: kørsel i gang. Ingen Unity-proces startet.')
        return True

    def fixture_fail(self, run_id):
        if not self.fixture or self.phase != 'running' or self.active_id != run_id:
            return False
        self._clear()
        self.phase = 'failed'
        self.info.set('TESTDATA · simuleret fejl: ingen omgangstid eller optagelse for denne kørsel.')
        return True

    def fixture_finish(self, result):
        if (not self.fixture or self.phase != 'running' or type(result) is not FixtureResult
                or not result.matches(self.active_id)):
            return False
        self._clear()
        self.result, self.phase = result, 'complete'
        self.info.set('TESTDATA · dette er ikke en Unity-kørsel.')
        mean = sum(result.laps_seconds) / len(result.laps_seconds)
        times = ' · '.join(f'{value:.3f}'.replace('.', ',') for value in result.laps_seconds)
        self.summary.set(f'5 syntetiske omgange · gennemsnit {mean:.3f} s\n{times} s'.replace('.', ','))
        self.see.pack(side='left', padx=(9, 0)); self.see_visible = True
        self.see.state(['!disabled'])
        return True

    def replay(self):
        if not self.fixture or self.phase != 'complete' or self.result is None:
            return False
        if self.open_recording(self.result.recording, self.result.run_id):
            return True
        self.info.set('TESTDATA · optagelsen kunne ikke åbnes. Afslut en eventuel manuel import, og prøv igen.')
        return False
