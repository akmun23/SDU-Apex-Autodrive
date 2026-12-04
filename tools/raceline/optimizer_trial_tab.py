"""Read-only native Unity preparation and result viewer. No executable integration."""
from pathlib import Path

from optimizer_trial_preview import (ANALYSIS, DEFAULT_CONFIG, PROFILE_NOTES, TIMING,
                                     WEIGHTS, PreviewError, practice_reference,
                                     preview_cases, read_config, read_trial)


class TrialTab:
    def __init__(self,parent,tk,ttk,picker,root):
        self.parent,self.picker,self.root=parent,picker,root
        self.config=None; self.manifest=None; self.report=None; self.reference=None
        ttk.Label(parent,text='Practice Unity trials',font=('TkDefaultFont',16,'bold')).pack(anchor='w')
        ttk.Label(parent,text='Offline preview only. Starting Unity, ROS, recording or sweep runs is not connected.',
                  wraplength=620).pack(anchor='w',pady=(0,8))
        tabs=ttk.Notebook(parent); tabs.pack(fill='both',expand=True)
        setup=ttk.Frame(tabs,padding=8); result=ttk.Frame(tabs,padding=8)
        tabs.add(setup,text='Prepare & sweep'); tabs.add(result,text='Saved report')

        refbar=ttk.Frame(setup); refbar.pack(fill='x')
        self.practice=ttk.Button(refbar,text='Use bundled Practice line',command=self.choose_practice)
        self.practice.pack(side='left',padx=(0,4))
        self.config_default=ttk.Button(refbar,text='Use repo MPC defaults',command=lambda:self.set_config(root/DEFAULT_CONFIG))
        self.config_default.pack(side='left',padx=(0,4))
        self.config_browse=ttk.Button(refbar,text='Open MPC YAML…',command=self.choose_config)
        self.config_browse.pack(side='left')
        self.inputs_label=tk.StringVar()
        ttk.Label(setup,textvariable=self.inputs_label,wraplength=620).pack(anchor='w')
        self.profile=tk.StringVar(value=TIMING)
        self.mode=ttk.Combobox(setup,state='readonly',textvariable=self.profile,values=(TIMING,ANALYSIS),width=36)
        self.mode.pack(anchor='w',pady=(7,0))
        self.profile_help=tk.StringVar(value=PROFILE_NOTES[TIMING])
        ttk.Label(setup,textvariable=self.profile_help,wraplength=620).pack(anchor='w')
        ttk.Label(setup,text='Optional axes: up to eight comma-separated values each. Equal effective float32 weights count once.',
                  wraplength=620).pack(anchor='w',pady=(6,0))
        self.weights=[]; self.values=[]; self.base_weights=[]
        for name in ('weight_e_y','weight_e_psi'):
            row=ttk.Frame(setup); row.pack(fill='x',pady=2)
            weight=tk.StringVar(value=name); values=tk.StringVar()
            ttk.Combobox(row,state='readonly',textvariable=weight,values=WEIGHTS,width=24).pack(side='left',padx=(0,6))
            baseline=tk.StringVar()
            ttk.Label(row,textvariable=baseline,width=16).pack(side='left')
            ttk.Entry(row,textvariable=values,width=23).pack(side='left',fill='x',expand=True)
            self.weights.append(weight); self.values.append(values); self.base_weights.append(baseline)
        self.preview_button=ttk.Button(setup,text='Preview cases (no changes)',command=self.build)
        self.preview_button.pack(anchor='w',pady=3)
        table=ttk.Frame(setup); table.pack(fill='x')
        self.cases=ttk.Treeview(table,columns=('case','a','b'),show='headings',height=5)
        for key,label,width in [('case','Preview case',125),('a','Weight A',180),('b','Weight B',180)]:
            self.cases.heading(key,text=label); self.cases.column(key,width=width)
        scroll=ttk.Scrollbar(table,orient='vertical',command=self.cases.yview)
        scroll.pack(side='right',fill='y'); self.cases.configure(yscrollcommand=scroll.set)
        self.cases.pack(fill='x')
        self.plan_status=tk.StringVar()
        ttk.Label(setup,textvariable=self.plan_status,wraplength=620).pack(anchor='w',pady=(4,0))
        for var in (self.profile,*self.weights,*self.values):
            var.trace_add('write',lambda *_: self.invalidate())
        self.invalidate()

        pair=ttk.Frame(result); pair.pack(fill='x')
        self.manifest_button=ttk.Button(pair,text='Open run manifest…',
            command=lambda:self.choose_report_input('manifest','Choose run_manifest.json'))
        self.manifest_button.pack(side='left',padx=(0,4))
        self.report_button=ttk.Button(pair,text='Open saved report…',
            command=lambda:self.choose_report_input('report','Choose exported report.json'))
        self.report_button.pack(side='left',padx=(0,4))
        self.read_button=ttk.Button(pair,text='Read observations',command=self.view_report)
        self.read_button.pack(side='left')
        self.report_inputs=tk.StringVar()
        ttk.Label(result,textvariable=self.report_inputs,wraplength=620).pack(anchor='w')
        self.result_status=tk.StringVar()
        ttk.Label(result,textvariable=self.result_status,wraplength=620).pack(anchor='w',pady=(6,3))
        laps_frame=ttk.Frame(result); laps_frame.pack(fill='x')
        self.laps=ttk.Treeview(laps_frame,columns=('lap','seconds'),show='headings',height=9)
        self.laps.heading('lap',text='Reported completion #'); self.laps.column('lap',width=210)
        self.laps.heading('seconds',text='Reported time (s)'); self.laps.column('seconds',width=210)
        scroll=ttk.Scrollbar(laps_frame,orient='vertical',command=self.laps.yview)
        scroll.pack(side='right',fill='y'); self.laps.configure(yscrollcommand=scroll.set)
        self.laps.pack(fill='x')
        self.clear_report_output()

    @staticmethod
    def enabled(widget, enabled):
        widget.state(['!disabled'] if enabled else ['disabled'])

    @staticmethod
    def empty(table):
        for row in table.get_children():
            table.delete(row)

    def invalidate(self):
        self.empty(self.cases)
        self.profile_help.set(PROFILE_NOTES.get(self.profile.get(),'Choose a supported profile.'))
        ref=f'Practice reference {self.reference[:12]}…' if self.reference else 'No Practice reference selected'
        cfg=f'MPC weights only: {self.config[0].name} ({self.config[2][:12]}…)' if self.config else 'No MPC parameters selected'
        self.inputs_label.set(ref+' · '+cfg)
        for key,label in zip(self.weights,self.base_weights):
            value=self.config[1].get(key.get()) if self.config else None
            label.set(f'Base: {value:.9g}' if value is not None else 'Base: —')
        self.plan_status.set('Choose a reference and config, then preview.' if not (self.reference and self.config)
                             else 'Only the shown weights are read; this does not validate or apply the YAML.')
        self.enabled(self.preview_button,bool(self.reference and self.config))

    def choose_practice(self):
        self.reference=None
        try:
            self.reference=practice_reference(self.root)
        except PreviewError as exc:
            self.invalidate(); self.plan_status.set(str(exc)); return
        self.invalidate()

    def choose_config(self):
        p=self.picker.askopenfilename(parent=self.parent,title='Open YAML to extract MPC weights',
                                      filetypes=[('ROS parameter YAML','*.yaml *.yml')])
        if p:
            self.set_config(Path(p))

    def set_config(self,path):
        self.config=None
        try:
            weights,digest=read_config(path)
            self.config=(path,weights,digest)
        except PreviewError as exc:
            self.invalidate(); self.plan_status.set(str(exc)); return
        self.invalidate()

    def build(self):
        self.invalidate()
        if not (self.reference and self.config): return
        path,base,digest=self.config
        try:
            if (practice_reference(self.root)!=self.reference or read_config(path)[1]!=digest):
                raise PreviewError('Reference or config changed. Select the inputs again.')
            if self.profile.get() not in PROFILE_NOTES:
                raise PreviewError('Choose a supported timing or analysis profile.')
            names,cases=preview_cases(base,[(w.get(),v.get()) for w,v in zip(self.weights,self.values)])
        except PreviewError as exc:
            self.plan_status.set(str(exc)); return
        for key,label in zip(('a','b'),(*names,*['Unused']*(2-len(names)))):
            self.cases.heading(key,text=label)
        for i,case in enumerate(cases):
            self.cases.insert('','end',values=('Baseline' if not i else f'Variant {i}',
                              *(f'{v:.9g}' for v in case),*['—']*(2-len(case))))
        self.plan_status.set(f'{len(cases)} effective case(s) including baseline, after float32 rounding. Nothing ran or changed.')

    def clear_report_output(self):
        self.empty(self.laps)
        self.report_inputs.set(f'Manifest: {self.manifest.name if self.manifest else "not selected"} · '
                               f'Report: {self.report.name if self.report else "not selected"}')
        self.result_status.set('Imported summaries are observations, not validation. No bag is opened here.')
        self.enabled(self.read_button,bool(self.manifest and self.report))

    def choose_report_input(self,kind,title):
        path=self.picker.askopenfilename(parent=self.parent,title=title,filetypes=[('JSON summary','*.json')])
        if path:
            setattr(self,kind,Path(path)); self.clear_report_output()

    def view_report(self):
        self.clear_report_output()
        if not (self.manifest and self.report): return
        try:
            view=read_trial(self.report,self.manifest)
        except PreviewError as exc:
            self.result_status.set(str(exc)); return
        gate='Gate timing not reported.' if view.gate_p95_ms is None else (
            f'Publication gate P95 {view.gate_p95_ms:.2f} ms, max {view.gate_max_ms:.2f} ms, '
            f'{view.gate_misses} at/over reported budget.')
        self.result_status.set(f'Imported only · manifest {view.run_id} · matching Practice line hash, '
                               f'run identity and raw bag not verified. {view.published}/{view.cycles} '
                               f'reported publications. {gate} Cutoff: {view.cutoff or "not reported"}. '
                               'Laps are reported in order, not scored here.')
        for i,lap in enumerate(view.lap_times_s,1):
            self.laps.insert('','end',values=(i,f'{lap:.4f}'))
