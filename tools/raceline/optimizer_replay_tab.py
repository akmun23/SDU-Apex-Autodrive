"""Native, read-only recorded-data tab. Never starts or controls ROS."""
from pathlib import Path
import math
import queue
import threading
import time

from optimizer_bags import BagError,read_bag
from studio_workspace import WorkspaceError, replay_mcap
from optimizer_reference_overlay import ReferenceError, bounded_xy, compare_samples, read_raceline


def exact_offset(duration_ns,fraction):
    # The slider is normalized, but conversion/clamping is integer arithmetic.
    # This preserves exact endpoints even once the span exceeds 2**53 ns.
    progress=float(fraction)
    if not math.isfinite(progress): raise ValueError('Nonfinite playhead.')
    if progress<=0: return 0
    if progress>=1: return duration_ns
    n,d=progress.as_integer_ratio()
    return (duration_ns*n+d//2)//d


def relative_value(low,high,value):
    """Finite ratio in [0,1], even across both signs of maximum double."""
    if not all(map(math.isfinite,(low,high,value))) or low>high: return None
    if low==high: return 0.5
    scale=max(abs(low),abs(high))
    a,b=low/scale,high/scale
    if b<=a: return None
    # Clamp outside points before dividing by the scale.
    value=min(high,max(low,value))
    return min(1.,max(0.,(value/scale-a)/(b-a)))


def normalized_span(low,high):
    """Represent a positive span as (exponent, mantissa) without overflowing."""
    if low==high: return None
    scale=max(abs(low),abs(high))
    mantissa,exponent=math.frexp(scale)
    m,e=math.frexp((high/scale-low/scale)*mantissa)
    return (exponent+e,m) if m>0 else None


def fit_view(bounds,width,height,pad=13):
    """Project two metric axes into bounded pixels without changing aspect ratio."""
    if (len(bounds)!=4 or not all(map(math.isfinite,(*bounds,width,height,pad)))
            or pad<0 or width<=2*pad or height<=2*pad):
        return None
    xlo,xhi,ylo,yhi=bounds
    if xlo>xhi or ylo>yhi: return None
    xs,ys=normalized_span(xlo,xhi),normalized_span(ylo,yhi)
    largest=max((v for v in (xs,ys) if v is not None),default=None)
    def ratio(denominator,span):
        return math.ldexp(span[1]/denominator[1],span[0]-denominator[0]) if span else 0.
    rx,ry=(ratio(largest,xs),ratio(largest,ys)) if largest else (0.,0.)
    extent=min((limit/r for limit,r in ((width-2*pad,rx),(height-2*pad,ry)) if r>0),default=0.)
    w,h=extent*rx,extent*ry
    def point(xy):
        x,y=relative_value(xlo,xhi,xy[0]),relative_value(ylo,yhi,xy[1])
        if x is None or y is None: return None
        px,py=width/2+(x-.5)*w,height/2-(y-.5)*h
        if not math.isfinite(px) or not math.isfinite(py): return None
        return px,py
    return point


class ReplayTab:
    def __init__(self,parent,tk,ttk,picker):
        self.parent,self.tk,self.ttk,self.picker=parent,tk,ttk,picker
        self.result=queue.Queue(); self.job=None; self.cancel=None; self.bag=None; self.keymap={}
        self.playing=False; self.clock_ns=None; self.position_ns=0; self.closed=False; self.poll_id=None
        self.trajectory=[]; self.bounds={}; self.compare_bounds={}; self.canvas= None
        self.reference=None; self.comparison=None; self.topic_identity=None; self.selection_version=0
        self.job_kind=None
        ttk.Label(parent,text='Recorded telemetry',font=('TkDefaultFont',16,'bold')).pack(anchor='w')
        bar=ttk.Frame(parent); bar.pack(fill='x',pady=4)
        self.file=ttk.Button(bar,text='Open bag file…',command=self.open_file)
        self.directory=ttk.Button(bar,text='Open ROS 2 bag folder…',command=self.open_directory)
        self.stop=ttk.Button(bar,text='Cancel task',command=self.cancel_import)
        for w in (self.file,self.directory,self.stop): w.pack(side='left',padx=(0,4))
        self.info=tk.StringVar(value='No recording loaded. Playback only moves a local cursor.')
        ttk.Label(parent,textvariable=self.info,wraplength=620).pack(anchor='w')
        list_block=ttk.Frame(parent); list_block.pack(fill='x',pady=(4,0))
        self.topics=ttk.Treeview(list_block,columns=('topic','type','total','decoded','invalid','unknown','capped'),show='headings',selectmode='browse',height=5)
        for name,label,width in [('topic','Topic',155),('type','ROS type',130),('total','Messages',65),
                                 ('decoded','Decoded',55),('invalid','Invalid',53),
                                 ('unknown','Unsupported',75),('capped','Capped',50)]:
            self.topics.heading(name,text=label); self.topics.column(name,width=width,minwidth=min(width,60))
        scroll=ttk.Scrollbar(list_block,orient='vertical',command=self.topics.yview)
        scroll.pack(side='right',fill='y'); self.topics.configure(yscrollcommand=scroll.set)
        self.topics.pack(fill='x',expand=True); self.topics.bind('<<TreeviewSelect>>',lambda _:self.select_topic())
        self.plot=tk.StringVar(value='Trajectory')
        chooser=ttk.Combobox(parent,state='readonly',textvariable=self.plot,
                            values=('Trajectory','Recorded value vs time'))
        chooser.pack(anchor='w',pady=(4,0)); chooser.bind('<<ComboboxSelected>>',lambda _:self.render())
        overlay=ttk.Frame(parent); overlay.pack(fill='x',pady=(4,0))
        self.reference_file=ttk.Button(overlay,text='Open raceline CSV…',command=self.open_reference)
        self.clear_reference_button=ttk.Button(overlay,text='Clear',command=self.clear_reference)
        self.frame=tk.StringVar()
        self.frame_choice=ttk.Combobox(overlay,state='readonly',textvariable=self.frame,width=14)
        self.frame_choice.bind('<<ComboboxSelected>>',lambda _:self.change_frame())
        self.confirm_frame=ttk.Button(overlay,text='Confirm same frame',command=self.compare)
        self.worst=ttk.Button(overlay,text='Seek to worst',command=self.seek_worst)
        for w in (self.reference_file,self.clear_reference_button,self.frame_choice,self.confirm_frame,self.worst):
            w.pack(side='left',padx=(0,4))
        self.reference_status=tk.StringVar(value='Optional: open the raceline CSV to compare recorded pose with its path.')
        self.overlay_info=ttk.Label(parent,textvariable=self.reference_status,wraplength=620)
        self.overlay_info.pack(anchor='w')
        self.canvas=tk.Canvas(parent,height=86,bg='#132434',highlightthickness=0)
        self.canvas.pack(fill='both',expand=True,pady=4); self.canvas.bind('<Configure>',lambda _:self.render())
        ctrl=ttk.Frame(parent); ctrl.pack(fill='x')
        self.play=ttk.Button(ctrl,text='Play',command=self.toggle)
        self.play.pack(side='left',padx=(0,4)); self.elapsed=tk.StringVar(value='0.000 / 0.000 s')
        ttk.Label(ctrl,textvariable=self.elapsed).pack(side='left',padx=(0,4))
        self.slider_value=tk.DoubleVar(value=0.0)
        self.slider=ttk.Scale(ctrl,from_=0,to=1,variable=self.slider_value,command=self.seek); self.slider.pack(side='left',fill='x',expand=True)
        self.slider.bind('<Left>',lambda e:self.jog(-250_000_000)); self.slider.bind('<Right>',lambda e:self.jog(250_000_000))
        self.detail=tk.StringVar(value='Select a topic to inspect its latest sample.')
        ttk.Label(parent,textvariable=self.detail,wraplength=620).pack(anchor='w')
        self.note=tk.StringVar()
        ttk.Label(parent,textvariable=self.note,wraplength=620).pack(anchor='w',pady=(2,0))
        self.enable(); self.poll()

    @staticmethod
    def enabled(w,yes): w.state(['!disabled'] if yes else ['disabled'])

    def enable(self):
        free=self.job is None
        for w in (self.file,self.directory,self.reference_file): self.enabled(w,free)
        self.enabled(self.stop,not free)
        self.enabled(self.clear_reference_button,free and self.reference is not None)
        frames=self.frame_options()
        self.enabled(self.frame_choice,free and self.reference is not None and bool(frames))
        self.enabled(self.confirm_frame,free and self.reference is not None and self.frame.get() in frames)
        self.enabled(self.worst,self.comparison is not None and self.comparison[1].worst_ns is not None)
        for w in (self.play,self.slider): self.enabled(w,self.bag is not None and self.bag.end_ns>self.bag.start_ns)

    def open_file(self):
        p=self.picker.askopenfilename(parent=self.parent,title='Open a recording',filetypes=[('Bag recordings','*.mcap *.db3')])
        if p: self.open(Path(p))

    def open_directory(self):
        p=self.picker.askdirectory(parent=self.parent,title='Open an existing ROS 2 bag folder',mustexist=True)
        if p: self.open(Path(p))

    def open(self,path):
        return self.launch_job('bag',f'Importing {path.name}…',lambda stop:read_bag(path,stop))

    def open_workspace(self, workspace, asset):
        if asset.zone != 'replays' or Path(asset.relative).suffix.lower() != '.mcap':
            return False
        return self.launch_job('bag', f'Importing {asset.relative}…',
                               lambda stop: replay_mcap(workspace, asset, stop))

    def advanced_controls(self, show):
        # Keep pack order when toggling; hide individual controls instead of
        # rebuilding the verified replay model or asking for another path.
        widgets=(self.file,self.directory,self.stop,self.reference_file,self.clear_reference_button,
                 self.frame_choice,self.confirm_frame,self.worst)
        if show:
            for widget in widgets: widget.pack(side='left',padx=(0,4))
            self.overlay_info.configure(textvariable=self.reference_status)
        else:
            for widget in widgets: widget.pack_forget()
            self.overlay_info.configure(textvariable='',text='')

    def clear_decoded(self,recording):
        if self.bag is not recording:
            return False
        self.stop_playback()
        self.bag=None
        self.position_ns=0; self.sync_fraction()
        self.keymap.clear(); self.trajectory=[]; self.bounds={}
        self.topic_identity=None; self.reset_comparison()
        for item in self.topics.get_children(): self.topics.delete(item)
        self.info.set('No recording loaded.'); self.note.set('')
        self.select_topic(); self.enable()
        return True

    def open_decoded(self,recording):
        if self.closed or self.job is not None: return False
        self.show_bag(recording)
        self.enable()
        return True

    def open_reference(self):
        path=self.picker.askopenfilename(parent=self.parent,title='Open a raceline CSV',
                                        filetypes=[('SDU Apex raceline','*.csv')])
        if path and self.job is None:
            path=Path(path)
            self.reset_comparison()
            self.render()
            self.launch_job('reference',f'Importing {path.name}…',lambda stop:read_raceline(path,stop))

    def launch_job(self,kind,message,work):
        if self.closed or self.job is not None: return False
        self.cancel=threading.Event()
        self.stop_playback()
        task=object(); self.job=task; self.job_kind=kind
        status=self.info if kind=='bag' else self.reference_status
        status.set(message)
        cancel=self.cancel
        def reader():
            try: self.result.put((task,work(cancel.is_set),None))
            except (BagError,ReferenceError,WorkspaceError,OSError) as exc: self.result.put((task,None,str(exc)))
            except Exception:
                self.result.put((task,None,'Unexpected input or comparison error. No result loaded.'))
        threading.Thread(target=reader,daemon=True,name='replay-'+kind).start()
        self.enable()
        return True

    def cancel_import(self):
        if self.cancel:
            self.cancel.set()
            status=self.info if self.job_kind=='bag' else self.reference_status
            status.set('Cancelling replay task…')

    def frame_options(self):
        return tuple(sorted(frame for frame in self.bounds if 0<len(frame)<=80 and frame.isprintable()))

    def reset_comparison(self,reset_frame=True):
        self.selection_version+=1; self.comparison=None
        if reset_frame: self.frame.set('')
        self.frame_choice.configure(values=self.frame_options())
        if self.reference:
            if self.frame_options():
                hint='Select the same pose frame as the CSV (same axes, origin, meters and vehicle point), then confirm.'
            else:
                hint='Choose a recording and topic with a decoded, named pose frame.'
            self.reference_status.set(f'{self.reference.name} · {hint} CSV has no frame ID.')
        else:
            self.reference_status.set('Optional: open the raceline CSV to compare recorded pose with its path.')
        self.enable()

    def clear_reference(self):
        if self.job is not None: return
        self.reference=None
        self.reset_comparison()
        self.render()

    def change_frame(self):
        self.reset_comparison(reset_frame=False)
        self.render()

    def compare(self):
        if self.job is not None or not self.reference or self.frame.get() not in self.frame_options(): return
        topic=self.selected()
        if topic is None: return
        self.reset_comparison(reset_frame=False)
        version,reference,frame=self.selection_version,self.reference,self.frame.get()
        self.launch_job('compare','Measuring nearest path distance in the confirmed frame…',
                        lambda stop:(version,frame,compare_samples(reference,topic,frame,stop)))

    def accept_comparison(self,result):
        version,frame,report=result
        if version!=self.selection_version: return
        self.comparison=(frame,report)
        self.plot.set('Trajectory')
        tail=(f'{report.outside_bound} out of range; {report.hidden_at_same_time} hidden at duplicate times; '
              f'{self.selected().capped} capped messages on topic.')
        if report.used:
            metrics=(f'{report.used}/{report.in_frame} retained poses sampled · RMS {report.rms_m:.3f} m · '
                     f'P95 {report.p95_m:.3f} m · max {report.max_m:.3f} m')
        else:
            metrics='No retained poses eligible for comparison.'
        self.reference_status.set(f'{self.reference.name} · frame {frame!r} confirmed · nearest path: {metrics}. {tail}')
        self.render()

    def seek_worst(self):
        if self.comparison and self.comparison[1].worst_ns is not None:
            self.stop_playback()
            self.plot.set('Trajectory')
            self.seek_ns(self.comparison[1].worst_ns-self.bag.start_ns)
    @property
    def duration_ns(self):
        return self.bag.end_ns-self.bag.start_ns if self.bag else 0

    def stop_playback(self):
        self.playing=False
        self.clock_ns=None
        self.play.configure(text='Play')

    def sync_fraction(self):
        # Variable updates do not send a simulated scale-drag callback.
        self.slider_value.set(self.position_ns/self.duration_ns if self.duration_ns else 0.0)

    def poll(self):
        if self.closed: return
        try:
            self._poll_once()
        finally:
            # One bad paint must not drop imports and future ticks.
            if not self.closed: self.poll_id=self.parent.after(100,self.poll)

    def _poll_once(self):
        try:
            task,payload,error=self.result.get_nowait()
            if task==self.job:
                cancelled=self.cancel.is_set()
                kind=self.job_kind
                self.job=None; self.cancel=None; self.job_kind=None
                if cancelled or error is not None:
                    msg='Replay task cancelled.' if cancelled else error
                    if kind=='bag':
                        self.info.set(msg+(' Previous recording retained.' if self.bag else ''))
                    else:
                        self.reference_status.set(msg+(f' Reference retained: {self.reference.name}.' if self.reference else ''))
                elif kind=='bag':
                    self.show_bag(payload)
                elif kind=='reference':
                    self.reference=payload
                    self.reset_comparison()
                    self.render()
                else:
                    self.accept_comparison(payload)
                self.enable()
        except queue.Empty: pass
        if self.playing:
            now=time.monotonic_ns()
            self.position_ns=min(self.duration_ns,self.position_ns+max(0,now-self.clock_ns))
            self.clock_ns=now
            self.sync_fraction(); self.render()
            if self.position_ns==self.duration_ns: self.stop_playback()

    def show_bag(self,bag):
        # Clear the active playback clock before replacing any recording.
        # The single UI poll timer remains; it cannot advance a stopped playhead.
        self.stop_playback()
        self.bag=bag; self.position_ns=0; self.keymap.clear(); self.trajectory=[]; self.bounds={}
        self.topic_identity=None; self.reset_comparison()
        self.sync_fraction()
        for i in self.topics.get_children(): self.topics.delete(i)
        for i,(k,t) in enumerate(sorted(bag.topics.items())):
            ident=str(i); self.keymap[ident]=k
            self.topics.insert('','end',iid=ident,values=(t.name,t.type or t.encoding,t.count,
                t.decoded,t.invalid,t.unsupported,t.capped))
        self.info.set(f'{bag.kind} · {len(bag.paths)} file(s) · {len(bag.topics)} topic(s) · {bag.count:,} messages')
        names=', '.join(bag.paths[:3])+('…' if len(bag.paths)>3 else '')
        self.note.set(names+'\n'+' '.join(bag.notes))
        if self.keymap:
            ident=next((i for i,k in self.keymap.items() if bag.topics[k].entries),next(iter(self.keymap)))
            self.topics.selection_set(ident)
        self.select_topic()

    def selected(self):
        selection=self.topics.selection()
        return self.bag.topics.get(self.keymap.get(selection[0])) if self.bag and selection else None

    def select_topic(self):
        self.bounds={}; self.compare_bounds={}; self.trajectory=[]
        topic=self.selected()
        if topic:
            def extend(bounds,frame,x,y):
                if frame not in bounds: bounds[frame]=[x,x,y,y]
                else:
                    x1,x2,y1,y2=bounds[frame]
                    bounds[frame]=[min(x1,x),max(x2,x),min(y1,y),max(y2,y)]
            for s in topic.entries:
                if s.xy is None: continue
                extend(self.bounds,s.frame,*s.xy)
                if bounded_xy(s.xy): extend(self.compare_bounds,s.frame,*s.xy)
            # Bound actual drawing work without interpolating across a frame change.
            self.trajectory=topic.entries[::max(1,math.ceil(len(topic.entries)/700))]
        if topic is not self.topic_identity:
            self.topic_identity=topic
            self.reset_comparison()
        self.render()

    def toggle(self):
        if self.duration_ns<=0: return
        if self.playing:
            self.stop_playback(); return
        if self.position_ns>=self.duration_ns:
            self.position_ns=0; self.sync_fraction()
        self.clock_ns=time.monotonic_ns()
        self.playing=True; self.play.configure(text='Pause')

    def seek_ns(self,ns):
        self.position_ns=min(max(int(ns),0),self.duration_ns)
        if self.playing: self.clock_ns=time.monotonic_ns()
        self.sync_fraction(); self.render()

    def seek(self,v):
        self.seek_ns(exact_offset(self.duration_ns,v))

    def jog(self,delta_ns):
        self.seek_ns(self.position_ns+delta_ns)
        return 'break'

    def render(self):
        try:
            self._render()
        except (self.tk.TclError,ArithmeticError,ValueError):
            self.detail.set('Could not draw this sample. The recording and timeline are still available.')

    def _render(self):
        if self.canvas is None: return
        c=self.canvas; c.delete('all')
        self.elapsed.set(f'{self.position_ns/1e9:.3f} / {self.duration_ns/1e9:.3f} s')
        if not self.bag: return
        t=self.selected(); when=self.bag.start_ns+self.position_ns; s=t.before(when) if t else None
        schema=f'{t.type or "unknown type"} [{t.encoding or "unknown encoding"}]' if t else ''
        if s is None:
            self.detail.set((schema+' · ' if schema else '')+'No supported sample at this time.'); return
        age=(when-s.ns)/1e9
        msg=f'{schema} · sample age {age:.3f} s'
        if s.xy is not None: msg+=f' · x {s.xy[0]:.3f} m · y {s.xy[1]:.3f} m ({s.frame})'
        if s.value is not None: msg+=f' · {t.label}: {s.value:g} {t.units}'+(f' ({s.value_frame})' if s.value_frame else '')
        if self.plot.get()=='Recorded value vs time':
            self.detail.set(msg); self.draw_value(t,s,when)
            return
        reference=None; closest=None
        if self.comparison:
            if s.xy is not None and s.frame==self.comparison[0]:
                closest=self.reference.closest(s.xy)
                if closest is not None:
                    reference=self.reference
                    msg+=f' · nearest CSV path {closest[0]:.3f} m'
                else:
                    msg+=' · pose outside comparison range; overlay hidden'
            else:
                msg+=' · pose not in confirmed frame; overlay hidden'
        self.detail.set(msg)
        if s.xy is None or s.frame not in self.bounds: return
        bounds=self.bounds[s.frame]
        if reference:
            x1,x2,y1,y2=self.compare_bounds[s.frame]; a,b,d,e=reference.bounds
            bounds=(min(x1,a),max(x2,b),min(y1,d),max(y2,e))
        point=fit_view(bounds,c.winfo_width(),c.winfo_height())
        if point is None: return
        if reference:
            pixels=[point(p) for p in reference.plot_xy]
            if all(p is not None for p in pixels):
                c.create_line(*(x for pixel in pixels for x in pixel),fill='#8ca9ff',width=2,tags=('reference-polyline',))
            c.create_text(8,4,anchor='nw',text='Blue: reference · green: recorded · yellow: current',fill='#acbac6')
        for v in self.trajectory:
            if v.ns>when: break
            if v.xy is None or v.frame!=s.frame or (reference and not bounded_xy(v.xy)): continue
            pixel=point(v.xy)
            if pixel is None: continue
            x,y=pixel; c.create_oval(x-1,y-1,x+1,y+1,fill='#58dfbd',outline='')
        pixel=point(s.xy)
        if pixel is not None:
            if closest is not None:
                near=point(closest[1])
                if near is not None and near!=pixel:
                    c.create_line(*pixel,*near,fill='#ffd074',dash=(2,2))
            x,y=pixel; c.create_oval(x-3,y-3,x+3,y+3,fill='#ffd074',outline='')

    def draw_value(self,topic,s,when):
        c=self.canvas; width,height=c.winfo_width(),c.winfo_height()
        if s.value is None or width<60 or height<45 or self.duration_ns<=0: return
        vals=[v for v in self.trajectory if v.value is not None and math.isfinite(v.value)
              and v.value_frame==s.value_frame]
        if math.isfinite(s.value): vals.append(s)
        if not vals: return
        y1=min(v.value for v in vals); y2=max(v.value for v in vals)
        def x(ns):
            ratio=(ns-self.bag.start_ns)/self.duration_ns
            return 12+(width-24)*min(1.,max(0.,ratio))
        c.create_text(8,4,anchor='nw',text=f'{topic.label} · {y1:g} – {y2:g} {topic.units}',fill='#acbac6')
        for v in vals:
            level=relative_value(y1,y2,v.value)
            if level is None: continue
            px,py=x(v.ns),height-16-(height-27)*level
            if math.isfinite(px) and math.isfinite(py):
                c.create_oval(px-1,py-1,px+1,py+1,fill='#58dfbd',outline='')
        px=x(when)
        if math.isfinite(px): c.create_line(px,18,px,height-4,fill='#ffd074',width=1)

    def close(self):
        self.closed=True
        self.stop_playback()
        if self.cancel: self.cancel.set()
        if self.poll_id is not None: self.parent.after_cancel(self.poll_id)
