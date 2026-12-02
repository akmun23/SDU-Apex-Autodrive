"""Lap times, collisions and message counts from an MCAP bag recorded with SDU_APEX_RECORD_SCORING=1.

Usage: python3 -I tools/analysis/mcap_lap_times.py <bag directory>   (needs the `mcap` Python package)
"""
import sys,struct,glob
from mcap.reader import make_reader
import numpy as np
f=glob.glob(sys.argv[1]+"/*.mcap")[0]
r=make_reader(open(f,"rb")); s=r.get_summary()
cnt={c.topic:s.statistics.channel_message_counts[c.id] for c in s.channels.values()}
laps=[];lc=None;last=None;col=0;t0=None;coll=[]
for sch,ch,msg in r.iter_messages(topics=["/autodrive/roboracer_1/lap_count","/autodrive/roboracer_1/last_lap_time","/autodrive/roboracer_1/collision_count"]):
    v=struct.unpack_from("<i" if ch.topic.endswith(("lap_count","collision_count")) else "<f",msg.data,4)[0]
    if t0 is None: t0=msg.log_time
    if ch.topic.endswith("last_lap_time"): last=v
    elif ch.topic.endswith("lap_count"):
        if lc is not None and v>lc: laps.append((v,last,(msg.log_time-t0)*1e-9))
        lc=v
    else:
        if v>col: coll.append(((msg.log_time-t0)*1e-9,v)); col=v
print("messages",s.statistics.message_count,"| /mpc/drive_command",cnt.get("/mpc/drive_command"),"| /current_map_pose",cnt.get("/current_map_pose"))
print("laps completed:",len(laps)); 
print("lap times:",[round(l[1],3) for l in laps])
print("collisions:",coll)
t=np.array([l[1] for l in laps[1:]])
if len(t): print("scored (excl. first): n=%d mean %.3f median %.3f min %.3f max %.3f"%(len(t),t.mean(),np.median(t),t.min(),t.max()))
