import desktop_predict as d,time
seen=set()
for _ in range(125):
 time.sleep(.09)
 try:
  e=d.uia.GetFocusedElement()
  if not e or e.CurrentName not in ['SX'+str(i) for i in range(1,8)] or e.CurrentName in seen:continue
  seen.add(e.CurrentName)
  print(e.CurrentName,d.editable(e),flush=True)
  if d.editable(e):
   pt=d.snapshot((0,0,tuple(e.GetRuntimeId())),e)
   print('prefix length',len(pt[0]) if pt else None,'fallback',bool(pt and len(pt)>4),flush=True)
 except Exception as ex: print(type(ex).__name__,flush=True)
