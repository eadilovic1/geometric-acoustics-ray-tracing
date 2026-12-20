"""Run configurable WinMM probes from the current MinGW CPU Release tree."""
import csv,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
cwd=root/'build/test-app'
out=root/'build/screen'
out.mkdir(exist_ok=True)
if sys.argv[1]=='build':
    subprocess.run(['cmake','--build',root/'build','--target','LiveSpaceTests','--parallel','4'],check=True)
else:
    seconds=int(sys.argv[1])
    if not 1<=seconds<=600: raise ValueError("Use 1..600 s")
    configs=[(1024,4,3),(1024,3,3),(1024,4,2),(512,4,3),(512,3,3),(256,4,3)]
    if len(sys.argv)>2: configs=[configs[int(sys.argv[2])]]
    for b,d,w in configs:
        log=out/f'{b}-{d}-{w}-{seconds}-{time.time_ns()}.log'
        with log.open('wb') as f:
            result=subprocess.run([cwd/'LiveSpaceTests.exe','--device-geometry',str(seconds),str(b),str(d),str(w)],cwd=root,stdout=f,stderr=f)
        lines=log.read_text(errors='replace').splitlines()
        rows=[x.split(',')[1:] for x in lines if x.startswith('RESULT,')]
        print(log,result.returncode,rows or lines[-3:],flush=True)
        dest=root/'docs/faza-7-audio-repeat.csv'
        with dest.open('a',newline='') as f:
            if not f.tell():f.write('block,internal,winmm,seconds,mean_us,p95_us,p99_us,max_us,underruns,dsp_late,callback_late,gap_us,cpu_pct,peak_KiB,max_age_ms,updates,cursor0,cursor1,cursor2,cursor3,exit\n')
            csv.writer(f).writerow((rows[0] if rows else [b,d,w,seconds]+['']*16)+[result.returncode])
