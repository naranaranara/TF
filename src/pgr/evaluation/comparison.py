"""Compare measured rollout JSON reports without rerunning models."""
import argparse,json,csv
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('metrics',nargs='+');p.add_argument('--output',required=True);a=p.parse_args()
    rows=[]
    for name in a.metrics:
        data=json.loads(Path(name).read_text(encoding='utf-8-sig'))
        key='mean_position_error_native' if 'mean_position_error_native' in data else 'mean_position_error_um'
        if key not in data: raise ValueError(f'{name}: expected a rollout report')
        unit='VG native' if key.endswith('native') else 'um'
        if rows and unit != rows[0]['unit']: raise ValueError('Cannot compare different coordinate units')
        rows.append(dict(name=Path(name).parent.name,source=str(Path(name).resolve()),**{key:data[key]},unit=unit))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    with (out/'metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(max(6,len(rows)*2),4))
    ax.bar([r['name'] for r in rows],[r[key] for r in rows]);ax.set_ylabel(f'Validation rollout error ({unit})')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    (out/'report.md').write_text(f'| Run | Error ({unit}) |\n|---|---:|\n'+''.join(f"| {r['name']} | {r[key]:.6g} |\n" for r in rows),encoding='utf-8')
