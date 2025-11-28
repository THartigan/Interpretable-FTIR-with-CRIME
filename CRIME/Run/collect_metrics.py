import os, re, glob
import numpy as np
import pandas as pd

BASE_DIR = "/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Results"
METHODS = ["CP","CT","DT"]
PARAMS = ["1000.0_0.0","1000.0_0.2"]
SECTIONS = ["Context Model","Context Label","Model Label"]

def parse_results(path):
    """ Parse one results_*.txt file into a dict:
        { section: { 'confusion':[[...]], 'sensitivity':[], … , 'overall':float } } """
    with open(path) as f:
        lines = [l.rstrip() for l in f]

    out = {}
    for i, L in enumerate(lines):
        for sec in SECTIONS:
            if L.strip() == f"{sec} Confusion Matrix:":
                # ---- collect confusion matrix ----
                mat_lines = []
                j = i + 1
                while j < len(lines) and "]]" not in lines[j]:
                    mat_lines.append(lines[j])
                    j += 1
                mat_lines.append(lines[j])
                # parse ints
                confusion = [
                    [int(x) for x in re.findall(r"\d+", row)]
                    for row in mat_lines
                ]

                # ---- collect the next metric lines ----
                d = {'confusion': confusion}
                k = j + 1
                for key, pattern in [
                    ('sensitivity',         r"\[.*\]"),
                    ('specificity',         r"\[.*\]"),
                    ('accuracy',            r"\[.*\]"),
                    ('false_positive_rate', r"\[.*\]"),
                    ('overall',             r"[\d\.]+$")
                ]:
                    if k >= len(lines):
                        raise ValueError(f"Unexpected EOF parsing {key}")
                    line = lines[k]
                    m = re.search(pattern, line)
                    if not m:
                        raise ValueError(f"Couldn't parse {key} in {line!r}")
                    txt = m.group(0)
                    if key == 'overall':
                        d[key] = float(txt)
                    else:
                        d[key] = [float(x) for x in re.findall(r"[\d\.]+", txt)]
                    k += 1

                out[sec] = d
                # continue scanning (do not break, in case sections repeat)
    # debug print
    print(f"→ parsed sections from {os.path.basename(path)}:", list(out.keys()))
    return out

def main():
    # store results: results[method][param]['bin'/'quad'] = list of per‐fold metrics
    results = {m:{p:{'bin':[], 'quad':[]} for p in PARAMS} for m in METHODS}

    # walk over each sweep (e.g. CRIME_…_False)
    for sweep in glob.glob(os.path.join(BASE_DIR,"*_Debug")):
        # find all FINAL_* folders under this sweep
        for final in glob.glob(os.path.join(sweep,"FINAL_*")):
            name = os.path.basename(final)
            print(name)
            # check if it contains a METHOD and a PARAM and Debug
            method = next((m for m in METHODS if f"{m}" in name), None)
            param  = next((p for p in PARAMS if p in name), None)
        
            if not method or not param: 
                continue
            # find bin / quad files
            print("passed")
            binf = glob.glob(os.path.join(final,"*results_bin.txt"))
            # quadf= glob.glob(os.path.join(final,"*results_quad.txt"))
            if binf:
                results[method][param]['bin'].append(parse_results(binf[0]))
            # if quadf:
            #     results[method][param]['quad'].append(parse_results(quadf[0]))

    # now build summary
    rows = []
    for method in METHODS:
        for param in PARAMS:
            for typ in ['bin','quad']:
                folds = results[method][param][typ]
                if not folds: continue

                # debug
                print(f"\nmethod={method}, param={param}, type={typ}")
                for idx, f in enumerate(folds):
                    print(f" fold {idx} has sections:", list(f.keys()))

                # now aggregate
                for sec in SECTIONS:
                    # gather data for this section & metric across folds
                    for metric in ['accuracy','overall','sensitivity','specificity','false_positive_rate']:
                        # collect only folds that actually have this section
                        data = [f[sec][metric] for f in folds
                                if sec in f and metric in f[sec]]
                        if not data:
                            # nothing to aggregate for this (sec,metric)
                            continue

                        # compute mean/std across folds
                        if metric == 'overall':
                            vals = data  # list of scalars
                            mean = float(np.mean(vals))
                            std  = float(np.std(vals))
                        else:
                            # list‐valued metrics: stack along axis=0
                            arrs = np.stack([np.array(v) for v in data])
                            mean = arrs.mean(axis=0).tolist()
                            std  = arrs.std(axis=0).tolist()

                        rows.append({
                            'method': method,
                            'param': param,
                            'type': typ,
                            'section': sec,
                            'metric': metric,
                            'mean': mean,
                            'std': std
                        })

    df = pd.DataFrame(rows)

    # replace the pivot_table call (lines ~110–113) with this block:
    if df.empty:
        print("No metrics collected – did any results files get parsed?")
    else:
        try:
            summary = (
                df
                .set_index(['method','param','type','section','metric'])[['mean','std']]
                .unstack('metric')
            )
            print(summary)
        except KeyError as e:
            print("Missing column in DataFrame:", e)
            print("Available columns are:", df.columns.tolist())
            print("Dumping raw DataFrame:")
            print(df)

    # optionally save
    df.to_csv("summary_results_debug.csv", index=False)

if __name__ == "__main__":
    main()