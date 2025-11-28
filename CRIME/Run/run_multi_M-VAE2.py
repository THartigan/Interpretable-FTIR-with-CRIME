import subprocess, sys
script_path_CP = "/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Run/full_crime_run_CP_M-VAE.py"
script_path_CT = "/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Run/full_crime_run_CT_M-VAE.py"
script_path_TT = "/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Run/full_crime_run_TT_M-VAE.py"
sweep_ids = ["i0y5hggy","wh844aab"]

cmd = [
    sys.executable,
    script_path_TT,
    "--sweep_id", "fpkqhcpd",
    "--sw_ratio", "1",
    "--beta", "0.1",
    "--supervision_level", "0.2",
    "--alpha", "1000",
    "--eps_scale", "1",
    "--debug", "Debug"
]
result = subprocess.run(cmd, check=True)
for sweep_id in sweep_ids:
    cmd = [
        sys.executable,
        script_path_CP,
        "--sweep_id", sweep_id,
        "--sw_ratio", "1",
        "--beta", "0.1",
        "--supervision_level", "0",
        "--alpha", "1000",
        "--eps_scale", "1",
        "--debug", "Debug"
    ]
    result = subprocess.run(cmd, check=True)
    cmd = [
        sys.executable,
        script_path_CP,
        "--sweep_id", sweep_id,
        "--sw_ratio", "1",
        "--beta", "0.1",
        "--supervision_level", "0.2",
        "--alpha", "1000",
        "--eps_scale", "1",
        "--debug", "Debug"
    ]
    result = subprocess.run(cmd, check=True)
    cmd = [
        sys.executable,
        script_path_CT,
        "--sweep_id", sweep_id,
        "--sw_ratio", "1",
        "--beta", "0.1",
        "--supervision_level", "0",
        "--alpha", "1000",
        "--eps_scale", "1",
        "--debug", "Debug"
    ]
    result = subprocess.run(cmd, check=True)
    cmd = [
        sys.executable,
        script_path_CT,
        "--sweep_id", sweep_id,
        "--sw_ratio", "1",
        "--beta", "0.1",
        "--supervision_level", "0.2",
        "--alpha", "1000",
        "--eps_scale", "1",
        "--debug", "Debug"
    ]
    result = subprocess.run(cmd, check=True)
    cmd = [
        sys.executable,
        script_path_TT,
        "--sweep_id", sweep_id,
        "--sw_ratio", "1",
        "--beta", "0.1",
        "--supervision_level", "0",
        "--alpha", "1000",
        "--eps_scale", "1",
        "--debug", "Debug"
    ]
    result = subprocess.run(cmd, check=True)
    cmd = [
        sys.executable,
        script_path_TT,
        "--sweep_id", sweep_id,
        "--sw_ratio", "1",
        "--beta", "0.1",
        "--supervision_level", "0.2",
        "--alpha", "1000",
        "--eps_scale", "1",
        "--debug", "Debug"
    ]
    result = subprocess.run(cmd, check=True)
    