import subprocess, sys
script_path_CP = "/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Run/full_crime_run_CP_M-VAE.py"
script_path_CT = "/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Run/full_crime_run_CT_M-VAE.py"
script_path_TT = "/local/scratch/code/TROPHY/colon_data_analysis/CRIME/Run/full_crime_run_TT_M-VAE.py"
sweep_ids = ["0t487f7u", "i0y5hggy", "fpkqhcpd", "wh844aab"]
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
    ]
    result = subprocess.run(cmd, check=True)
    cmd = [
        sys.executable,
        script_path_CT,
        "--sweep_id", sweep_id,
        "--sw_ratio", "1",
        "--beta", "0.0001",
        "--supervision_level", "0",
        "--alpha", "1000",
        "--eps_scale", "1",
    ]
    result = subprocess.run(cmd, check=True)
    cmd = [
        sys.executable,
        script_path_CT,
        "--sweep_id", sweep_id,
        "--sw_ratio", "1",
        "--beta", "0.0001",
        "--supervision_level", "0.2",
        "--alpha", "1000",
        "--eps_scale", "1",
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
    ]
    result = subprocess.run(cmd, check=True)
    
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "0.001",
#     "--supervision_level", "0.1",
#     "--alpha", "10",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "0.001",
#     "--supervision_level", "0.1",
#     "--alpha", "100",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "0.001",
#     "--supervision_level", "0.1",
#     "--alpha", "0.1",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "1",
#     "--supervision_level", "0.1",
#     "--alpha", "0.1",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "1",
#     "--supervision_level", "0.1",
#     "--alpha", "1",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "1",
#     "--supervision_level", "0.1",
#     "--alpha", "10",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "1",
#     "--supervision_level", "0.1",
#     "--alpha", "100",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "1",
#     "--supervision_level", "0.5",
#     "--alpha", "1",
#     "--eps_scale", "0.1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "1",
#     "--supervision_level", "0.5",
#     "--alpha", "1",
#     "--eps_scale", "0",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "0",
#     "--supervision_level", "0.5",
#     "--alpha", "10",
#     "--eps_scale", "0",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "0.001",
#     "--supervision_level", "0.2",
#     "--alpha", "100",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "0.01",
#     "--supervision_level", "0.2",
#     "--alpha", "100",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "0.1",
#     "--supervision_level", "0.2",
#     "--alpha", "100",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
# cmd = [
#     sys.executable,
#     script_path,
#     "--sweep_id", sweep_id,
#     "--beta", "1",
#     "--supervision_level", "0.2",
#     "--alpha", "100",
#     "--eps_scale", "1",
# ]
# result = subprocess.run(cmd, capture_output=True, text=True, check=True)
# print(result.stdout)
