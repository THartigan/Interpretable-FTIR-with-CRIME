# README
Vitals:
- Unfortunately, we are unable to provide our dataset.
- environment.yml was used throughout.
- For running traditional ML methods, use 01_classification.py with input parameters like those shown in run_many.sh
- All CRIME and MSCNN analysis is within the CRIME folder
- To run MSCNN model, use CRIME/Run/train.py
- To calculate LIME results after creating the MSCNN models, use CRIME/Run/LIME_run.py
- Finally, to perform the full extended CRIME analysis, run one of CRIME/Run/full_crime_run_CP_M-VAE.py, CRIME/Run/full_crime_run_CT_M-VAE.py, or CRIME/Run/full_crime_run_TT_M-VAE.py depending on which VAE architecture you would like to use.
  - For this, you will need to use our extended version of the CRIME framework available at https://anonymous.4open.science/r/CRIME-extended/README.md
- All result summaries are available in CRIME/Results. Volumes both ending Debug and with 1000 in their name are those which contain the results used in our submission.
