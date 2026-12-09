#!/bin/bash
for i in {0..12}; do 
  python joint_synth_hyperEM_ste_zdep_ADE_2R_p_n_UKI_boxconstr.py $i;
  python joint_real_hyperEM_ste_zdep_ADE_2R_p_n_UKI_boxconstr.py $i;
done
