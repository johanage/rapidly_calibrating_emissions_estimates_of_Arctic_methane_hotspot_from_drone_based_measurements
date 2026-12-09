#!/bin/bash
for i in {0..12}; do 
  python plot_paper_hyperEM_synth_p_n.py $i;
  python plot_paper_hyperEM_real_p_n.py $i;
done
