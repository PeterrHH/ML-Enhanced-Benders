for T in 2916 8760; do
  python3 gep_benders.py --benders-setup Exact \
      --primal-net-dir flowfirst/runs/flowfirst-time-expanded-repair-B12-h32r4-e100-2 \
      --ramp-block-hours 12 --sample-duration $T \
      --cut-selection full --specific-name Exact_full
  python3 gep_benders.py --benders-setup Inexact_Refine \
      --primal-net-dir flowfirst/runs/flowfirst-time-expanded-repair-B12-h32r4-e100-2 \
      --ramp-block-hours 12 --sample-duration $T \
      --cut-selection full --block-net-float32 --specific-name TEGNN_B12_h32_full
  python3 gep_benders.py --solve-direct --ramp-block-hours 12 --sample-duration $T
done
