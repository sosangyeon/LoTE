#!/bin/bash
# (2026-12-13) RHP AMEND datasets one after another (9 experts at once overloaded the CPU). Waits for the running lis_ny chain first.
while kill -0 3830440 2>/dev/null; do sleep 20; done
cd /media/user/서도현7/TB_SCI/s300/rhp/amend
for d in lis_multi ind_dyn; do bash run_amend_rhp.sh $d > run_amend_rhp_$d.out 2>&1; echo "$d rc=$?" >> run_amend_rhp_queue.out; done
echo ALL_DONE >> run_amend_rhp_queue.out
