#!/bin/bash
# (2026-12-13) QCNet AMEND: the datasets given as arguments, one after another
cd /media/user/서도현7/TB_SCI/s300/qcnet/amend
for d in "$@"; do bash run_amend_qc.sh $d > run_amend_qc_$d.out 2>&1; echo "$d rc=$?" >> run_amend_qc_queue.out; done
echo "ALL_DONE $*" >> run_amend_qc_queue.out
