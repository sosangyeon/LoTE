"""(2026-12-13 s300 AMEND, QCNet) launch command for one stage. Base = the s300 GAL round-1 launch of the same dataset (runs/qcnet/<ds>/gal/r1/train/logs/launch.sh).
Changed: trainer -> qcnet_amend_trainer.py, data -> Init (root / train_raw_dir of qv_const_lib.new_args), output folder, epochs, --method vanilla (galtraj requires the sampler), --use_weighted_sampler removed, --vc_reuse_only 1, + --am_* options.
use: python amend_qc_prep.py <ds> <cluster|expert|router> <run_dir> <am_out> <epochs> [extra --am_* ...]   -> prints the launch.sh path"""
import json, shlex, sys
from pathlib import Path
S3 = Path("/media/user/서도현7/TB_SCI/s300"); sys.path.insert(0, str(S3 / "qcnet"))
import s300_qc_lib as SL                                                                      # noqa: E402  (read only: pairs_of, setp, flat, quote_cmd, QL)
ds, mode, run, out, ep = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5]; extra = sys.argv[6:]
ref_f = S3 / f"runs/qcnet/{ds}/gal/r1/train/logs/launch.sh"; t = shlex.split(ref_f.read_text())
i = next(n for n, x in enumerate(t) if x.endswith("qcnet_vanilla_const_trainer.py")); head, ref = t[:i] + [str(Path(__file__).resolve().parent / "qcnet_amend_trainer.py")], SL.pairs_of(t[i + 1:])
d0 = dict((a, b) for a, b in SL.pairs_of(SL.QL.new_args(ds, "/x")))
p = [list(x) for x in ref if x[0] != "--use_weighted_sampler"]; assert len(p) == len(ref) - 1
for k, v in (("--method", "vanilla"), ("--root", d0["--root"]), ("--train_raw_dir", d0["--train_raw_dir"]), ("--default_root_dir", str(run)), ("--max_epochs", ep), ("--T_max", ep), ("--init_ckpt", SL.theta0(ds)), ("--vc_reuse_only", "1")):
    SL.setp(p, k, v)
args = SL.flat(p) + ["--am_mode", mode, "--am_out", out] + extra
(run / "logs").mkdir(parents=True, exist_ok=True)
(run / "logs/launch.sh").write_text(SL.quote_cmd(head, args) + "\n")
(run / "amend_meta.json").write_text(json.dumps({"ds": ds, "mode": mode, "ref_launch": str(ref_f), "diff": SL.diff(ref, p), "extra": extra, "argv": args}, ensure_ascii=False, indent=1))
print(run / "logs/launch.sh")
