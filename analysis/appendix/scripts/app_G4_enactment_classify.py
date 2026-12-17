"""app_G4_enactment_classify.py — profile 行为分类表（按附录 tex 公式的 Q）。

分类来自 app_q_profile.compute_profile_q()：not enacted / enacted and retained /
enacted then lost / late emergence / unstable。
"""
import app_common as A
import app_q_profile as QP

q = QP.compute_profile_q()
out = q[["backbone_family", "allocator_profile", "init_Q_norm_pp", "late_Q_norm_pp",
         "raw_init", "raw_late", "enacted", "retained", "classification"]].rename(
    columns={"init_Q_norm_pp": "Q_initial_pp", "late_Q_norm_pp": "Q_late_pp",
             "allocator_profile": "profile"})
A.save_csv(out, "app_G4_enactment_classification.csv", sub="tables")
