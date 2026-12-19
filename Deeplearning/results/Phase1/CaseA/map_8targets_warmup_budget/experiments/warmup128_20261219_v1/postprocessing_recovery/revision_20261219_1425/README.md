# 図生成停止からの復旧

72run・2936診断点・432モデル再生・440特徴量は完了済み。Matplotlib Colorbar.set_ticksのlabelsを位置引数で渡したため描画後半が停止した。ラベル引数と図索引の分離だけを修正し、保存データから不足図とREPORT/監査を完成させる。学習・物理計算・音響誤差の再計算は0。

元PLAN/manifest/pipeline source snapshot/hashと失敗記録は改変しない。変更の前後SHA256と新source snapshotはmanifest.json、元コードは../../pipeline_sources。完成済みrun/Target/波形は不変。

不足図は修正済み`issue32_figures.maps()`、`exploration(True/False)`、`entropy()`で保存データから生成した。`save()`は完成済み画像とのSHA256一致を要求し、既存画像を上書きしない。最終処理は以下で再現できる（Birdsong_tatsukawaリポジトリ直下から）。72枚がそろっていれば画像の再生成も省略する。

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/issue32-matplotlib OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD" Deeplearning/.venv-rl/bin/python Deeplearning/results/Phase1/CaseA/map_8targets_warmup_budget/experiments/warmup128_20261219_v1/postprocessing_recovery/revision_20261219_1425/finish_saved_data.py
```

REPORT・成果索引・読取専用監査・完了ステータス・artifact_inventory.jsonを更新する。元の65画像とそのmanifest行を復旧開始時のユーザーcommitと照合する。再学習・モデルの再生による物理計算・音響誤差再計算は呼ばない。完了記録は`completion.json`。
