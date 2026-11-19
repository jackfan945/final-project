# 驗證紀錄

2026-10-30，助理環境 pandas 2.2.3 / numpy 2.3.5。

- `python -m unittest discover -s deliverables/steps4_8 -p test_prepare_data.py -v`：8/8 通過。
- 真實歷史範例（先前 clean_data.py 的 sample_output）：預設 split train=1216、validation=242、test=159；保留數值特徵 69 個。
- 相同輸入 + 已保存 preprocessor + predict-date=2026-09-01：產生 1 筆待預測 X（單一範例股票），沒有填造 y/r。
- 自動來源時間檢查、唯一鍵檢查與最終 X 有限值檢查均通過。

沒有在使用者 Windows 電腦、全股票池或 pandas 3 上執行；未產生模型成效或正式提交檔。
