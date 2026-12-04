# 期末專題｜第 18 組｜PneumoniaMNIST 兒童胸片肺炎分類：重現並延伸 MedMNIST v2

- **課程**：智慧醫療影像與訊號處理（115-1）
- **組號**：第 18 組
- **組員**：劉富沛（112360138，電子四甲）— 本組僅一人，專題全部由本人完成（原組員退選）
- **題目**：用課程作業（HW1–HW5）的模組串成一條完整 pipeline，在 PneumoniaMNIST 上重現 MedMNIST v2 論文的 ResNet-18 baseline，並延伸三個實驗：前處理消融、盛行率校正、合成資料擴增；最後用 CAM 分析失敗案例。
- **目標論文**：Yang J. et al., "MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data* 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8

## 繳交檔案與連結

| 項目 | 位置 |
|---|---|
| 完整 pipeline（Colab notebook） | [`code/final_pipeline.ipynb`](code/final_pipeline.ipynb) ｜ [在 Colab 開啟](https://colab.research.google.com/github/112360138/Final_18_PneumoniaMNIST/blob/main/code/final_pipeline.ipynb) |
| 完整版投影片 | [`slides/期末_18_完整.pptx`](slides/期末_18_完整.pptx) |
| 短版投影片（10 分鐘報告） | [`slides/期末_18_短版.pptx`](slides/期末_18_短版.pptx) |
| 10 分鐘報告影片（YouTube，不公開，9:23） | [YouTube 影片](https://youtu.be/xmvv_GjNR1E) |
| 主要結果（數字與圖） | [`results/`](results/) |
| 資料取得方式 | 見下方〈資料〉 |

## 主要結果（Colab T4，`results/results.json`）

| 模型 | test AUC | AUC 95% CI | test ACC |
|---|---|---|---|
| 論文 ResNet-18 (28) | 0.944 | — | 0.854 |
| 重現 ResNet-18 (28) | 0.9427 ± 0.0088 | [0.921, 0.962] | 0.8446 ± 0.0035 |
| SmallCNN（HW2 設定，3 seeds） | 0.9584 ± 0.0089 | [0.942, 0.973] | 0.8435 ± 0.0588 |
| HW2 存下的 hw2_cnn.pt | 0.9682 | [0.955, 0.979] | 0.8782 |

- ResNet-18 (28) 照論文設定重現：AUC 與論文相差 0.001，在信賴區間內。
- 盛行率校正（Chap 12）：HW2 模型的 ACC 0.878 → 0.910，AUC 不變。
- 資料洩漏檢查：train 與 test 之間沒有重複影像；train 與 val 有 8 張逐像素相同；資料沒有病人 ID，病人層級洩漏無法排除。
- CLAHE 前處理、HW5 合成資料擴增：沒有可靠的提升。
- 所有圖在 [`results/figs/`](results/figs/)；執行過的 notebook（含輸出）即 `code/final_pipeline.ipynb`。

## 重跑步驟（code/）

1. 點上表的「在 Colab 開啟」。
2. Colab 選單：**執行階段 → 變更執行階段類型 → T4 GPU**。
3. **執行階段 → 全部執行**。第一格會自動 `git clone` 本 repo、安裝 `medmnist`，並自動下載資料；全部約 20 分鐘。
4. 結果寫在 `code/results/results.json`，圖在 `code/figs/`；notebook 最後一格印出完整的結果 JSON。

本機執行：`pip install -r code/requirements.txt`，在 `code/` 目錄開啟 `final_pipeline.ipynb`。沒有 GPU 時會自動略過 ResNet-18 的訓練（CPU 上 100 epoch × 3 seeds 需數小時），其餘實驗照常執行。

### 程式結構

| 檔案 | 內容 | 來自哪次作業 |
|---|---|---|
| `code/final_pipeline.ipynb` | 主流程：資料與洩漏檢查 → baseline → 三個延伸實驗 → 失敗案例 → 總表 | — |
| `code/fp_common.py` | 資料載入、前處理、訓練迴圈、bootstrap 95% CI、盛行率校正 | HW1、HW2、Chap 12 |
| `code/fp_generative.py` | 條件式 VAE（合成資料） | HW5 |
| `code/medmnist_models.py` | MedMNIST 官方 ResNet-18／50（28×28 版），取自 [MedMNIST/experiments](https://github.com/MedMNIST/experiments) | 論文官方程式 |
| `code/medimg_toolkit/mypreproc.py` | `normalize`（min-max）、`enhance`（CLAHE） | HW1 |
| `code/medimg_toolkit/mymodels.py` | `SmallCNN` | HW2 |
| `code/medimg_toolkit/mymetrics.py` | `auroc`、`frechet_distance`、`kid`、`bootstrap_ci` 等 | HW1–HW5 |
| `code/medimg_toolkit/hw2_cnn.pt` | HW2 訓練好的 SmallCNN 權重（test AUROC 0.968157） | HW2 |

## 資料

- **資料集**：PneumoniaMNIST（MedMNIST v2），28×28 灰階，train 4,708／val 524／test 624，二分類（normal／pneumonia）。
- **取得方式**：`pip install medmnist` 後 `PneumoniaMNIST(split=..., download=True, size=28)` 自動下載；或從 Zenodo 下載 `pneumoniamnist.npz`：https://zenodo.org/records/10519652 。MedMNIST 官網：https://medmnist.com/
- **來源**：Kermany D., Zhang K., Goldbaum M. (2018), "Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification," Mendeley Data, V2, doi:10.17632/rscbjbr9sj.2（CC BY 4.0）。
- **本 repo 不包含資料本身**，只寫取得方式。

## 使用權限

公開級（下載即可用，CC BY 4.0，需標註出處）。可以在 Colab 上運算、可以公開程式與模型、可以發表結果；限制與依據見完整版投影片「5 資料使用權限」。

## AI 使用聲明

見完整版投影片「6 分工與 AI 使用聲明」。
