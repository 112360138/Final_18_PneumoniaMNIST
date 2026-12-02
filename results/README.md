# 結果

以下數字與圖皆由 `code/final_pipeline.ipynb` 在 Colab T4 執行產生，原始數字在 [`results.json`](results.json)。test set 共 624 張；CI 為以影像為單位重抽 2,000 次的 bootstrap 95% 區間（三個 seed 的上下界平均）。

## 主結果

| 模型 | test AUC（3 seeds 平均 ± sd） | AUC 95% CI | test ACC（門檻 0.5） | 敏感度 | 特異度 |
|---|---|---|---|---|---|
| 論文 ResNet-18 (28) | 0.944 | — | 0.854 | — | — |
| 重現 ResNet-18 (28) | 0.9427 ± 0.0088 | [0.921, 0.962] | 0.8446 ± 0.0035 | 0.993 | 0.597 |
| SmallCNN（HW2 設定） | 0.9584 ± 0.0089 | [0.942, 0.973] | 0.8435 ± 0.0588 | 0.991 | 0.598 |
| HW2 存下的 hw2_cnn.pt | 0.9682 | [0.955, 0.979] | 0.8782 | 0.979 | 0.709 |

![baseline](figs/fig2_baseline.png)

## 資料與洩漏檢查

train 與 test 之間沒有重複影像（最近距離 1.709）；train 與 val 有 8 張逐像素相同。資料沒有病人 ID，病人層級洩漏無法排除。

![examples](figs/fig0_examples.png)
![leakage](figs/fig1_leakage.png)

## 延伸 A：前處理消融（HW1）

| 前處理 | test AUC | test ACC |
|---|---|---|
| official (x−0.5)/0.5 | 0.9505 ± 0.0108 | 0.7772 ± 0.0877 |
| min-max（無擴增） | 0.9524 ± 0.0063 | 0.8226 ± 0.0467 |
| min-max＋擴增（HW2） | 0.9584 ± 0.0089 | 0.8435 ± 0.0588 |
| min-max＋CLAHE＋擴增 | 0.9577 ± 0.0027 | 0.8472 ± 0.0549 |

![preprocessing](figs/fig3_prep.png)

## 延伸 B：盛行率校正（Chap 12）

train 盛行率 74.2%、test 62.5%。已知 test 盛行率時，HW2 模型 ACC 0.878 → 0.910、特異度 0.709 → 0.808，AUC 不變；只用未標註影像以 EM 估計盛行率則失敗（模型過度自信）。

![prior](figs/fig4_prior.png)

## 延伸 C：HW5 cVAE 合成資料

| 設定 | test AUC | test ACC |
|---|---|---|
| 真實資料 | 0.9584 ± 0.0089 | 0.8435 ± 0.0588 |
| +50% 合成 | 0.9500 ± 0.0062 | 0.7986 ± 0.1149 |
| +100% 合成 | 0.9523 ± 0.0078 | 0.8974 ± 0.0125 |

![synthetic](figs/fig5_synthetic.png)

## 失敗案例（CAM）

SmallCNN seed 0：偽陽性 51 張、偽陰性 8 張；6 次訓練全部判錯的 40 張都是真值 normal。

![failures](figs/fig6_failures.png)
