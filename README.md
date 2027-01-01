# 俄羅斯方塊 × Heuristic Learning

把翁家翌（Jiayi Weng）在 [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/)
提出的 **Heuristic Learning（HL）** 用在俄羅斯方塊：不訓練神經網路、不做梯度更新，由 coding agent
反覆「跑局 → 看失敗 → 改程式 → 回歸 → 記錄」，把一套策略養起來。

[![Atari Tetris](results/atari_best.gif)](results/atari_best.mp4)

Atari 2600 Tetris 的真實畫面（原速 30 秒）。點圖可看 [60 秒 MP4](results/atari_best.mp4)。

這個 repo 有兩個環境：**Atari 2600 Tetris**（EnvPool，和原文的 Atari 實驗同一套設定），以及自製的**簡化模擬器**。

## Atari 版結果

只看畫面與 reward，一局 108,000 幀（30 分鐘）：

| 策略 | 標準設定 | 25% 黏滯動作（4 局） |
|---|--:|--:|
| 隨機搖桿 | 0.1 | – |
| 單步貪婪 | 85（堆死） | – |
| 第一版循環規劃 | 1,559 | – |
| **目前最佳** | **2,138** | **2,138，0/4 堆死** |

關鍵發現是這個 ROM 的出塊是固定的 16 塊循環，所以它是一個「每幀得幾分」的規劃問題。
這也表示分數是針對這個固定遊戲調出來的，不代表能應付隨機出塊。
過程與限制見 [docs/atari_notes.md](docs/atari_notes.md)，全部試驗見 [results/atari_report.md](results/atari_report.md)。

```bash
pip install -e '.[atari,dev]'     # Linux 另需系統套件 libegl1、libopengl0
make atari NOTES="重跑目前最佳"
make atari-video                   # 需要 ffmpeg
```

## 簡化模擬器結果

![v0、v1 與最佳版並排](results/compare_seed12.gif)

同一個 dev 種子（12）的三個版本：v0 堆死，v1 只消單行，best 留井消四行。best 這局的分數接近 20 局的中位數；
單獨一局見 [best_seed12.gif](results/best_seed12.gif)。

每局固定最多 500 塊，計分 40/100/300/1200，所以有理論上限：500×4/10 = 200 行 = 50 次 Tetris = **60,000 分**。

| 策略 | holdout 平均（50 局） | audit 平均（50 局） | audit 堆死 | audit Tetris 率 |
|---|--:|--:|--:|--:|
| random | 5 | 3 | 50/50 | 0% |
| v0：第一版直覺規則 | 10,694 | 10,063 | 20/50 | 6.5% |
| v1：只求存活 | 8,396 | 8,410 | 0/50 | 0.0% |
| **best** | **43,618** | **43,708** | 1/50 | 70.4% |

Tetris 率 = 以四行消除清掉的行數比例。holdout 與 audit 種子在策略凍結後才第一次使用；
調參時的平均是 44,345，沒有明顯過擬合。全部試驗（包含失敗的）見 [results/report.md](results/report.md)，
學到什麼、哪些方向無效見 [docs/iteration_notes.md](docs/iteration_notes.md)。

## 與原始設計的對應

| 翁家翌 repo | 這裡 |
|---|---|
| 程式策略與狀態偵測器 | `tetris_hl/policy.py`（`surface` + 兩塊枚舉 + 未知第三塊的期望值） |
| `trials.jsonl` + `summary.csv`，只增不改 | `tetris_hl/ledger.py`，環境步數全部累計 |
| dev / holdout / audit 種子 0–19 / 1000–1049 / 2000–2049 | 相同，`--set` 與搜尋拒絕使用保留種子 |
| 結構修改與純量搜尋分開 | `evaluate.py` 對 `search.py`（CEM） |
| 失敗影片回放 | `tetris_hl/replay.py`（文字盤面或 GIF） |
| 回歸測試、golden trace | `tests/`，含與 ledger 逐局比對 |
| 刷新最佳後的「代碼簡化階段」 | v9–v15 與 rollout 等被否決的機制已從程式刪除，只留在 ledger 與 git 歷史 |
| 無人值守 prompt 範本 | [docs/agent_prompt.md](docs/agent_prompt.md) |

刻意不同的一點：俄羅斯方塊單局變異很大，只在 20 個 dev 種子上調參會追到雜訊，
所以純量搜尋與 `--set` 探測改用另外的 `search` 種子，dev 只拿來看回放、診斷失敗。

## 使用

簡化模擬器只需要 Python ≥ 3.10，執行時沒有第三方依賴；測試需要 pytest，GIF 需要 pillow。

```bash
pip install -e '.[dev]'
make test
make eval SPLIT=dev NOTES="重跑目前最佳"      # 會在 ledger 追加一筆
make replay SEED=3                            # 印出最後幾步盤面
make gif SEED=3
make report                                   # 由 ledger 重生報告與圖

# 單變因探測
python3 -m tetris_hl.evaluate --split search --set landing=4 --notes "..."
```

## 限制

- 一步 = 放一塊，直接垂直落下；沒有 tuck、spin、hold，也沒有重力與操作時間。
- 出塊是獨立均勻抽樣（不是 7-bag），可能有很長的 I 乾旱；可見一塊 next。
- 策略用到公開規則做前瞻（不讀 RNG），所以「環境步數」不含腦內模擬的盤面數。
- 分數是這個自訂環境的分數，不能直接和 NES、Atari 或論文中的消行數比較。
