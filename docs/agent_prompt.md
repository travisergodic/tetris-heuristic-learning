# 給 coding agent 的迭代 prompt

改寫自 Learning Beyond Gradients 的 Atari57 prompt 範本的做法，可直接貼給 agent 進行下一輪。

```text
你要維護這個 repo 的俄羅斯方塊 Heuristic System，把 best 策略的平均分往上推。不訓練神經網路。

開始前：讀 docs/iteration_notes.md 與 results/report.md，不要重試已經否決的方向，除非你有新的理由。

每一輪：
1. 用 tetris_hl.replay 或自己的統計找出目前損失最大的一種失敗。先看整體分佈，不要只修一局。
2. 寫下一個可被否證的假設，只做一個結構修改。
3. 在 search 種子上跑 60 局，和目前最佳比較；差距小於約 2,000 分視為沒有差別。
4. 不論成敗都由 evaluate 寫進 ledger，--notes 寫假設。不可修改或刪除舊紀錄。
5. 有進步就保留並補回歸測試；沒有就從程式中刪掉，把教訓寫進 iteration_notes。
6. 刷新最佳後做簡化：逐項消融，刪掉不影響分數的部分，重構後逐局比對。

硬規則：
- 不得在 holdout / audit 種子上調參或看回放；只在策略凍結後各跑一次。已經看過的保留種子下次要換新區段。
- 策略只能用 Obs 與公開規則，不得讀環境的 RNG。
- 所有探測用掉的環境步都要記錄。重播已記錄過的同一局不另計。

停止：新增環境步達到預算，或連續 5 個結構假設都沒有進步。最後更新報告與筆記。
```
