# tstable-lab

Mô phỏng bài báo **"On t-stable matchings for roommates. Part I:
Existence and algorithmic complexity"** (Peter Hegarty,
arXiv:2612.27472, nộp 16/12/2026): với `2n` agent xếp hạng lẫn nhau,
một perfect matching là **t-stable** nếu không cặp chưa ghép nào cả
hai cùng tăng ít nhất `t` hạng khi bỏ bạn đời hiện tại để ghép với
nhau. `t = 1` là stability cổ điển — thứ không luôn tồn tại trong bài
toán roommates. Đặt `τ(n)` là `t` nhỏ nhất sao cho *mọi* instance trên
`2n` agent đều có matching t-stable. Bài báo chứng minh

```
τ(2) = 2,  τ(3) = 3,  τ(n) = n - 1  với mọi n ≥ 4     (Theorem 1.4)
```

và bài toán quyết định t-stability là **NP-complete** khi
`2 ≤ t ≤ n - n^ε` (Theorem 1.5), trong khi `t = 1` giải được trong
thời gian đa thức (Irving). Câu hỏi xác suất (Question 1.3) — instance
ngẫu nhiên cần `t` lớn cỡ nào — được để cho bài tiếp theo.

> English summary: a toy-scale simulation of t-stable matchings for
> roommates. Exact branch-and-bound oracle for the minimum feasible
> threshold t, the paper's lower-bound witness (cyclic 4-agent core
> plus m = n-2 cyclically-acceptable couples) verified tight up to
> n = 8, the mutual-top-(n-1) upper-bound algorithm, odd-agent
> variant K(m) = floor((m-1)/2), heuristics (greedy, egalitarian and
> minimax matchings, bipartite Gale-Shapley, local search, simulated
> annealing), correlated/couples-planted preference families, and an
> adversarial hill-climb over preference lists.

## Cài đặt những gì

- **Độ bất ổn `S(M)`**: max trên các cặp chưa ghép của
  `min(gain_u, gain_v)`; `M` t-stable iff `S(M) < t`, `t` khả thi nhỏ
  nhất của `M` là `max(1, S(M)+1)`. Oracle liệt kê toàn bộ matching
  (phân phối `S`) và branch-and-bound cắt tỉa theo cặp chặn từng phần
  cho `S` tối thiểu — đối chiếu khớp nhau trên instance nhỏ.
- **Chứng nhân cận dưới của bài báo** (mục 2, Step 2–4): lõi 4 agent
  Gale–Shapley, bảng 6 agent cho `τ(3)=3`, và cấu trúc tổng quát: lõi
  `a,b,c,d` thích vòng tròn (hạng 1, hạng `n`, `d` cuối) + `m=n-2` cặp
  đôi trên `Z_{2m}` mà mỗi `x` chỉ "chấp nhận được" `x+1..x+m` nên
  không có cặp chấp nhận lẫn nhau nào ngoài chính các cặp đôi.
- **Thuật toán cận trên** (Step 1): maximum matching (DP tập con, đồ
  thị tổng quát) trên đồ thị mutual-top-`(n-1)`, hoàn thiện tùy ý —
  luôn cho matching n-stable; quét cả `k = n-3, n-2` và ngưỡng perfect
  matching của `H_k`.
- **Agent lẻ** (Remark 2.1): bỏ `d` khỏi chứng nhân được instance
  `2n-1` agent không có `(n-2)`-stable matching, khớp
  `K(m) = floor((m-1)/2)`.
- **Heuristic**: greedy theo `max(rank_u(v), rank_v(u))`, matching
  egalitarian (min tổng hạng) và minimax (min hạng tệ nhất) bằng DP
  tập con chính xác, Gale–Shapley hai phía trên phân hoạch ngẫu
  nhiên, local search hoán đổi bạn đời (steepest descent, nhiều
  restart), simulated annealing.
- **Họ instance**: ngẫu nhiên đều, tương quan (chất lượng chung +
  nhiễu `σ`), trồng cặp đôi yêu thích lẫn nhau, và hill-climbing đối
  kháng trên chính preference list để săn instance khó.

## Phát hiện chính (benchmark 16 bảng, ~119 giây)

- **Chứng nhân chặt đúng như Theorem 1.4**: `t_min = 2, 3, 3, 4, 5,
  6, 7` tại `n = 2..8`; tỉ lệ matching đạt `(n-1)`-stable trên chứng
  nhân chỉ 18,1% / 10,8% / 7,1% tại `n = 4/5/6` — matching tốt là
  thiểu số nhỏ dần. Node branch-and-bound trên chứng nhân gấp
  3,0× → 6,6× → 31× → 97× instance ngẫu nhiên cùng cỡ
  (`N = 10..16`): instance cực trị của tồn tại cũng là instance khó
  của quyết định, đúng tinh thần Theorem 1.5.
- **Ngẫu nhiên thì `t` gần như không bao giờ cần quá 2**: mọi
  `N = 4..24` đều chỉ thấy `t_min ∈ {1, 2}`, `P(stable)` giảm chậm
  0,970 (`N=4`) → 0,813 (`N=16`) → 0,750 (`N=24`, mẫu nhỏ) — khoảng
  cách giữa trường hợp xấu nhất `τ(n) = n-1` và điển hình là tuyến
  tính. Nhưng **agent lẻ khác hẳn**: `P(stable)` sụp 0,52 → 0,32 →
  0,25 khi `m = 7 → 9 → 13` và `t_min = 3` đã xuất hiện ở `m ≥ 9`;
  một agent bị bỏ lại làm stability mong manh hơn nhiều, dù
  `K(m) = floor((m-1)/2)` cùng thang với `τ`.
- **Thuật toán cận trên bảo đảm lỏng, hoàn thiện tùy ý là điểm yếu**:
  tại `N=16`, `S` trung bình 3,33 (bảo đảm `< 8`) so tối ưu 0,17,
  dù 15,7/16 agent "happy" và `|M_H|` đạt 7,75/8. Quét `k` cho thấy
  `k = n-2` còn cho `S` trung bình *tốt hơn* `k = n-1` trên instance
  ngẫu nhiên (2,75 vs 2,90) — bảo đảm chứng minh được không đồng
  nghĩa thực hành tốt nhất; trên chứng nhân mọi `k` đều cho
  `S = 7 = tối ưu + 1`. Ngưỡng `H_k` có perfect matching nằm ở
  `k ≈ n-2..n-1` (0,317 tại `k=6`, 0,783 tại `k=7`, `N=16`).
- **Heuristic đơn giản đều trượt đúng một nấc trên chứng nhân**:
  cận trên / greedy / min-sum / min-max đều cho `S = tối ưu + 1` tại
  `n = 5, 6, 7`, Gale–Shapley hai phía tệ hơn hẳn (`S = 10` tại
  `n=7`, và trên ngẫu nhiên `N=16` cũng tệ nhất: `S` TB 4,92, max 9).
  Chỉ local search và SA chạm tối ưu trên chứng nhân; trên ngẫu
  nhiên LS×20 đạt tối ưu 88% (`S` TB 0,25), SA 3000 bước 55%.
  LS một restart trên chứng nhân `n=8` đã về `S` TB 6,2 (tối ưu 6)
  nhưng trên ngẫu nhiên cần ~100 restart mới xuống `S` TB 0,16.
- **Tương quan sở thích gây hại phi đơn điệu**: `σ=0` (đồng thuận
  hoàn toàn) luôn stable, nhưng `σ ≈ 0,5–1` cho `P(stable)` chỉ
  0,77–0,78, *thấp hơn* ngẫu nhiên đều (~0,87 tại `N=12`); đồng
  thuận một phần tạo cạnh tranh quanh nhóm agent chất lượng cao.
  Ngược lại trồng cặp đôi yêu thích lẫn nhau giúp đơn điệu:
  `P(stable)` 0,865 → 0,95 (4 cặp) → 1,000 (≥5/6 cặp).
- **Ổn định đắt hơn phúc lợi khoảng 10% tổng hạng**: matching tối ưu
  ổn định có tổng hạng 37,7 so egalitarian 33,7 tại `N=12`, và
  egalitarian tự nó có `S` TB 1,14 ngay cả khi stable matching tồn
  tại (1,69 khi không) — tối thiểu hoá tổng hạng không mua được ổn
  định. Matching ngẫu nhiên thì `S` TB ~0,6·N và ~45 cặp chặn tại
  `N=20`, trong khi tối ưu giữ `S` TB ≈ 0,15.
- **Instance khó gần như không săn được bằng leo đồi**: hill-climbing
  hoán đổi kề trên preference list từ ngẫu nhiên không bao giờ vượt
  `t_min = 2` (τ = 3–4) ở `N = 6, 8, 10`; khởi đầu từ chứng nhân bị
  nhiễu 10 hoán đổi thì khôi phục được τ trong 3/5 lần tại `N=8` và
  1/5 tại `N=10` — vùng instance cực trị hẹp và cấu trúc, không phải
  đỉnh của một cảnh quan trơn.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 21 test
python3 benchmarks/bench_tstable.py        # 16 bảng, ~119 giây
```

Chỉ dùng thư viện chuẩn Python ≥ 3.10.

## Cấu trúc

```
tstable_lab/core.py        # oracle, chứng nhân, thuật toán, heuristic
tests/test_core.py         # 21 test unittest
benchmarks/bench_tstable.py
```
