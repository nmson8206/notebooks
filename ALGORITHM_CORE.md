# Cốt lõi kiến thức thuật toán — value-based MARL (QPLEX)

Tài liệu ôn tập cho report và interview. Mọi thứ ở đây là kiến thức chuẩn của lĩnh vực,
kèm phần "liên hệ với code của mình" để trả lời được câu hỏi tại sao.

---

## 1. Bài toán

**Decentralized POMDP (Dec-POMDP)** với n agent hợp tác:
- Mỗi agent i chỉ thấy observation cục bộ `o_i` (ở đây: 13×13×7 quanh agent).
- Hành động chung `a = (a_1, …, a_n)`, mỗi agent 21 action.
- Thưởng **chung** `r(s, a)` — mọi agent nhận cùng một thưởng.
- Mục tiêu: cực đại tổng thưởng giảm giá.
- **Ràng buộc thực thi phân tán**: lúc chạy, agent i chỉ dùng `o_i` và mạng của nó,
  không thấy `o_j`, không thấy trạng thái toàn cục `s`, không liên lạc.

Ở đây: n = 81, mỗi bên; 21 action; `s` là grid 45×45×7; episode tối đa 500 bước.

---

## 2. CTDE — vì sao có mixer

**Centralized Training, Decentralized Execution.** Khi huấn luyện ta được phép dùng toàn bộ
thông tin; khi thực thi thì không.

Value-based MARL giải bài toán này bằng cách factorize: học **Q_i** cho từng agent (dùng được
local obs lúc chạy) và học một **mixer** biến chúng thành `Q_tot` (chỉ dùng lúc train):

```
Q_tot(s, a) ≈ f( Q_1(τ_1, a_1), …, Q_n(τ_n, a_n) ; s )
```

Mixer **không tồn tại lúc thực thi** ⇒ thêm bao nhiêu tham số cho mixer cũng không ảnh hưởng
chi phí chạy (đây là lý do overhead của mixer chỉ 3–6% thời gian train).

---

## 3. Điều kiện IGM — trái tim của mọi thuật toán factorize

**IGM (Individual-Global-Max):**

```
argmax_a Q_tot(s, a)  =  ( argmax_{a_1} Q_1(τ_1, ·),  …,  argmax_{a_n} Q_n(τ_n, ·) )
```

Ý nghĩa: nếu mỗi agent tự chọn action tốt nhất theo Q_i của mình thì đó cũng là **hành động
chung tối ưu**. Không có IGM thì "tối ưu cục bộ từng agent" ≠ "tối ưu chung" ⇒ thực thi phân
tán sẽ hỏng. IGM là điều kiện **đủ** (không cần thiết) cho thực thi phân tán tối ưu.

Các thuật toán khác nhau ở chỗ: **họ f trông như thế nào để vừa thoả IGM vừa giàu biểu diễn.**

---

## 4. Ba thế hệ

### 4.1 VDN — cộng tuyến tính
```
Q_tot = Σ_i Q_i
```
IGM hiển nhiên (tổng tách được). Nhược điểm: **không thể hiện credit phụ thuộc lẫn nhau** —
"chỉ khi cả 2 agent cùng đánh thì mới có giá trị" không biểu diễn được. Không dùng global state.

### 4.2 QMIX — monotonic mixing
```
Q_tot = f(Q_1, …, Q_n; s),   với   ∂Q_tot/∂Q_i ≥ 0
```
Hàm f được sinh bởi hypernetwork từ `s`, trọng số lấy giá trị tuyệt đối để đảm bảo đơn điệu.

**IGM:** nếu Q_tot đơn điệu tăng theo từng Q_i thì tăng Q_i (giữ nguyên phần còn lại) không bao
giờ làm Q_tot giảm ⇒ profile argmax cục bộ là argmax toàn cục.

**Điểm mạnh:** điều kiện hoá được vào `s` (trạng thái đội) và không chỉ cộng.
**Điểm yếu:** tính đơn điệu **hạn chế lớp hàm biểu diễn được**. Ví dụ cổ điển: nếu một phối hợp
chỉ tốt khi *đồng thời* hai agent làm X, còn làm một mình thì phải giảm giá trị agent kia — quan
hệ đó là phi đơn điệu, QMIX không biểu diễn được.

### 4.3 QPLEX — duplex dueling (thuật toán ta dùng)

Tách mỗi Q_i thành **value + advantage** (giống Dueling DQN, nhưng áp cho từng agent):

```
V_i(τ_i)      = max_{a_i} Q_i(τ_i, a_i)          ← giá trị tốt nhất của agent i
A_i(τ_i, a_i) = Q_i(τ_i, a_i) − V_i(τ_i) ≤ 0     ← "kém bao nhiêu so với tốt nhất"

V_tot = Σ_i w_i(s) · V_i + b(s)
A_tot = Σ_i λ_i(s) · A_i
Q_tot = V_tot + A_tot
```

với `λ_i(s) ≥ 0` (trong code: `lam = lam_floor + relu(hypernet(s))`, chặn trên 2.0).

**Chứng minh IGM (câu hỏi interview hay gặp — nhớ được):**
1. `A_i ≤ 0` với mọi action, và `A_i = 0` **đúng khi** `a_i = argmax Q_i`.
2. `V_tot` chỉ phụ thuộc τ (không phụ thuộc `a`) — vì `V_i = max` đã lấy sẵn.
3. Với `λ_i ≥ 0`: nếu một agent chọn action không tối ưu thì `A_i < 0` ⇒ `λ_i A_i < 0` ⇒ `Q_tot < V_tot`.
4. Lấy `a* = (argmax Q_1, …, argmax Q_n)` thì mọi `A_i = 0` ⇒ `Q_tot(a*) = V_tot` — bằng giá trị lớn nhất có thể.
5. Vậy `a*` là argmax toàn cục ⇒ **IGM thoả với mọi `λ_i ≥ 0`**, không cần điều kiện đơn điệu nào.

**Vì sao mạnh hơn QMIX:** IGM không còn bị ràng buộc bởi tính đơn điệu của *giá trị*; phần
advantage được đánh trọng số `λ_i(s)` tuỳ trạng thái nên có thể "trừng phạt" mạnh/nhẹ việc lệch
khỏi action tốt của từng agent — tức học credit assignment chi tiết hơn. Về lý thuyết QPLEX
(duPLEX form) được chứng minh **IGM-complete** khi λ không bị chặn: về nguyên tắc biểu diễn được
mọi `Q_tot` thoả IGM. Nếu chặn λ (như ta clamp ≤ 2.0 để ổn định) thì mất một phần biểu diễn —
đánh đổi đã được kiểm chứng bằng thực nghiệm.

**Quan hệ bao hàm:** VDN ⊂ QMIX ⊂ QPLEX (về lớp hàm biểu diễn được, dưới IGM).

---

## 5. Lan truyền tín hiệu học (TD)

Với `Q_tot` factorized, cập nhật theo TD như DQN:

```
L = E[ ( Q_tot(s, a) − y )² ]
y = r_team + γ · (1 − done) · Q̂_tot( s', a' )
```

**Các chi tiết bắt buộc phải biết vì sẽ bị hỏi:**

| Thành phần | Vì sao |
|---|---|
| **Target network** `Q̂` | Tránh "đuổi theo đuôi chính mình" — target phụ thuộc tham số đang học gây dao động/phân kỳ |
| **Double-Q** | `a' = argmax Q_online`, `y = r + γ·Q̂(a')` — tách chọn và đánh giá để giảm overestimation |
| **Replay buffer** | Phá tương quan giữa các transition liên tiếp; dùng lại dữ liệu nhiều lần |
| **ε-greedy** | Khám phá; ε giảm dần để chuyển khai thác |
| **Truncation vs termination** | Hết `max_cycles` **không phải** trạng thái kết thúc ⇒ vẫn phải bootstrap `γV(s')`; đánh dấu `done=1` cho buffer nhưng cộng `γ·Q̂(s')` vào thưởng. Nếu quên ⇒ agent không học được giá trị của việc sống sót |
| **Aux per-agent TD** | Thưởng đội là trung bình nên không biết "ai giết, ai chết"; thêm TD riêng cho từng agent để tách credit |
| **Gradient clipping / target clamp** | Ở scale 81 agent, target chạy trốn rất nhanh (ta đo được `q_tot = −61`); clamp target ±10 vì return hợp lệ trong ±5 |

**Hai lối phân kỳ giá trị (đã gặp thật):**
1. **λ lớn + `A_i` âm** trong lúc ε-exploration ⇒ `Q_tot` bị kéo xuống có hệ thống
   (`λ·A` với A ~ −5, λ = 0.25 ⇒ −1.25 mỗi agent).
2. **Không clamp target + bootstrapping** ⇒ target bị đẩy xa dần mỗi vòng.
Cả hai cộng với Double-Q (thiên đánh giá thấp) tạo vòng phản hồi âm.

**Thumpy: λ collapse.** Nếu `λ → 0` thì `A_tot → 0` và `Q_tot ≈ V_tot = Σ w_i max Q_i` ⇒ mixer
thoái hoá thành "tổng có trọng số của max" — mất khả năng phân biệt action ⇒ action profile
degenerate (ta đo được 89% một action). Sửa: `λ = floor + relu(·)`.

---

## 6. Vì sao chọn QPLEX (chứ không IQL, VDN, QTRAN, WQMIX)

| Thuật toán | Vấn đề |
|---|---|
| **IQL** (independent Q-learning) | Mỗi agent học như môi trường tĩnh ⇒ vi phạm giả định Markov (đối thủ/đồng đội đang học). Đề bài yêu cầu **factorisation thật** nên IQL không đủ |
| **VDN** | Quá hạn chế (chỉ cộng); ta cần credit ≠ tuyến tính |
| **QMIX** | Đơn điệu ⇒ mất lớp hàm phối hợp phi đơn điệu; vẫn được coi là baseline mạnh |
| **QTRAN / WQMIX** | QTRAN cần tối ưu hai vòng, khó hội tụ; WQMIX hướng tới vấn đề *weighted projection* (giá trị mẫu quan trọng) — không phải vấn đề của bài này |
| **QPLEX** | Vừa IGM-complete, vừa điều kiện hoá vào `s`, vừa tách value/advantage ⇒ expressiveness cao nhất trong nhóm IGM-đảm bảo |

---

## 7. Liên hệ code của mình (phải nói được từng dòng)

| Khái niệm | Trong code |
|---|---|
| `Q_i` | `AgentQ` → `(N, 21)` Q-value; feature 256-d cho mixer |
| `V_i, A_i, λ_i` | Trong `QPlexMixer.heads`: `v = w·max_q + b` với `w = |w_net|`; `lam = lam_floor + relu(lam_net)` clamp ≤ 2; `adv = q_taken − q_max ≤ 0` |
| `Q_tot` | `q_tot = mean(v) + mean(lam·adv)` |
| Mixer thấy gì | `StateEncoder(global_state 45×45×7)` sinh trọng số, + feature 256-d từng agent |
| Thực thi | mỗi agent `argmax_a Q_i(τ_i, ·)` — **mixer không cần** |
| Xuất policy | `QToLogits`: nhận Q (21), trả one-hot × 25 để tương thích interface logits của starter; **quyết định vẫn là argmax Q** |
| Observation | `(N,13,13,7)`, layout `[row=y, col=x, ch]`; kênh: obstacle, my_team, my_team_hp, enemy, enemy_hp, red_zone, green_zone |
| Mirroring | env đã mirror obs + action cho blue (`MIRROR_ACTION`) ⇒ **một** policy chơi được cả 2 bên, không cần wrapper lật thêm |

**Siêu tham số cuối (v3):** γ=0.99, lr=2e-4 (×0.3 sau 50% budget), batch 8, replay 1024,
update mỗi 4 bước, target mỗi 150, ε 1.0→0.05 trong 50k, `aux_coef=0.15`, `target_clip=10`,
`lam_floor` 0.05 (easy) / 0.25 (hard), clamp λ ≤ 2.

---

## 8. Vì sao value-based thua policy-based ở đây (MAPPO 0.976 vs QPLEX 0.962)

Trung thực mà nói, đây là phần dễ bị hỏi khó nhất. Các lý do có căn cứ:

1. **Data reuse.** Ta đo được: 1 update mỗi 4 bước, batch 8 ⇒ mỗi transition chỉ được học **2 lần**.
   PPO dùng 4 epoch × ~10 minibatch trên mỗi rollout ⇒ ~16 lượt. Cùng 55 phút, PPO "vắt" dữ liệu
   gấp ~8 lần.
2. **Off-policy = lệ thuộc replay cũ.** Với 81 agent và policy đang đổi nhanh, replay sinh ra phân
   phối lệch ⇒ target không nhất quán.
3. **Bootstrapping nhiều tầng.** Q-value phải lan truyền +5/-1 qua 500 bước; PPO dùng return
   Monte-Carlo/GAE nên không bị lỗi bootstrap tích luỹ.
4. **Action space rời rạc 21 nhưng reward thưa.** Policy gradient + entropy regularization khám phá
   hiệu quả hơn ε-greedy đều 21 action.

**Nhưng value-based có lợi thế riêng:** thực thi nhẹ (mỗi agent một argmax, không cần policy
network riêng), sample-efficient hơn khi transition đắt, và **factorisation cho phép mixer dùng
global state** — thứ policy thuần per-agent không có.

---

## 9. Bộ câu hỏi interview và câu trả lời ngắn

**Q1. Vì sao cần IGM?**
Vì lúc chạy không ai thấy Q_tot. Mỗi agent chỉ có Q_i. Nếu argmax cục bộ không trùng argmax toàn
cục thì profile thực thi không tối ưu.

**Q2. QMIX đảm bảo IGM thế nào và trả giá gì?**
Ép `∂Q_tot/∂Q_i ≥ 0` ⇒ tăng Q_i không làm giảm Q_tot. Cái giá: lớp hàm bị hạn chế — không biểu
diễn được phối hợp cần quan hệ phi đơn điệu.

**Q3. Chứng minh QPLEX thoả IGM.**
(xem mục 4.3 — 5 bước). Điểm mấu chốt: `A_i ≤ 0`, `λ_i ≥ 0`, `V_tot` không phụ thuộc action ⇒
`Q_tot ≤ V_tot` và đạt `V_tot` đúng tại profile argmax cục bộ.

**Q4. Vì sao λ phải ≥ 0?**
Nếu λ < 0 thì `λ·A` dương khi agent lệch khỏi action tốt ⇒ khuyến khích hành vi xấu ⇒ IGM vỡ.

**Q5. Vì sao mixer cần global state?**
Giá trị của một action phụ thuộc bối cảnh đội (đang trong red zone, còn bao nhiêu quân…). Không có
state thì trọng số và bias không thích nghi được theo tình huống.

**Q6. Double-Q để làm gì?**
`max` trong target gây overestimation; Double-Q tách chọn (online) và đánh giá (target).

**Q7. Vì sao phải xử lý truncation riêng?**
Hết 500 bước không phải trạng thái kết thúc. Nếu đánh dấu terminal mà vẫn không bootstrap thì giá
trị của "còn sống" bị đặt bằng 0 ⇒ agent học sai.

**Q8. λ collapse là gì, ảnh hưởng gì?**
λ về 0 ⇒ `A_tot` biến mất ⇒ mixer chỉ còn `Σ w_i max Q_i`, không phân biệt action ⇒ policy
degenerate. Vì vậy cần floor, và floor phải theo setting.

**Q9. Vì sao phải clamp target?**
Return hợp lệ nằm trong ±5; target −61 là trôi số học. Clamp chặn vòng phản hồi âm (đã đo `q_tot`
phân kỳ −61 và `td` spike 8.78).

**Q10. Vì sao warm-start ảnh hưởng đến "tính cách" policy?**
Đo được: warm-start từ easy tốt ⇒ hard thận trọng (kill 12.5); từ easy tệ ⇒ hard hung hăng
(kill 80.8); bỏ warm-start ⇒ hard 89.1. Khởi tạo quyết định basin tối ưu mà SGD rơi vào.

**Q11. Vì sao dùng aux TD per-agent khi đã có TD đội?**
TD đội chỉ nói "cả đội được +5"; aux TD nói "agent này được +5 vì nó giết". Đây là biến "tấn công
rồi chết" thành "tấn công và sống" (death 100% → 28.1%).

**Q12. Vì sao không học joint Q trực tiếp?**
Không gian joint action là `21^81` — bất khả thi. Factorisation đưa về `O(n · 21)`.

**Q13. Vì sao checkpoint selection lại quan trọng đến vậy?**
Vì training 55 phút không đơn điệu: policy đỉnh ở 10–20% budget rồi thoái hoá. Đo được ở v2:
đỉnh `kill10` 81% ở ~15k step, model xuất ra chỉ kill 9.8%. Chọn đúng checkpoint mang lại
nhiều điểm hơn mọi thay đổi kiến trúc đã thử.
