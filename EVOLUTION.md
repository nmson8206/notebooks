# Quá trình thiết kế và tối ưu QPLEX — từ baseline tới v3

Ghi chép trung thực toàn bộ chuỗi thử nghiệm của nhánh **value-based** (QPLEX), kể cả các
hướng đã thất bại. Mỗi mục gồm: **giả thuyết → thay đổi → bằng chứng → kết quả → vấn đề mới**.

Số liệu dùng chung: 6 dòng của Subtask A, đo trên 20 episode (easy) / 50 episode (hard).
Cột "SB" là proxy điểm Subtask B cho setting hard:
`SB = 0.8·(W + 0.5·D) + 0.2·(k − d + 100)/200`, với W,D là win/draw và k,d là kill%/death%.

---

## 0. Bảng kết quả toàn chuỗi (hard vs base policy)

| Bản | Thay đổi chính | win% | kill% | death% | K/D | SB proxy |
|---|---|---|---|---|---|---|
| baseline | QPLEX trần, đối thủ random | 10 | 1.1 | 3.6 | 0.31 | 0.18 |
| arch | + aux TD per-agent, + Double-Q | 76 | 11.3 | 6.2 | 1.82 | 0.80 |
| engage | shaping: march gated, heal gated, hp_loss | — | — | — | — | (nhánh shaping) |
| final | aux 0.15, λ floor 0.25, phạt đánh ô trống | **100** | 80.8 | 34.3 | 2.36 | 0.947 |
| combo | λ floor riêng từng setting (0.05/0.25) | 92 | 12.5 | 5.4 | 2.33 | 0.875 |
| nowarmstart | bỏ warm-start cho hard | 100 | 89.1 | 32.9 | 2.71 | 0.956 |
| fixed | + clamp target ±10, λ ≤ 2 | 88 | 89.4 | 59.4 | 1.51 | 0.834 |
| v2 | port representation của MAPPO | 4 | 36.6 | 83.4 | 0.44 | 0.085 |
| **v3** | 20 checkpoint + self-play tournament + lr decay | **100** | **96.0** | **33.7** | **2.85** | **0.962** |
| *MAPPO (tham chiếu)* | *policy-based* | *100* | *99.8* | *24.3* | *4.11* | *0.976* |

---

## 1. Baseline — QPLEX "trần"

**Kiến trúc.** `AgentQ` dùng chung: `Conv(7→32,3) → ReLU → Conv(32→32,3) → ReLU → FC(2592→256) → FC(256→21)`.
`QPlexMixer`: `StateEncoder` (2 conv + FC) sinh trọng số; mỗi agent có head `V_i = w_i·max_a q_i + b_i`
và `λ_i = relu(·)`; `A_i = q_i − max_a q_i ≤ 0`; `Q_tot = mean(V_i) + mean(λ_i·A_i)`.
Đây là duplex-dueling của QPLEX, thoả IGM nên `argmax` phân tán trùng `argmax` tập trung.

**Huấn luyện.** 1-step TD trên thưởng đội `sum(r_i)/81`; ε-greedy 1.0→0.05 trong 50k step;
replay 1024, batch 8, 1 update mỗi 4 bước, target copy mỗi 150 update; γ=0.99, lr 2e-4.

**Kết quả.** easy vs base: win 0%, kill 58.6%, death **100%**, K/D 0.59. hard: win 10%, kill 1.1%.

**Chẩn đoán.**
- easy: *học được tấn công nhưng trao đổi bất lợi* — giết 58.6% quân địch nhưng mất sạch quân mình.
  Tín hiệu thưởng duy nhất là trung bình đội, nên không ai "chịu trách nhiệm" cho cái chết của chính mình.
- easy thắng do *sống sót*: `death 100%` mà vẫn 0% win ⇒ thua theo luật đếm quân.
- hard gần như không học: `kill 1.1%`.

**Vấn đề mở ra:** (a) credit assignment yếu, (b) đối thủ random quá yếu để học hành vi chiến đấu,
(c) thưởng thưa (kill +5, death −1) không đủ dẫn đường.

---

## 2. League đối thủ — đổi "đối thủ" trước khi đổi thuật toán

**Giả thuyết.** Với đối thủ random, "đứng yên" cũng là policy tối ưu gần đúng: không ai bị giết,
trận hoà ở 500 bước là kết quả tốt. Policy học cách *thụ động* vì phần thưởng khuyến khích điều đó.

**Thay đổi.** 5 bot scripted (kiting, deathball, tactical, cohesive, rush) + self-play PFSP.
- `p_random_start=0.70 → p_random_end=0.05` tại 30% budget;
- `bot_noise_start=0.75` giảm tuyến tính về 0 tại 35% (bot chơi full sức từ bước 0 đã quét sạch quân chưa
  huấn luyện: `death10=100%`, `len10≈50`);
- PFSP: snapshot cũ được chọn theo `(1 − win_rate + 0.15)^1.5`;
- `pool_size=8`, `snapshot_every_episodes=10`.

**Vì sao bot mạnh hơn base policy.** Đo được: bot giết policy 90–100%; policy (sau này) đánh base 100%
⇒ bot là *bài kiểm tra khó hơn* base. Học được với bot thì chuyển sang base tốt.

**Bài học phụ:** PFSP chỉ dùng win-rate nên *thưởng cho việc câu giờ*; sau này ghi nhận là điểm cần sửa.

---

## 3. `arch` — sửa credit assignment (aux TD) + Double-Q

**Giả thuyết.** Mixer chỉ thấy `sum(r_i)/81`; một agent chết và một agent giết có tác động giống nhau
lên gradient. Nếu cho mỗi agent một **TD riêng** trên thưởng cá nhân thì tín hiệu +5 cho kẻ giết và
−1 cho kẻ chết sẽ tách ra.

**Thay đổi.**
- `aux_coef=0.5`: loss phụ `smooth_l1(q_i(a_i), r_i + γ·max q_i')` cho từng agent (song song với TD đội).
- `double_q=True`: online chọn action, target đánh giá action đó — giảm overestimation.

**Kết quả.** easy vs base **0% → 100%** win, death **100% → 28.1%**, K/D 0.59 → 2.12.
hard: 10% → 76% win, kill 1.1 → 11.3.

**Kết luận.** Đây là thay đổi *học* quan trọng nhất: biến "tấn công rồi chết" thành "tấn công và sống".

**Vấn đề còn lại (đo được, đều có số).**
1. `aux_loss` 0.1–0.8 trong khi `td_loss` 0.001–0.05 ⇒ **aux áp đảo TD ~100×**.
2. `λ` kẹt ở floor 0.05 ⇒ mixer thoái hoá về `Q_tot ≈ V_tot`, mất khả năng phân biệt action.
3. Action profile easy `{15: 0.891}` — **degenerate**, một action chiếm 89%.
4. hard `q_tot` 9 → −5.9 với `td` spike 1.05 — bất ổn định giá trị.

---

## 4. Lỗi hệ thống đã sửa trong quá trình (không phải "phiên bản" mà là bug)

| Bug | Biểu hiện | Sửa |
|---|---|---|
| **λ collapse** | `lam 0.94 → 0.00`, `q_tot == v_tot` | `λ = lam_floor + relu(·)`, floor 0.05, áp cho cả target mixer |
| **Truncation không bootstrap** | `max_cycles` kết thúc nhưng `env.agents` rỗng ⇒ next-obs bị mask hết, không có `γV(s')` | `stack_obs(nxt, R, set(nxt.keys()))` và gộp `γ·V(s')` vào thưởng, đặt `ends=1` (kiểm chứng: `obs=162 truncs=162 env.agents=0`) |
| **March bonus rò vào action đánh** | attack ô trống được +0.02, triệt tiêu phạt −0.01 | Gắn `moving = actions < 13`, unit test: `attack empty −0.0082 / attack hit −0.0042 / move right +0.0158` |
| **Bot full sức từ bước 0** | `death10=100%`, `len10≈50` | `bot_noise_start=0.75 → 0` |
| **Checkpoint cuối không lưu** | while-loop thoát trước 100% | lưu tường minh `ckpt_{setting}_100.pt` |
| **`_BlueCanonicalWrapper` lật 2 lần** | bot blue đi lùi: x 34→41 (wrapped) vs 34→22 (raw) | **không port** sang nhánh value-based |
| **Checkpoint cũ lẫn kiến trúc** | re-run cùng session ⇒ loader đọc nhầm file của bản khác | dọn `ckpt_<setting>_*.pt` ở đầu mỗi lần train |

---

## 5. `engage` — vòng lặp trên reward shaping

**Giả thuyết.** 3 khiếm khuyết của shaping hiện tại:
(i) reward trả tiền cho *rút lui* (kiting) nên policy học câu giờ;
(ii) không có tín hiệu tiến lên khi chưa thấy địch ⇒ đứng yên;
(iii) `march` bonus bị tính cho cả action tấn công.

**Thay đổi.** Gắn `march` vào action di chuyển, gắn `heal` vào điều kiện *nhìn thấy địch*, thêm
`hp_loss_coef`. Nhánh này là nơi thử shaping; các thay đổi giữ lại được chuyển vào `final`.

---

## 6. `final` — rebalance aux, nâng λ floor, phạt đánh trượt

**Thay đổi (3 giả thuyết độc lập).**
1. `aux_coef 0.5 → 0.15` — vì aux đang áp đảo TD 100×.
2. `lam_floor 0.05 → 0.25` — vì λ kẹt ở floor làm mixer mất tác dụng; QPLEX chỉ có ý nghĩa khi
   `mean(λ·A)` thực sự đóng góp vào Q_tot.
3. `empty_attack_penalty=0.010` — policy đánh vào ô trống để "tiêu thụ" action, lãng phí lượt.
   Phạt đánh trượt buộc phải ngắm, thưởng kill vẫn giữ nguyên nên không triệt tiêu tấn công.

**Kết quả.** hard **bùng nổ**: win 100%, kill **11.3 → 80.8%**, K/D 1.82 → 2.36.
Nhưng easy **sụp**: win 5%, kill 17.5%, K/D 0.59.

**Chẩn đoán từ training log.**
```
109k  q_tot=  -0.9   td=0.04
110k  q_tot= -21.7   td=2.19
123k  q_tot= -54.4   td=8.78
133k  q_tot= -61.2   td=7.37     (ở run nowarmstart)
```
`λ` kẹt 0.25; `A_i = q_taken − q_max` rất âm trong lúc ε-exploration; `λ·A` kéo Q_tot xuống có hệ
thống; Double-Q cũng thiên thấp ⇒ vòng phản hồi âm. Easy (25 phút, không warm-start) không có điểm
tựa để bật lại; hard (30 phút, warm-start) chịu được.

⇒ **Không phải λ floor sai, mà là dùng *một* floor cho hai setting có điều kiện rất khác nhau.**

---

## 7. `combo` — λ floor theo setting

**Thay đổi.** `lam_floor_easy=0.05` (25 phút, không warm-start, dễ bất ổn) và
`lam_floor_hard=0.25` (35 phút, warm-start, chịu được term advantage mạnh). Thêm mốc checkpoint 10%,
ghi log ra `/kaggle/working/train_log.txt`.

**Kết quả.** easy 100% win, kill 15.6, death **6.3** (K/D 2.47) — hết phân kỳ (`q_tot` âm nhất −1.7,
`λ` hiếm khi chạm sàn, action profile `{12:0.23, 7:0.21, 0:0.20}` — hết degenerate).
hard 92% win, kill 12.5, death 5.4, K/D 2.33.

**Vấn đề mới.** Hard **giết quá ít** (12.5%) — thắng nhờ sống sót, SB proxy chỉ 0.875. Và khi tính
điểm Subtask B mới thấy: **20% điểm là hạng kill−death**, nên "thận trọng" làm mất điểm.

---

## 8. `nowarmstart` — warm-start kéo hard về phía thận trọng

**Giả thuyết.** `final` warm-start từ một easy *tệ* lại cho hard *hung hăng* (kill 80.8);
`combo` warm-start từ một easy *tốt* lại cho hard *thận trọng* (kill 12.5). Nếu đúng thì warm-start
đang truyền tính cách của easy sang hard.

**Thay đổi.** `WARMSTART_HARD_FROM_EASY = False` — chỉ một dòng.

**Kết quả.** hard **100% win, kill 89.1%, death 32.9%, K/D 2.71** (SB 0.956) ⇒ giả thuyết đúng.
Nhưng easy của run này phân kỳ (`q_tot −61`) ⇒ easy 0% win.

**Phát hiện quan trọng về tái lập.** `combo` và `nowarmstart` **cùng code easy, cùng seed** nhưng log
khác nhau ngay từ step 1000 (`win10` 0.50 vs 0.25). Nguyên nhân: trên GPU, conv/cuDNN **không tất định
bit-wise** ⇒ mỗi run là một draw. Hệ quả: không được quy mọi chênh lệch về đúng một biến; và
**checkpoint selection trở thành thành phần bắt buộc**, không phải trang trí.

---

## 9. `fixed` — chặn phân kỳ bằng clamp

**Giả thuyết.** Giá trị chỉ có hai lối để chạy trốn: **TD target** và **λ**. Return hợp lệ nằm trong
±5 (kill +5, death −1, shaping ±0.1/bước), nên target −61 là trôi số học, không phải tín hiệu.

**Thay đổi.** `td_target` và `aux_target` clamp về ±10; `λ = clamp(λ, floor, 2.0)`.

**Kết quả.** easy **100% win, kill 99.0%, death 38.5%, K/D 2.57** — quét sạch quân base trong 299 bước.
Đây là thay đổi hiệu quả nhất tính trên một dòng code.
hard: 88% win, kill 89.4, death **59.4**, K/D 1.51 — trở nên liều.

**Đánh đổi.** Kill ↑ thì death ↑. SB hard 0.834 < nowarmstart 0.956 ⇒ "giết nhiều nhưng chết nhiều"
không tốt hơn "giết nhiều mà chết ít".

---

## 10. `v2` — thử port representation từ MAPPO (THẤT BẠI, giữ lại làm bằng chứng)

**Giả thuyết.** Cùng môi trường, MAPPO đạt 100% vs base còn QPLEX 0% vs bot; khác biệt lớn nhất về
*năng lực biểu diễn*: MAPPO dùng 18 kênh (7 thô + 11 tactical), ring features (mean theo 4 bán kính +
4 hướng), action-conditional head. Representation trực giao với luật học ⇒ port được.

**Thay đổi.** `AgentQ` mới: 18 kênh, ring 56→64, `q(a) = f(feature ô đích + action embedding, context)`.

**Kết quả.** **Tệ hơn hẳn.** easy 20% win / 80% draw / kill 1.0 / death 0.0 (học "không đánh nhau");
hard 4% win / kill 36.6 / death 83.4. Tốc độ −34% (72.6 vs 109.7 step/s).

**Chẩn đoán (3 nguyên nhân, đều kiểm chứng được).**
1. **Chi phí:** ước tính FLOP gần bằng (1.72 vs 1.65 M MAC/agent) nhưng thực tế chậm 34% vì
   `GroupNorm`, gather theo action và nhiều op nhỏ — CPU/GPU đều trả giá overhead, không chỉ FLOP.
2. **`kill10` giảm KHÔNG phải quên:** easy 15k step kill10=81.4% (mix random ~50%) → 108k kill10=16.8%
   (mix random ~5%). Đối thủ khó lên, không phải policy thoái hoá.
3. **Nút thắt thật = checkpoint selection:** đỉnh của run ở ~15k step, nhưng mốc lưu là 10% (≈11k) và
   25% (≈27k) ⇒ **đỉnh không được lưu**. Và công thức chọn cũ `2·(vs bot) + 0.5·(vs random)` bị **bão
   hoà**: mọi checkpoint đều thắng random ~100%, chết trước bot ~100% ⇒ hiệu số luôn ≈ −0.25, không
   phân biệt được tốt/xấu. Model xuất ra kill 9.8% trong khi training đạt 81%.

---

## 11. `v3` — sửa quy trình đo và chọn, không sửa thuật toán

**Giả thuyết.** 5 run liên tiếp (combo/final/nowarmstart/fixed/v2) đều học policy tốt ở 10–20% budget
rồi thoái hoá, và mốc checkpoint thô đã ném đi chính policy đó ⇒ sửa *quy trình* sẽ có tác dụng lớn hơn
mọi thay đổi kiến trúc.

**Thay đổi.**
1. **20 checkpoint** (mỗi 5% budget) thay 5 mốc ⇒ bắt được đỉnh ở 10–20%.
2. **Chọn bằng self-play tournament**: mỗi checkpoint đấu 3 checkpoint tham chiếu (30%/60%/100% của run)
   + random + kite; `score = mean(win + 0.5·kill − 0.5·death)`. Self-play phân biệt được vì cả hai bên
   đều là policy đã train — kiểm chứng ở smoke: hai checkpoint chênh 0.52 điểm, trong khi công thức cũ
   cho cả hai ≈ −0.25.
3. **`lr × 0.3` sau 50% budget** — chặn pha tự phá nửa sau.
4. Dọn `ckpt_<setting>_*.pt` cũ ở đầu mỗi lần train (re-run cùng session Kaggle từng làm loader đọc
   nhầm checkpoint của kiến trúc khác).

**Kết quả.** hard **100% win, kill 96.0%, death 33.7%, K/D 2.85** (SB **0.962**);
easy 100% win / kill 100.0% / death 58.4 / K/D 1.71; transfer 76% win / kill 92.7%.
Khoảng cách tới MAPPO (0.976) còn **0.014**.

---

## 12. Tổng hợp theo chủ đề (dùng cho phần "CTDE design choices" của report)

### 12.1 Credit assignment
- TD đội (mixer) **+ TD per-agent (aux)** ⇒ giải quyết "ai chịu trách nhiệm cho cái chết của mình".
- Double-Q giảm overestimation; nhưng khi cộng với `λ` lớn thì bias thấp bị khuếch đại (bài học từ `final`).

### 12.2 Stability
- `λ` floor chống collapse mixer; floor **phải theo setting**.
- Clamp target ±10 và `λ ≤ 2` chống phân kỳ giá trị — **bắt buộc** ở scale 81 agent.
- lr decay 0.3 sau nửa budget.

### 12.3 Reward shaping (10 term)
`march` (chỉ action di chuyển), `heal` (chỉ khi thấy địch), `hp_loss`, `kill_bonus`, `retreat_penalty`,
`empty_attack_penalty`, `focus_fire`, `cohesion`, `advance`, `no_enemy_stall` — mỗi term đều có
unit test và đều có điều kiện gắn để không rò sang action khác.

### 12.4 Opponents (4 tầng)
random (bootstrap) → 5 bot scripted (khó hơn base) → self-play PFSP (chống overfit) → bot noise decay.

### 12.5 Evaluation / selection
20 checkpoint + self-play tournament + collapse detector (action profile >80% một action = degenerate).
**Bài học lớn nhất của cả dự án**: phần lớn thời gian huấn luyện tạo ra policy *tệ hơn* một checkpoint
sớm; đóng góp thực sự nằm ở việc đo và giữ lấy đỉnh.

---

## 13. Những gì **chưa** quy được công (phải nói rõ trong report)

- `baseline → arch` đổi **hai** thứ cùng lúc (league + aux TD) ⇒ chưa tách được đóng góp riêng.
  Ba ablation (`noshaping`, `nozones`, `randomopp`) sẽ trả lời phần opponent; phần aux TD cần một
  ablation riêng (`aux_coef=0`) nếu còn thời gian.
- Variance giữa các run lớn (GPU non-determinism) ⇒ mọi so sánh một-run phải đọc kèm cảnh báo này.
- `v2` cho thấy representation **không** phải nút thắt trong ngân sách 55 phút, nhưng chưa chứng minh
  được rằng nó vô dụng khi có nhiều compute hơn.
- 0% win trước mọi bot scripted ở *tất cả* các bản — trần năng lực của QPLEX ở 81 agent trong setting này,
  và cũng là giới hạn của toàn bộ nhánh value-based so với MAPPO.
