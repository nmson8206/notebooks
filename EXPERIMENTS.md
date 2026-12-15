# Value-based track — experiment log

Hai người cùng làm value-based. Mỗi thay đổi = 1 run 55 phút, có thể chạy song song 2 account
Kaggle. Chỉ merge vào notebook chính cái thắng A/B.

## 1. Protocol cố định (không đổi giữa các run)

| Hạng mục | Giá trị |
|---|---|
| Notebook chính (tích hợp) | `value-based-baseline.ipynb` — ALG_NAME `qplex` |
| Notebook nhánh kiến trúc | `value-based-arch.ipynb` — ALG_NAME `qplex_arch` (aux TD + Double-Q) |
| Train | `SMOKE_TEST=False`, easy 25' + hard 30', seeds `{'easy':123,'hard':456}` |
| Evaluate | `EVAL_SEED=2026_12_16`, official `evaluate()`, 20/50/50 episode, đối thủ `random` + `base_policy` |
| Metric báo cáo | win%, draw%, kill%, death%, K/D, len trung bình |
| Metric để theo dõi trong lúc train | `kill10`, `death10`, `len10`, `td`, `aux` (nhánh arch), `pool` |
| Nhiễu | 50 episode ⇒ CI ±13%. Chỉ kết luận khi chênh **> 10 điểm %** hoặc lặp lại ở 2 seed |
| Trước mỗi thay đổi | copy `.pt` + notebook sang tên khác (không bao giờ để run lỗi xoá bản tốt) |

## 2. Bảng run (điền sau mỗi run)

| # | ngày | người | notebook | thay đổi so với #trước | seed | train s | easy: win/kill/death vs random | vs base | hard: vs random | vs base | ghi chú |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | | | baseline | VDN cũ (trước khi port) | 123/456 | 3301 | 100/86/0.8 | 0/10/100 | 100/73/5 | 0/1/95 | mốc lịch sử |
| 1 | | | baseline | + shaping (5c) | | | | | | | |
| 2 | | | baseline | + pool 5 bot + PFSP | | | | | | | |
| 3 | | | arch | + aux per-agent TD (0.5) | | | | | | | |
| 4 | | | arch | + double_q=True | | | | | | | |
| 5 | | | baseline | shaping tắt (`VALUE_SHAPING['enable']=False`) | | | | | | | ablation bắt buộc |
| 6 | | | baseline | opponent=random (tắt curriculum) | | | | | | | ablation bắt buộc |
| 7 | | | baseline | bỏ 2 kênh zone khỏi obs | | | | | | | ablation bắt buộc |

## 2b. Findings (ghi lại sau mỗi lần đọc log)
### Run #1 — shaping + 5 bot + PFSP, 3298 s, 2026-12-08

| | easy | hard |
|---|---|---|
| steps | 160 556 (1499 s ≈ 107 step/s) | 191 837 (1799 s) |
| kill10 | 1.5% → **đỉnh 20% ở 27–31k** → 0.5% cuối | 1.9% → đỉnh 16.7% (166k) → 0–4% cuối |
| death10 | 76% → 11% (77k) → 80–90% cuối | 0.6% → 50–70% cuối |
| len10 | 224 → 455 (77k) → 137 cuối | 500 → 200–400 |
| q_tot | 0.10 → 1.40 | 0.10 → **14.9** (39k), td spike 0.084 |
| **lam** | 0.94 → 0.60 → 0.10 → **0.00** | 0.98 → 0.44 → 0.07 → **0.00** |
| opponent mix | random 75 / sp 209 / bot 277 | random 87 / sp 244 / bot 338 |

**Chẩn đoán:** `lam` (trọng số advantage của QPLEX) sụp về **0** ở cả hai setting. Khi đó
`Q_tot = V_tot = mean_i[w_i·max q_i + b_i]`, **không còn phụ thuộc hành động đang thực thi**
(`q_tot == v_tot` ở mọi dòng cuối), nên `q_i(a_i)` không còn gradient → policy trôi tự do.
Đỉnh `kill10` xuất hiện đúng lúc `lam ≈ 0.6` và sụp sau khi `lam → 0`: đây là **bệnh của mixer**,
không phải của reward shaping. Curriculum + shaping chạy đúng (opponent mix đủ 3 loại).

**Đã sửa:** `lam = relu(...)` → `lam = lam_floor + relu(...)` với `lam_floor=0.05`, áp cho cả
`mixer` và `target_mixer`; log in thêm `lam=... (min 0.05)`.

**Cần theo dõi ở run kế:** `lam` phải ≥ 0.05 suốt run; `kill10` phải tăng đơn điệu thay vì
đỉnh-rồi-sụp; `q_tot` của hard không vượt ~2–3.

**Eval của run #1 (bằng chứng policy cuối run đã thoái hoá):**

| Dòng | win | draw | kill% | death% | len |
|---|---|---|---|---|---|
| easy_to_easy vs random | 0% | **100%** | 0.0 | 0.0 | 500 |
| easy_to_easy vs base | 0% | **100%** | 0.0 | **0.0** | 500 |
| hard_to_hard vs random | 14% | 48% | 0.3 | 1.4 | 500 |
| hard_to_hard vs base | 0% | 58% | 0.0 | 6.4 | 493 |
| easy_to_hard vs random | 8% | 92% | 0.1 | 0.0 | 500 |
| easy_to_hard vs base | 0% | 92% | 0.0 | 0.2 | 500 |

Diễn giải: policy **thụ động/bỏ chạy** — không giết ai, không bị giết, draw 100%, episode
luôn 500 bước. Khớp với `λ=0`: chỉ còn `V_tot` nên policy tối ưu "không mất máu".

⚠️ Bất thường: với run VDN trước, cùng base policy giết sạch red trong 66 bước (death 100%).
Lần này death 0.0% ⇒ **base policy không tấn công**. Cần kiểm tra dòng `Staff base policy:`
trong output cell 4 — fallback `rglob('/kaggle/input')` có thể đã chọn nhầm file nếu attach
nhiều dataset có `base_policy_hard.pt`.

### Run #2 — λ floor 0.05 + checkpoint selection, 3301 s, 2026-12-09

| | easy | hard |
|---|---|---|
| steps | 164 450 (1499 s) | 188 959 (1799 s) |
| **lam** | 0.97 → 0.54 → **kẹp ở 0.05** từ ~41k | 1.02 → 0.75 → **kẹp ở 0.05** từ ~34k |
| kill10 | đỉnh **17–19%** (39–47k) → 3.7% cuối | 3% → **0.0% từ 36k, không hồi** |
| q_tot | 0.1 → 1.3 (ổn định) | 0.1 → **16.2** (40k), td spike 0.29 |
| vs bot (chọn ckpt) | thua 100%, chết 100%, ~46 bước | thua 100%, chết 100%, ~48 bước |
| action profile | `{5:0.56, 20:0.19, 1:0.17}` — 56% "đi sang trái" (lùi) | `{3:0.36, 9:0.25, 4:0.25}` |

**Đã sửa được:** λ không còn về 0 (floor hoạt động); checkpoint selection chọn đúng
`ckpt_easy_075` (kill 15.1% vs random) thay vì trọng số cuối; detector hoạt động.

**Hiểu lại một điểm:** `kill10` tụt không hẳn là policy thoái hoá — đối thủ trong run đổi dần
về self-play (easy: random 71, self-play 217, bot 280), nên kill% giảm là do **đối thủ khó lên**.
Bằng chứng: `ckpt_100` giết 17.6% vs random, cao hơn `ckpt_075` (15.1%). Vấn đề thật là
**hard sụp vì q_tot nổ 16** và **policy yếu trước bot** (chết 100% trong ~46 bước).

**Giả thuyết mới (đã sửa trong code):** `attack_penalty=-0.02` đánh thuế **mọi** hành động attack.
Với một scalar team: 81 agent cùng đánh ⇒ −0.02/bước ⇒ **−10/episode 500 bước**, trong khi quét
sạch 81 địch chỉ +5. Mixer chỉ có một tín hiệu nên "không đánh" là tối ưu ⇒ policy lùi (56%
action 5 = đi sang trái). Đã đổi `attack_penalty → 0.0`.

**Đã bật:** `double_q=True` cho nhánh arch (q_tot nổ 16 = overestimation của `max` trên 21 action).

**Eval run #2:**

| Dòng | win | draw | kill% | death% |
|---|---|---|---|---|
| easy_to_easy vs random | 100% | 0% | 17.8 | 0.7 |
| easy_to_easy vs base | 5% | 15% | 4.1 | 19.6 |
| hard_to_hard vs random | 16% | 80% | 1.2 | 0.4 |
| hard_to_hard vs base | 0% | 66% | 0.0 | 3.4 |
| **easy_to_hard vs random** | **100%** | 0% | **18.0** | 0.4 |
| **easy_to_hard vs base** | **14%** | 40% | **2.0** | 10.0 |

**Phát hiện quan trọng:** model train trên easy **đánh trên hard tốt hơn** model train trên hard
(18.0% vs 1.2% kill; 14% vs 0% win). Tức train hard từ đầu không chỉ phí budget mà còn **làm
policy tệ đi**. → Đã thêm `WARMSTART_HARD_FROM_EASY=True`, `WARMSTART_LR_SCALE=0.65`.

So với VDN cũ (death 95–100% vs base), ta không còn bị quét sạch, nhưng vẫn **không đánh**:
thua theo số quân sống. Nguyên nhân nghi vấn: `attack_penalty` (đã sửa) + thiếu credit assignment
per-agent (nhánh arch có aux TD).

### Run #3 (baseline: attack_penalty=0 + warm-start) & Run #4 (arch: + aux TD + double-Q) — 2026-12-09

| Dòng eval (win / kill% / death%) | baseline | **arch** | MAPPO |
|---|---|---|---|
| easy vs random | 100 / 75.7 / 1.4 | 100 / 99.5 / 0.0 | 100 / 100 / 0.0 |
| easy vs base | **0 / 58.6 / 100** (K/D 0.59, len 58) | **100 / 59.6 / 28.1** (K/D 2.12) | 95 / 90.8 / 41.4 |
| hard vs random | 100 / 10.9 / 0 | 100 / 66.9 / 0 | 100 / 100 / 0 |
| hard vs base | 10 / 1.1 / 3.6 | 76 / 11.3 / 6.2 (K/D 1.82) | 100 / 99.8 / 24.3 |
| easy→hard vs base | 0 / 46.6 / 97.6 | **94 / 38.8 / 23.7** (K/D 1.64) | 96 / 89.3 / 42.7 |

**Kết luận:** aux per-agent TD + double-Q biến "đánh đổi mạng" (baseline kill 58.6% nhưng chết 100%)
thành "đánh thắng" (arch kill 59.6%, chết 28.1%, thắng 100%). Value-based giờ ngang MAPPO ở easy.

**Ba vết còn lại của arch:**
1. `aux_loss` (0.1–0.8) lớn gấp ~100× `td_loss` (0.001–0.05) → mixer bị lấn át, λ kẹt ở floor.
2. Action profile easy `{15: 0.891}` — 89% một hướng tấn công (attack_penalty=0 → spam miễn phí).
3. Thua 100% trước `kite_flank` (death 99.7%) và mọi bot — chết với đối thủ biết né.

→ **`value-based-final.ipynb`**: `aux_coef 0.15`, `lam_floor 0.25`, phạt đánh ô trống −0.01
(hit vẫn free), port engage shaping (march bonus chỉ cho move, heal gated, hp_loss 0.04).

### Run #5 (final: aux 0.15, λ floor 0.25, phạt đánh ô trống, engage shaping) — 2026-12-09

| Dòng (win / kill% / death% / K/D) | baseline | arch | **final** |
|---|---|---|---|
| easy vs random | 100 / 75.7 / 1.4 / 53 | 100 / 99.5 / 0.0 / 1612 | 100 / 73.2 / 0.1 / 593 |
| **easy vs base** | 0 / 58.6 / 100 / 0.59 | **100 / 59.6 / 28.1 / 2.12** | **5 / 17.5 / 29.7 / 0.59** |
| hard vs random | 100 / 10.9 / 0 / 443 | 100 / 66.9 / 0 / 2709 | 100 / **100.0** / 0 / 4050 (len 293) |
| **hard vs base** | 10 / 1.1 / 3.6 / 0.31 | 76 / 11.3 / 6.2 / 1.82 | **100 / 80.8 / 34.3 / 2.36** |
| easy→hard vs base | 0 / 46.6 / 97.6 / 0.48 | 94 / 38.8 / 23.7 / 1.64 | 26 / 6.7 / 9.5 / 0.70 |

**Kết luận:** các thay đổi của bản final làm **hard tốt hơn hẳn** (kill 11.3% → 80.8%, win 76% → 100%,
K/D 1.82 → 2.36) nhưng **easy tệ đi** (win 100% → 5%, kill 59.6% → 17.5%).

→ Vì vậy **không nộp bản final**; bản `arch` cân bằng hơn (dòng yếu nhất 76% thay vì 5%).
Bản final giữ làm kết quả phụ trong report: *"λ floor 0.25 + phạt đánh ô trống + engage shaping
cho policy hard mạnh nhất trong tất cả các bản (100% win, kill 80.8%, K/D 2.36)"*.

**Giả thuyết cho easy:** λ floor 0.25 làm term advantage nặng gấp 5× lần (A_i = q_taken − q_max
có thể tới −5 khi giá trị lớn) → Q_tot bị chi phối bởi hình phạt hành động đã chơi → easy (25 phút,
không warm-start) không kịp hội tụ. Kiểm chứng rẻ nhất: `lam_floor=0.10`, giữ nguyên mọi thứ khác.

### Run #6 (combo: λ floor 0.05 easy / 0.25 hard, aux 0.15, phạt đánh ô trống, engage, checkpoint 10%) — 2026-12-09

| Dòng (win / draw / kill% / death% / K/D) | arch | final | **combo** | MAPPO |
|---|---|---|---|---|
| easy vs random | 100/-/99.5/0.0 | 100/-/73.2/0.1 | 100/-/54.6/0.0 | 100/-/100/0.0 |
| **easy vs base** | 100/0/59.6/28.1/2.12 | 5/0/17.5/29.7/0.59 | **100/0/15.6/6.3/2.47** | 95/0/90.8/41.4/2.19 |
| hard vs random | 100/-/66.9/0.0 | 100/-/100/0.0 | 100/-/78.6/0.0 | 100/-/100/0.0 |
| **hard vs base** | 76/22/11.3/6.2/1.82 | 100/0/80.8/34.3/2.36 | **92/8/12.5/5.4/2.33** | 100/0/99.8/24.3/4.11 |
| **easy→hard vs base** | 94/4/38.8/23.7/1.64 | 26/20/6.7/9.5/0.70 | **72/16/11.8/6.7/1.76** | 96/4/89.3/42.7/2.09 |

**Giả thuyết λ floor được xác nhận:** ở final (λ=0.25 cho cả hai), `q_tot` easy phân kỳ tới **−18.1** và
`td` spike **1.14**; ở combo (λ=0.05 cho easy) `q_tot` chỉ dao động quanh 0.2–3.5, âm nhẹ nhất −1.7,
`td` spike tối đa 0.18. λ hiếm khi chạm sàn ⇒ mixer còn học được.

**Sửa được 3 vết của final:**
- `death%` vs base: 29.7 → **6.3** (easy), 34.3 → **5.4** (hard)
- action profile hết degenerate: `{12:0.23, 7:0.21, 0:0.20}` (final: 89% một action ở arch)
- K/D vs base: **2.47 / 2.33** — cao nhất trong tất cả bản value-based

**Chọn `value-based-combo.ipynb` làm bản nộp value-based.**

**Còn yếu (ghi vào limitations):** vs các bot scripted vẫn **0% win, death ~98%** (kite_flank đặc biệt);
`kill%` vs base chỉ 12–16% — thắng nhờ **ít chết** (death 5–6%) chứ không phải quét sạch đối thủ.

### Run #7 (nowarmstart: hard train từ đầu, λ 0.25) — 2026-12-09

| Dòng (win / kill% / death% / K/D) | combo | **nowarmstart** |
|---|---|---|
| easy vs base | 100 / 15.6 / 6.3 / 2.47 | **0 / 2.7 / 31.9 / 0.09** |
| hard vs base | 92 / 12.5 / 5.4 / 2.33 | **100 / 89.1 / 32.9 / 2.71** |
| easy→hard vs base | 72 / 11.8 / 6.7 / 1.76 | 2 / 1.9 / 50.9 / 0.04 |
| **SB proxy (hard)** | 0.875 | **0.956** (MAPPO 0.976) |

**Xác nhận:** bỏ warm-start làm hard hung hăng hẳn (kill 12.5% → **89.1%**). Đây là policy hard
mạnh nhất của value-based, 447 bước.

**Phát hiện quan trọng về tái lập:** easy của run này **khác combo ngay từ step 1000** dù cùng code,
cùng seed (`win10` 0.50 vs 0.25). Nguyên nhân: trên GPU, conv/cuDNN không tất định bit-wise ⇒ mỗi run
là một draw khác. Hệ quả cho report: **không thể quy mọi chênh lệch về biến vừa đổi**; và giá trị có
thể phân kỳ ngẫu nhiên.

**Phân kỳ đo được (easy run #7):** `q_tot` −0.9 → **−21.7** (110k) → **−54.4** (123k) → **−61.2** (133k);
`td` spike **8.78**; `λ` vọt **3.33**.

→ **`value-based-fixed.ipynb`** = nowarmstart + `target_clip=10` (clamp `td_target` và `aux_target`)
+ `λ ≤ 2.0`. Return hợp lệ nằm trong ±5 nên clamp ở ±10 không cắt tín hiệu thật.

### Run #8 (fixed: nowarmstart + target clamp ±10 + λ ≤ 2) — 2026-12-10

| Dòng (win / draw / kill% / death% / K/D) | combo | nowarmstart | **fixed** | MAPPO |
|---|---|---|---|---|
| easy vs random | 100/-/54.6/0.0 | 100/-/23.1/0.1 | **100/-/99.8/0.0** | 100/-/100/0.0 |
| **easy vs base** | 100/0/15.6/6.3/2.47 | 0/0/2.7/31.9/0.09 | **100/0/99.0/38.5/2.57** | 95/0/90.8/41.4/2.19 |
| hard vs random | 100/-/78.6/0.0 | 100/-/100/0.0 | 100/-/96.1/0.0 | 100/-/100/0.0 |
| **hard vs base** | 92/8/12.5/5.4/2.33 | **100/0/89.1/32.9/2.71** | 88/0/89.4/59.4/1.51 | 100/0/99.8/24.3/4.11 |
| **easy→hard vs base** | 72/16/11.8/6.7/1.76 | 2/2/1.9/50.9/0.04 | **90/2/83.7/53.1/1.58** | 96/4/89.3/42.7/2.09 |
| **SB proxy (hard)** | 0.875 | **0.956** | 0.834 | 0.976 |

**Clamp là thay đổi hiệu quả nhất trong toàn bộ chuỗi:** easy từ "phân kỳ `q_tot` −61, win 0%"
(run #7) thành **"win 100%, kill 99.0%"**. `q_tot` bị chặn trong ±4 thay vì chạy tới −61;
`λ` không vượt 2.

**Đánh đổi:** hard trở nên "liều" — death vs base 32.9% → **59.4%**, K/D 2.71 → 1.51, win 100% → 88%.
Vì vậy `nowarmstart` vẫn giữ **SB proxy cao hơn** (0.956 vs 0.834) dù bảng 6 dòng kém hơn.

**Chọn `value-based-fixed.ipynb` làm bản nộp value-based** (mọi dòng ≥ 88% win — bảng đẹp nhất),
và ghi `nowarmstart` trong report như phương án tối đa hoá điểm hard.

→ 3 ablation (`nozones`, `noshaping`, `randomopp`) đã được **regenerate từ `fixed`**.

### Run #9 (v2: representation ported từ notebook policy-based) — 2026-12-10

Encoder mới: 18 kênh (7 thô + 11 tactical), ring features, action-conditional head.

| | fixed | **v2** |
|---|---|---|
| step/s | 109.7 | **72.6** (−34%) |
| easy vs base | 100/99.0/38.5/2.57 | **20 win / 80 draw / kill 1.0 / death 0.0** |
| hard vs base | 88/89.4/59.4/1.51 | **4 win / kill 36.6 / death 83.4** |
| transfer vs base | 90/83.7/53.1/1.58 | 28 win / 66 draw / kill 1.3 |

**Kết luận: representation không phải nút thắt.** Chậm 34% do các op nhỏ (GroupNorm, gather theo
action) tốn hơn ước tính FLOP; và quan trọng hơn: `kill10` giảm trong log là do **mix đối thủ khó lên**
(random 54%→5%), không phải policy quên — easy vẫn kill ~85% vs random ở cuối run.

**Nút thắt thật = checkpoint selection.** Run v2 học đỉnh `kill10` 81% ở ~15k step, nhưng mốc lưu là
10% (≈11k) và 25% (≈27k) — đỉnh nằm giữa; model xuất ra chỉ kill 9.8% vs random. Công thức chọn cũ
`2·(vs bot) + 0.5·(vs random)` **bão hoà** (mọi checkpoint đều thắng random ~100%, chết trước bot ~100%)
nên không phân biệt được tốt/xấu.

### Run #10 (v3: giữ lấy đỉnh) — dựng xong, chờ chạy

Trên nền `fixed`, ba thay đổi đều nhằm giữ policy tốt nhất mà run đã từng có:

| Thay đổi | Vì sao |
|---|---|
| 20 checkpoint (mỗi 5% budget) thay 5 mốc | đỉnh 10–20% budget trước đây rơi giữa hai mốc |
| Chọn bằng **self-play tournament**: mỗi checkpoint đấu 3 checkpoint tham chiếu (30%/60%/100%) + random + kite; `score = mean(win + 0.5·kill − 0.5·death)` | đối thủ cũ bão hoà nên score vô dụng; self-play phân biệt được vì cả hai bên đều là policy đã train |
| `lr ×0.3` sau 50% budget | chặn pha tự phá ở nửa sau |

Phụ: dọn `ckpt_<setting>_*.pt` cũ ở đầu mỗi lần train (re-run trong cùng session Kaggle từng làm
loader đọc nhầm checkpoint của kiến trúc khác — phát hiện khi smoke test).

### Run #10 (v3: 20 checkpoint + self-play tournament + lr decay) — 2026-12-10

| Dòng (win / draw / kill% / death% / K/D) | fixed | **v3** | MAPPO |
|---|---|---|---|
| easy vs random | 100/-/99.8/0.0 | 100/-/100.0/0.0 | 100/-/100/0.0 |
| **easy vs base** | 100/0/99.0/38.5/2.57 | **100/0/100.0/58.4/1.71** | 95/0/90.8/41.4/2.19 |
| hard vs random | 100/-/96.1/0.0 | 100/-/100.0/0.0 | 100/-/100/0.0 |
| **hard vs base** | 88/0/89.4/59.4/1.51 | **100/0/96.0/33.7/2.85** | 100/0/99.8/24.3/4.11 |
| **easy→hard vs base** | 90/2/83.7/53.1/1.58 | 76/4/92.7/68.0/1.36 | 96/4/89.3/42.7/2.09 |
| **SB proxy (hard)** | 0.834 | **0.962** | 0.976 |

**Xác nhận nguyên nhân:** không phải representation, không phải reward — mà là **vứt bỏ policy
tốt nhất**. Với 20 checkpoint + self-play tournament + lr decay: hard từ 88%/kill 89.4/K/D 1.51
→ **100%/kill 96.0/K/D 2.85**, SB proxy 0.834 → **0.962** (MAPPO 0.976).

**Đánh đổi còn lại:** transfer 90% → 76% win (nhưng kill 83.7 → 92.7); easy chết nhiều hơn
(38.5 → 58.4) vì policy hung hăng hơn.

**Chọn `value-based-v3.ipynb` làm bản nộp value-based.** Nominee Subtask B vẫn MAPPO
(0.976 vs 0.962, và MAPPO chết ít hơn 24.3 vs 33.7) nhưng khoảng cách đã thu từ 0.10 xuống 0.014.

**Bài học cho report:** 5 run liên tiếp (combo/final/nowarmstart/fixed/v2) đều học policy tốt ở
10–20% budget rồi thoái hoá, và mốc checkpoint thô đã ném đi chính policy đó. Sửa *quy trình đánh
giá/chọn* có tác dụng lớn hơn mọi thay đổi kiến trúc đã thử.

## 3. Cổng quyết định (viết trước, để không tự lừa mình)

- **G1 — shaping có đáng?** So #1 vs #5. `kill10` cao hơn **và** win vs base cao hơn ≥10 điểm % ⇒ giữ.
  Nếu không ⇒ tắt shaping, quay lại tuning reward thô.
- **G2 — curriculum có đáng?** So #1/#2 vs #6. Nếu league không hơn random-only ⇒ giữ random-only,
  dồn thời gian sang kiến trúc/credit assignment.
- **G3 — aux TD có đáng?** So #3 vs #1 (cùng notebook khác nhánh ⇒ phải chạy lại nền #1 trong nhánh arch
  với `aux_coef=0`). Chênh >10 điểm % mới nhận.
- **G4 — double-Q có đáng?** So #4 vs #3. Nếu không hơn ⇒ tắt (nó tốn +1 forward/update).
- **G5 — chốt policy nộp**: chỉ khi ≥2 seed cùng cho kết quả tốt hơn mốc VDN rõ rệt.

## 4. Ngưỡng kỳ vọng

| Mốc | Kỳ vọng |
|---|---|
| Mốc lịch sử (VDN) | vs base: win 0%, death 95–100% |
| Sau shaping | win vs base ≥20%, death <70% |
| Sau shaping + pool | win vs base ≥40%, K/D > 0.5 |
| Mục tiêu chốt | win vs base ≥50%, K/D > 1.0 (MAPPO đang 95–100%, K/D 2–4) |

## 5. Việc còn lại, theo thứ tự giá trị

1. Chạy #1 (shaping) — người 1.
2. Chạy #6 (opponent=random) — người 1, để có G2.
3. Nhánh arch: #3 (aux) rồi #4 (double-Q) — người 2.
4. Ablation zone channels (#7) — người 1.
5. Nếu `td` vẫn nhiễu: n-step (3) — chưa cài, thêm sau cùng.
6. Viết kết quả vào bảng trên **mỗi lần chạy**, kèm link `results_A.json`.

## 6. Artefact & rollback

| File | Nội dung |
|---|---|
| `value-based-baseline.ipynb` | bản tích hợp: QPLEX + shaping + 5 bot + PFSP |
| `value-based-arch.ipynb` | nhánh kiến trúc: thêm aux per-agent TD + Double-Q (mặc định bật aux, tắt double-Q) |
| `*.before-shaping.ipynb` | trước khi port shaping |
| `*.before-pool.ipynb` | trước khi thay pool |
| `*.before-noise.ipynb` | trước khi thêm ramp độ khó bot |
| `*.before-randschedule.ipynb` | trước khi thêm lịch `p_random` |
| `*.before-selfplay.ipynb` | bản gốc, chưa có gì |
