# Hướng dẫn đọc code `value-based-v3.ipynb` — chi tiết từng tầng

Tài liệu này đi qua **toàn bộ** notebook theo đúng thứ tự thực thi, giải thích từng khối code,
công thức, shape tensor, và **lý do** của từng dòng quan trọng. Dùng để bảo vệ code khi interview.

---

## 1. Bản đồ notebook

| Cell | Nội dung | Vai trò |
|---|---|---|
| 0 | Markdown | Giới thiệu, cách chạy |
| 2 | `pip install magent2==0.3.4` + cài `battle_zones` từ dataset | Môi trường |
| 4 | Imports, `DEVICE`, `OUT_DIR`, `seed_everything` | Hạ tầng |
| 5 | `Policy`, `RandomPolicy`, `TorchPolicy`, `load_policy`, `team_names`, `stack_obs` | Tầng policy |
| 7 | `run_episode`, `evaluate`, `fmt` + smoke "random vs random" | Đánh giá chính thức |
| 9 | `SMOKE_TEST`, budget, seeds, `OPPONENT_CFG`, `BASE_POLICY_PATH`, `emit`, `allowed_training_seconds` | Cấu hình |
| 11 | `AgentQ`, `StateEncoder`, `QPlexMixer`, `QToLogits`, `save_policy` | **Kiến trúc QPLEX** |
| 13 | Bảng action, 5 bot, `_NoisyPolicy`, `FrozenPolicy`, `SnapshotPool`, `OpponentSampler` | **Đối thủ / league** |
| 16 | `VALUE_SHAPING`, `shape_rewards` | **Reward shaping** |
| 17 | `QPLEX_CFG`, `qplex_update`, `train_one_setting` | **Thuật toán + vòng train** |
| 19 | Train easy rồi hard, lưu policy/mixer | Driver |
| 21 | `pick_best_checkpoint` (tournament), `action_profile` | **Chọn checkpoint** |
| 23 | Test interface TorchScript `(81,13,13,7) → (81,21)` | Hợp đồng nộp bài |
| 25 | 6 dòng eval, ghi `results_A.json` | Kết quả |
| 27 | 4 đồ thị học | Chẩn đoán |

---

## 2. Hợp đồng giao diện (phải thuộc)

```
Observation mỗi agent: (N, 13, 13, 7)  layout [row=y, col=x, ch]
  ch0 obstacle | ch1 my_team | ch2 my_team_hp | ch3 enemy
  ch4 enemy_hp | ch5 red_zone | ch6 green_zone
Global state:          (45, 45, 7)     (chỉ dùng lúc train, cho mixer)
Action:                21 rời rạc
  0..12  move trên đĩa bán kính 2 (raster), 6 = đứng yên
  13..20 attack 8 ô kề
Output policy:         logits (N, 21)
```

**Mirroring:** env tạo với `mirror_blue=True` nên **obs của blue đã được lật** và action của blue
cũng được env lật ngược (`MIRROR_ACTION`). Vì thế **một** policy chơi được cả hai bên và
**không cần wrapper lật thêm**. (Nhánh policy-based từng có `_BlueCanonicalWrapper` lật lần nữa →
bot blue đi lùi; ta đã kiểm chứng bằng đo chuyển động x và **không port** lỗi đó.)

`MOVE_DXY`/`ATTACK_DXY` ở cell 13 dùng quy ước `(dx, dy)` với `dy` là trục hàng. Cell 13 có
`assert np.array_equal(_mirror_from_tables(), bz.MIRROR_ACTION)` — tự kiểm tra bảng action khớp env.

**`stack_obs(obs_dict, names, live)`** biến dict → mảng cố định `(N,13,13,7)` + mask `(N,)`.
Slot cố định cho mọi agent (kể cả đã chết, obs = 0) ⇒ dùng được với mixer và `gather` theo index.

---

## 3. Tầng policy (cell 5)

```
Policy            : interface trừu tượng act(obs) -> actions
RandomPolicy      : random đều, có seed
TorchPolicy       : wrap module (N,13,13,7)->(N,21); det -> argmax, else Categorical.sample
load_policy(path) : TorchPolicy(torch.jit.load(path))
team_names(env, t): danh sách tên agent theo team ("red"/"blue")
stack_obs(...)    : dict obs -> (N,13,13,7) + mask
```

`run_episode` (cell 7) là vòng chạy chung: mỗi bước lấy obs của cả 2 team, gọi policy, ghép dict
action chỉ cho agent còn sống, `env.step`. `evaluate(...)` lặp `n_episodes` và tính:

```
win/draw/loss   : tỉ lệ winner
kill_pct        = 100 * Σ red_kills  / (n_blue * n_eps)
death_pct       = 100 * Σ red_deaths / (n_red  * n_eps)
kd_ratio        = Σ kills / Σ deaths
mean_len        = số frame trung bình
```

**Luật thắng của env là đếm quân sống ở `max_cycles`** ⇒ policy thụ động vẫn "thắng/thua" theo
chênh lệch quân số, không cần giao chiến. Đây là lý do phải có `stall_penalty` và `attrition_coef`.

---

## 4. Kiến trúc QPLEX (cell 11)

### 4.1 `AgentQ` — Q mạng cục bộ (dùng chung cho 81 agent)

```python
body = Conv2d(7→32, k=3) → ReLU        # 13x13 → 11x11
     → Conv2d(32→32, k=3) → ReLU       # 11x11 → 9x9
     → Flatten                          # 32*9*9 = 2592
     → Linear(2592→256) → ReLU          # feature
head = Linear(256→21)                   # Q cho 21 action
forward      : (B,13,13,7) → (B,21)
forward_feat : (B,13,13,7) → ((B,21), (B,256))
```

`forward_feat` tồn tại để mixer nhận **feature 256-d** của từng agent, còn action chọn bằng Q.
Tham số dùng chung (parameter sharing) vì 81 agent đồng nhất và bất biến hoán vị.

### 4.2 `StateEncoder` — mã hoá trạng thái toàn cục

```
Conv2d(7→16, s=2) → ReLU   # 45 → 22
Conv2d(16→32, s=2) → ReLU  # 22 → 10
Conv2d(32→64, s=2) → ReLU  # 10 → 4
Flatten (64*4*4 = 1024) → Linear(1024→128) → ReLU
```
Mixer dùng vector 128-d này để **điều kiện hoá** trọng số theo bối cảnh đội (còn quân, đang ở đâu).

### 4.3 `QPlexMixer` — duplex dueling (chỉ tồn tại lúc train)

Ba head hypernetwork, mỗi head nhận `h = concat(state_embed, enc(feature_agent))`:

| Head | Công thức | Khởi tạo | Ý nghĩa |
|---|---|---|---|
| `lam_net` | `λ = lam_floor + relu(out)`, rồi `clamp(max=2.0)` | bias 1.0 | Trọng số advantage, phải ≥ 0 để IGM |
| `w_net` | `w = |out|` | bias 1.0 | Trọng số value, phải ≥ 0 |
| `b_net` | `b = out` | bias 0.0 | Bias value |

Ghép:

```python
live  = alive.sum(-1).clamp(min=1)
v_tot = Σ_alive (w·q_max + b) / live          # trung bình value từng agent
adv   = q_taken − q_max  (≤ 0, = 0 tại action tốt nhất)
a_tot = Σ_alive (λ·adv) / live                # ≤ 0
q_tot = v_tot + a_tot                          # ≤ v_tot, đạt v_tot tại joint greedy ⇒ IGM
value(...) = v_tot                             # dùng riêng cho bootstrap
```

**Vì sao `mean` chứ không `sum`:** 81 agent ⇒ sum làm scale phụ thuộc số agent còn sống; mean giữ
scale ổn định và giảm phương sai gradient. (Nếu w=λ=1, b=0 thì mixer chính là **VDN** — QPLEX khởi
đầu từ baseline.)

**Vì sao `lam_floor` tồn tại:** λ = 0 ⇒ `a_tot = 0` ⇒ `q_tot = v_tot` không phụ thuộc action đã chơi
⇒ **không còn gradient nào cho `q_i(a_i)`** ⇒ policy đóng băng. Floor + init bias 1.0 giữ λ ≈ 1.

**Vì sao `clamp(max=2.0)`:** `λ·A` với `A ≈ −5` cho −10 tại λ=2 — đủ để đè `Q_tot`; lớn hơn nữa
gây phân kỳ (đo được `q_tot = −61` khi λ vọt 3.3).

**Vì sao `w = |out|`:** đơn điệu tăng theo `q_max` của từng agent — cần để `V_tot` không "phạt" agent
giỏi. `b` tự do để bù offset.

**`q_max` được mask `-1e9` cho agent chết** — nếu không, agent chết có Q rác sẽ tham gia `max`.

### 4.4 `QToLogits` — adapter cho interface nộp bài

```python
q = q_network(obs)                     # (N,21) Q-value
a = q.argmax(-1)                       # greedy
return one_hot(a, 21) * 25.0           # logits gần như one-hot
```
Vì sao ×25: starter dùng `Categorical(logits)`; đưa Q-value thô vào là sai ngữ nghĩa. Nhân 25 làm
softmax gần như phân phối điểm (xác suất ~1−1e−11) ⇒ **hành vi = argmax Q**, đúng bản chất
value-based, mà vẫn khớp interface logits.

### 4.5 `save_policy` — export chỉ mạng cục bộ

```python
torch.jit.trace(QToLogits(model, 25.0), torch.zeros(2,13,13,7))
```
Mixer và global state **không** được export ⇒ graph chỉ nhận `(N,13,13,7)`. Cell 23 assert
`shape == (81,21)` và `isfinite` — chặn lỗi "vô tình export cả mixer".

---

## 5. Reward shaping (cell 16)

Env chỉ trả `step_reward=0`, `dead_penalty=-1`, `attack_penalty=0` ⇒ thưởng gốc: **+5 khi giết**
(do env), **−1 khi chết**, còn lại 0. Thưởng này quá thưa, nên `shape_rewards` cộng thêm:

| Term | Coef | Công thức / điều kiện | Vì sao |
|---|---|---|---|
| `advance_coef` | 0.06 | hiệu potential `γ·Φ(s') − Φ(s)`, `Φ = (7 − d_min)/6` với d_min là khoảng cách Chebyshev tới địch gần nhất, Φ=0 khi không thấy ai | Dạng **potential-based** ⇒ không đổi policy tối ưu; chỉ làm tín hiệu dày hơn |
| `focus_fire_coef` | 0.09 | `landed = raw_r > 0.05` và kề địch có HP ≤ 0.41 | Thưởng kết liễu mục tiêu yếu |
| `hp_loss_coef` | 0.04 | `−coef · max(0, hp − hp')` | Trừ điểm mất máu (đã halved vì −1/death đã phạt) |
| `kite_bonus` | 0.055 | hp ≤ 0.41, kề địch ở bước trước, không còn kề địch bước này, không mất máu | Thưởng thoát khỏi vòng vây |
| `red_zone_penalty` | 0.035 | đứng ô đỏ, nhân `(1.15 − hp')` | Vùng đỏ gây sát thương theo thời gian |
| `local_heal_coef` | 0.020 | potential tới ô xanh, **chỉ khi hp < 0.55, không kề địch, và có địch trong tầm nhìn** | Hồi máu chỉ có nghĩa khi còn địch |
| `heal_camp_coef` | 0.015 | đứng ô xanh, hp' < 0.75, có địch trong tầm nhìn | Thưởng trấn thủ ô hồi máu |
| `stall_penalty` | 0.018 | action = 6 (stay), không kề địch, không trên ô xanh | Phá thế "đứng yên hoà" |
| `march_coef` | 0.020 | **chỉ khi `actions < 13`** và không thấy địch: tiến (dx>0) +0.02, lùi −0.01 | Tín hiệu tiến lên khi mù; `moving` chặn bonus rò sang action đánh |
| `attrition_coef` | 0.04 | `(killed − lost)` cấp đội, nhân mask | Tín hiệu trao đổi quân |
| `team_mix` | 0.20 | `r = 0.8·r + 0.2·mean(r)` | Giảm phương sai giữa agent |
| `empty_attack_penalty` | 0.010 | action ≥ 13 nhưng ô đích không có địch | `attack_penalty=0` nên spam đánh trống là miễn phí — chính là cách policy degenerate hình thành |

**Thứ tự tính quan trọng:** `empty_attack_penalty` dùng `x` (obs bước trước) để biết ô đích có địch
không; `march` dùng bảng `_ACT_DX` của action.

**Unit test đã dùng:** `attack empty −0.0082 / attack hit −0.0042 / move right +0.0158 / move left −0.0082`.

---

## 6. Đối thủ và league (cell 13)

### 6.1 Bot — tất cả là vector hoá numpy, chạy đồng thời 81 agent

| Bot | Chiến thuật |
|---|---|
| `KiteFlankBot` | Focus-fire; nếu hp ≤ 0.41 và bị áp đảo và thấy địch → **chạy ngược hướng địch** (`−1.2·ey, −1.5·ex`); nếu không → tiến (`0.85·ey + spread`) với `spread` tạo đội hình cánh cung |
| `RushBot` | Lao thẳng, focus-fire |
| `DeathballBot` | Giữ cực chặt, chỉ giãn khi ≥ 3 đồng đội trong 3×3 |
| `CohesiveBot` | Bám centroid đồng đội |
| `TacticalBot` | hp ≤ 0.35 và có ô xanh → chạy về ô xanh gần nhất |

Helper dùng chung:
- `_focus_fire_attacks` — chọn action attack vào địch kề có HP thấp nhất, `-1` nếu không có.
- `_select_moves(obs, ty, tx)` — chấm 13 nước đi:
  `score = dy·ty + dx·tx − 0.12·‖(dy,dx)−(ty,tx)‖² − 0.95·on_red + 0.65·(on_green & wounded)`;
  bị chặn (tường/đồng đội/địch) ⇒ `−1e9`; "stay" luôn hợp lệ.
- `_enemy_bearing`, `_ally_centroid` — hướng địch gần nhất / tâm đồng đội.

### 6.2 Nhiễu khó dần

`_NoisyPolicy(base, p)` thay `p` phần action bằng random. **Vì sao:** bot full sức từ bước 0 đã quét
sạch quân chưa huấn luyện (`death10=100%`, `len10≈50`). Ta cho `p = bot_noise_start·max(0, 1 − progress/bot_noise_until)`
⇒ đầu run bot gần như random, về sau mới thật sự nguy hiểm.

### 6.3 Self-play + PFSP

`FrozenPolicy` — bản sao **không train** của `AgentQ`: weight để CPU, chỉ chuyển GPU khi dùng
(tiết kiệm VRAM cho pool 8 snapshot), ε = 0.05 khi chọn action.

`SnapshotPool` — deque FIFO giới hạn `pool_size`, có `latest()` và `pfsp(rng)`.
`difficulty_weight = (1 − wins/games + 0.15)^1.5` — càng khó với learner thì càng được chọn.
(`wins` đếm số lần **red** thắng ⇒ đúng chiều PFSP.)

### 6.4 `OpponentSampler` — trộn theo tiến độ

```python
w['random']   = p_random_end + (p_random_start − p_random_end)·max(0, 1 − progress/p_random_until)
w[bot]        = bot_probs[bot] · (bot_scale_late nếu progress ≥ main_frac else 1)
w['sp_latest']= sp_latest_prob                 nếu progress ≥ warmup_frac và pool ≠ ∅
w['sp_pfsp']  = sp_pfsp_prob                   nếu pool có ≥ 2 snapshot
chuẩn hoá rồi lấy mẫu; bot còn bị bọc _NoisyPolicy theo lịch
```
`record_result(stats)` cập nhật PFSP và thống kê từng loại đối thủ để in cuối run.
`set_progress(t)` gọi ở mỗi episode ⇒ **lịch dựa trên thời gian, không dựa trên số step** (không
phụ thuộc tốc độ máy).

---

## 7. Thuật toán: `qplex_update` (cell 17)

Batch gồm 10 phần tử mỗi mẫu (xem §8): `(x, a, m, team_r, r_agent, x', m', s, s', ends)`.

```python
# 1) forward online
q, feat = online.forward_feat(ob.reshape(-1,13,13,7))     # (Bs*N,21), (Bs*N,256)
q = q.reshape(Bs,N,-1); feat = feat.reshape(Bs,N,-1)
q_taken = q.gather(-1, a.unsqueeze(-1)).squeeze(-1)        # Q đã chơi
q_max   = q.masked_fill(mask==0, -1e9).max(-1)[0]          # max qua action còn hợp lệ
q_tot, v_tot, lam = mixer(s, feat, q_taken, q_max, mask)

# 2) target (no_grad)
tq, tfeat = target.forward_feat(x'.reshape(...))
tq_max    = tq.masked_fill(nmask==0, -1e9).max(-1)[0]
if double_q:
    oq        = online(x')                                  # online chọn action ...
    best      = oq.masked_fill(nmask==0,-1e9).argmax(-1)
    tq_eval   = tq.gather(-1, best)                         # ... target đánh giá
else:
    tq_eval   = tq_max
v_next    = target_mixer.value(s', tfeat, tq_eval, nmask)   # V_tot = max_a Q_tot
td_target = (team_r + γ(1−ends)·v_next).clamp(−10, +10)
aux_target= (r_agent + γ(1−ends)·tq_max).clamp(−10, +10)

# 3) loss
td_loss = smooth_l1(q_tot, td_target)
aux     = masked_mean(smooth_l1(q_taken, aux_target))
loss    = td_loss + 0.15 · aux
backward; clip_grad_norm_(max=10); step
```

**Những điểm phải giải thích được:**

1. **Vì sao có `aux` (per-agent TD)?** `team_r` chỉ là một số cho cả đội; gradient qua mixer làm mọi
   agent "cùng chịu" +5 dù chỉ một agent giết. `aux` cho `q_i(a_i)` target riêng là `r_agent` của
   chính agent ⇒ credit assignment. Đây là thay đổi biến `death 100% → 28.1%`.
2. **Vì sao `aux_target` dùng `tq_max` mà không dùng Double-Q?** Aux là bài toán một-agent,
   overestimation ở đây nhỏ; dùng `tq_max` rẻ hơn 1 forward. (Có thể đổi nếu cần nhất quán.)
3. **Vì sao `v_next` lấy `tq_eval` chứ không `tq_max`?** Đó chính là Double-Q ở cấp mixer:
   online chọn action, target đánh giá. Nếu dùng `tq_max` thì là Q-learning thường (overestimate).
4. **Vì sao `masked_fill(-1e9)`?** Agent chết không được tham gia `max`; nếu không, Q rác của slot
   chết có thể thắng `argmax`.
5. **Vì sao `clamp(±10)`?** Return hợp lệ trong ±5 (kill +5, death −1, shaping ±0.1·500 ≈ ±50… nhưng
   thực tế nhỏ). Target −61 là trôi số học; clamp chặn vòng phản hồi âm. **Đây là sửa hiệu quả nhất
   của dự án** (easy 0% → 100% win).
6. **Vì sao `smooth_l1`?** Huber: nhạy với sai số nhỏ, tuyến tính với outlier lớn — phù hợp khi có
   spike TD.
7. **Vì sao clip grad norm 10?** Ở scale 81 agent, gradient tổng có thể lớn đột biến.

---

## 8. Vòng huấn luyện `train_one_setting` (cell 17)

### 8.1 Khởi tạo

```python
seed_everything(seed)
env  = bz.parallel_env(setting, max_cycles=500, seed=seed, step_reward=0, dead_penalty=-1, attack_penalty=0)
R, B = team_names(env,'red'), team_names(env,'blue')   # 81 mỗi bên
online = AgentQ(); [load init_state_dict nếu warm-start]
lam_floor = cfg['lam_floor_easy'] nếu setting=='easy' else cfg['lam_floor_hard']   # ← theo setting
mixer  = QPlexMixer(lam_floor=lam_floor)
target, target_mixer = bản copy của online/mixer (eval)
optim  = Adam(online + mixer, lr = 2e-4 · lr_scale)
buffer = deque(maxlen=1024)
pool   = SnapshotPool(8) nếu TRAIN_OPPONENT_MODE=='curriculum'
sampler= OpponentSampler(seed, pool); opponent = sampler()
# dọn ckpt_{setting}_*.pt cũ (re-run cùng session Kaggle)
```

### 8.2 Vòng lặp (mỗi bước)

```
1. eps = 0.05 + (1.0 − 0.05)·max(0, 1 − env_steps/50000)      # ε-greedy tuyến tính
2. greedy = argmax Q_online(x);  act = random nếu rand < eps
3. xb, mb = stack_obs(obs, B, live)  →  ab = opponent.act(xb)  # policy điều khiển blue
4. env.step({red: act, blue: ab})
5. xn, mn = stack_obs(nxt, R, set(nxt.keys()))   # ← sống sau bước, kể cả bị cắt bởi max_cycles
6. r = shape_rewards(...) hoặc raw_r
7. team_r = Σ(r·m)/81 ;  ends = finished
8. nếu timeout (truncs & không có term):
       team_r += γ · V_target(s')  ;  ends = 1        # bootstrap vào thưởng
9. buffer.append((x fp16, act uint8, m, team_r, r, x' fp16, m', s fp16, s' fp16, ends))
10. mỗi 4 bước và buffer ≥ 128: lấy batch 8 → qplex_update
11. mỗi 150 update: target ← online, target_mixer ← mixer   (hard copy)
12. nếu episode kết thúc:
       - ghi stats, sampler.record_result
       - progress = elapsed/budget
       - nếu progress ≥ 50%: lr ← lr·0.3            (một lần)
       - nếu progress vượt mốc 5% kế tiếp: torch.save ckpt
       - reset return; snapshot vào pool mỗi 10 episode
       - env.reset(); sampler.set_progress(progress); opponent = sampler()
13. in log mỗi 1000 step (kèm emit → train_log.txt)
```

Kết thúc: lưu `ckpt_{setting}_100.pt` (phòng while-loop thoát sớm), đóng env, lưu mixer.

### 8.3 Bảy quyết định thiết kế trong vòng lặp

| Quyết định | Lý do |
|---|---|
| **Budget theo wall-clock** | Đề bài giới hạn phút; số step phụ thuộc máy ⇒ schedule phải độc lập tốc độ |
| **`x,m` fp16 trong buffer** | RAM: 1024 mẫu × 2 obs × 81 × 13×13×7 × 2 byte ≈ 3.1 GB (fp16) — fp32 sẽ gấp đôi |
| **`set(nxt.keys())` thay `env.agents`** | `env.agents` rỗng khi hết `max_cycles` ⇒ mất bước cuối, không bootstrap được |
| **Timeout ⇒ gộp `γV(s')` vào reward, `ends=1`** | Hết giờ không phải terminal; nếu đánh dấu "chết" thì giá trị của việc sống bị đặt 0 |
| **Target copy cứng mỗi 150 update** | Đơn giản, ổn định; Polyak sẽ mượt hơn nhưng cần tune |
| **`train_every=4`, batch 8** | Cân bằng giữa step và update trên GPU; (điểm yếu: chỉ dùng lại dữ liệu ~2 lần — xem §13) |
| **20 checkpoint + lr decay** | Run học đỉnh ở 10–20% budget rồi thoái hoá; phải giữ đỉnh (xem `EXPERIMENTS.md` run #10) |

### 8.4 Một chi tiết dễ bị hỏi: `team_r` chia cho 81 cố định

`team_r = Σ(r·m)/N` với `N = 81` luôn, **không** chia cho số agent còn sống. Hệ quả: khi đội chết
nhiều, `team_r` có scale nhỏ đi — vô tình tạo thêm áp lực "đừng chết". Đây là lựa chọn có chủ ý
nhưng cần nói rõ: nếu muốn chuẩn hoá hoàn toàn thì chia cho `m.sum()`.

---

## 9. Chọn checkpoint (cell 21) — thành phần quyết định kết quả cuối

```python
_val_score(r) = r['win'] + 0.5·r['kill_pct']/100 − 0.5·r['death_pct']/100

pick_best_checkpoint(setting, model, n_ep=4):
    paths  = sorted(glob(ckpt_{setting}_*.pt))            # 20 mốc
    refs   = 3 checkpoint ở 30% / 60% / 100% của danh sách
    với mỗi checkpoint:
        sp = [_val_score(evaluate(cand, ref, setting, 4 eps)) cho ref trong refs]   # self-play
        r1 = _val_score(evaluate(cand, RandomPolicy, ...))      # 2 eps
        r2 = _val_score(evaluate(cand, KiteFlankBot, ...))      # 2 eps
        score = mean(sp + [r1, r2])
    chọn max; action_profile() kiểm tra degenerate (>80% một action)
```

**Vì sao không dùng công thức cũ `2·(vs bot) + 0.5·(vs random)`:** cả hai đối thủ đều **bão hoà**
(mọi checkpoint thắng random ~100%, chết trước bot ~100%) ⇒ hiệu số luôn ≈ −0.25, không phân biệt
được. Self-play phân biệt được vì cả hai bên đều là policy đã train (đo được chênh 0.52 điểm).

---

## 10. Export và hợp đồng nộp bài (cell 19, 23)

```python
save_policy(easy_model, OUT_DIR/f'{ALG_NAME}_easy.pt')       # TorchScript, chỉ AgentQ
torch.save(easy_model.state_dict(), ..._easy_state.pt)       # để tái lập
torch.save(ALG_MIXERS['easy'].state_dict(), ..._easy_mixer.pt)  # mixer (train-only)
# cell 23: load lại, feed zeros(81,13,13,7) → assert (81,21) và isfinite
```

Warm-start: `hard_init = easy_model.state_dict()` nếu `WARMSTART_HARD_FROM_EASY` (v3: **False**),
kèm `lr_scale=0.65` khi bật.

---

## 11. Đánh giá (cell 25) và kết quả

```python
EVAL_PLAN = [('easy_to_easy','easy',policy_easy,20),
             ('hard_to_hard','hard',policy_hard,50),
             ('easy_to_hard','hard',policy_easy,50)]   # policy easy chạy trên map hard
# mỗi dòng × 2 đối thủ: random (seed 928) và base_policy (staff)
```
Ghi `results_A.json` gồm: `algorithm, family, training_seconds, train_seeds, eval_seed,
training_opponent_mode, opponent_preset, opponent_cfg, settings, rows`.

**`easy_to_hard`** là phép đo **transfer**: policy học easy đem sang map hard — kiểm tra policy có
học kỹ năng chung hay chỉ overfit bản đồ dễ.

---

## 12. Chẩn đoán (cell 27)

4 đồ thị: train win, train death%, TD loss, và `{Q_tot, V_tot, A_tot}`. Đường `A_tot` là thứ đã
phát hiện λ collapse (A_tot → 0 khi λ → 0).

---

## 13. Vòng đời một transition

```
env.step
  ├─ obs(13x13x7) ──┐                          ┌─ team_r = Σ(r·m)/81
  ├─ state(45x45x7)─┼─→ shape_rewards → r_i ───┤
  ├─ mask m         │                          └─ (timeout? +γV(s'))
  └─ action a       │
                    ↓
     buffer.append((x fp16, a u8, m, team_r, r, x' fp16, m', s fp16, s' fp16, ends))
                    ↓  (mỗi 4 bước, batch 8)
     qplex_update
        ├─ online(x) → q (21), feat (256)
        ├─ mixer(s, feat, q_taken, q_max, m) → q_tot, v_tot, λ
        ├─ target(x'), target_mixer(s') → td_target   (Double-Q)
        └─ loss = smooth_l1(q_tot, td_target) + 0.15·aux
```

---

## 14. Hyperparameter cuối (v3)

| Nhóm | Giá trị |
|---|---|
| Môi trường | `max_cycles=500`, `step_reward=0`, `dead_penalty=-1`, `attack_penalty=0` |
| Kiến trúc | AgentQ: conv 32–32, hidden 256, 21 Q. Mixer: state 128, embed 64, hidden 256, per-agent head |
| QPLEX | `lam_floor` 0.05 (easy) / 0.25 (hard), `clamp λ ≤ 2`, `w = |·|`, `V_tot = mean(w·maxq + b)` |
| TD | γ=0.99, `smooth_l1`, `target_clip=10`, Double-Q bật, `aux_coef=0.15` |
| Optim | Adam lr 2e-4, decay ×0.3 sau 50% budget, grad clip 10 |
| Replay | size 1024, batch 8, train mỗi 4 bước, warmup 128, target copy mỗi 150 update |
| Khám phá | ε 1.0 → 0.05 trong 50k step |
| Đối thủ | curriculum: random → 5 bot → self-play; `p_random` 0.70→0.05 (đến 30%), bot noise 0.75→0 (đến 35%), bot scale 0.6 sau 70%, pool 8, snapshot mỗi 10 episode |
| Budget | easy 25 phút, hard 30 phút (tổng 55 ≤ 60) |
| Checkpoint | 20 mốc 5%, chọn bằng self-play tournament (3 ref + random + kite) |

---

## 15. Mười lăm câu "dòng này để làm gì" — trả lời nhanh

1. **`mirror_blue=True`** — env tự lật obs và action của blue ⇒ một policy chơi được cả hai bên.
2. **`forward_feat` tách khỏi `forward`** — mixer cần feature, action chọn bằng Q.
3. **`masked_fill(-1e9)`** — agent chết không tham gia `max`/`argmax`.
4. **`mean` trong mixer** — giữ scale độc lập số agent sống.
5. **`lam_floor`** — λ=0 làm mixer mất phụ thuộc action ⇒ không còn gradient cho `q_i(a_i)`.
6. **`clamp λ ≤ 2`** — `λ·A` (A≈−5) đạt −10 tại λ=2; lớn hơn gây phân kỳ (đo −61).
7. **`clamp target ±10`** — chặn bootstrap chạy trốn; return hợp lệ ±5.
8. **`aux_coef`** — TD đội pha loãng 81×, aux cho mỗi agent target riêng.
9. **`v_next` dùng `tq_eval`** — Double-Q: online chọn, target đánh giá.
10. **`set(nxt.keys())`** — giữ bước cuối khi `max_cycles` cắt episode để còn bootstrap.
11. **`ends=1` sau khi gộp `γV(s')`** — hết giờ không phải terminal.
12. **fp16 trong buffer** — 1024 mẫu × 2 obs giảm một nửa RAM.
13. **`schedule theo wall-clock`** — không phụ thuộc tốc độ máy.
14. **`QToLogits × 25`** — interface yêu cầu logits; ×25 ⇒ softmax gần như điểm, hành vi = argmax Q.
15. **`torch.jit.trace` chỉ AgentQ** — mixer + global state là train-only, không được lọt vào graph.

---

## 16. Điểm yếu của code hiện tại (nói thật khi bị hỏi "cải tiến gì")

1. **Data reuse thấp:** 164k step nhưng chỉ 41k update × batch 8 ⇒ mỗi transition học ~2 lần.
   PPO học ~16 lượt. Đây là khác biệt lớn nhất so với MAPPO.
2. **1-step TD** dù thưởng thưa — n-step (3–5) sẽ lan tín hiệu kill nhanh hơn.
3. **ε-greedy đều** trên 21 action — Boltzmann/softmax hợp lý hơn cho Q.
4. **Không có recurrence/stack frame** — obs 1 frame, không đuổi bắt được đối thủ chạy.
5. **`team_r` chia 81 cố định** — scale giảm khi chết nhiều (có chủ ý nhưng nên nói rõ).
6. **Target copy cứng** — Polyak (τ=0.005) sẽ mượt hơn.
7. **Variance GPU non-determinism** — cùng seed vẫn khác log; muốn tái lập tuyệt đối phải bật
   `torch.use_deterministic_algorithms(True)` (chậm hơn ~10–20%).
8. **Không có action masking** — policy vẫn chọn được nước đi vào tường (env bỏ qua) và đánh ô trống
   (chỉ bị phạt nhẹ bằng shaping).
